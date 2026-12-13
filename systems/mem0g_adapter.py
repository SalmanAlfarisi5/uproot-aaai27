"""Mem0g adapter — the Mem0 graph variant, driven OUT-OF-PROCESS.

Graph memory exists only in mem0 0.1.x, but the base pipeline pins mem0ai 2.0.7
(no graph memory). Rather than change the pinned version (which would move the v1
vector-store findings), this adapter runs in the BASE venv and drives a worker
(`systems/mem0g_worker.py`) under the isolated mem0 0.1.x interpreter
(`config.MEM0G_PYTHON`) over a line-delimited JSON protocol. The two mem0 versions
never share a process.

Two arms share one worker (ground rule 2, version-matched control):
    arm="graph"  -> Mem0g                 (vector + Neo4j graph)
    arm="vector" -> Mem0-vector(0.1.118)  (vector only, graph disabled)

Every call is timed at the process boundary. `op_ms` (measured inside the worker)
is the real mem0/Neo4j work; `ipc_ms = round_trip - op_ms` is harness overhead.
Both are recorded per call (ground rule 3: IPC overhead must not pollute the RQ1
latency numbers) and exposed via `.timings` / `.last_timing`.

Robustness (Phase 7 pushes hundreds of ops through this):
  * per-call timeout -> a clear error, never a silent hang;
  * worker crash -> surfaced as a failed op (with the stderr tail), not a stall;
  * the worker runs in its own process group and is hard-killed on close/GC, so no
    orphaned interpreter survives adapter teardown.
"""
from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import time
from pathlib import Path

import config
from systems.base import MemorySystemAdapter


class Mem0gWorkerError(RuntimeError):
    pass


class Mem0gAdapter(MemorySystemAdapter):
    name = "mem0g"

    def __init__(self, arm: str = "graph", collection: str = "mem0g_dc",
                 embedder: str = "huggingface", suffix: str = "",
                 results_dir: str | None = None, call_timeout: float = 300.0,
                 boot_timeout: float = 120.0) -> None:
        if arm not in ("graph", "vector"):
            raise ValueError(f"arm must be 'graph' or 'vector', got {arm!r}")
        self.arm = arm
        self.embedder = embedder
        self.call_timeout = call_timeout
        self._results_dir = str(results_dir or (config.RESULTS_DIR / "v2"))
        Path(self._results_dir).mkdir(parents=True, exist_ok=True)
        self.timings: list[dict] = []
        self.last_timing: dict | None = None
        self._errlog_path = str(Path(self._results_dir) / "mem0g_worker.err.log")

        env = {
            **os.environ,
            "MEM0G_NEO4J_URI": config.MEM0G_NEO4J_URI,
            "MEM0G_NEO4J_USER": config.MEM0G_NEO4J_USER,
            "MEM0G_NEO4J_PASSWORD": config.MEM0G_NEO4J_PASSWORD,
            "EMBED_MODEL": config.EMBED_MODEL,
            "HF_HOME": config.HF_HOME,
        }
        self._errlog = open(self._errlog_path, "a")
        # start_new_session -> own process group, so close() can kill the whole tree
        # (no orphaned interpreter after teardown).
        self._proc = subprocess.Popen(
            [config.MEM0G_PYTHON, config.MEM0G_WORKER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errlog,
            text=True, bufsize=1, env=env, start_new_session=True)

        ready = self._read(timeout=boot_timeout)   # worker announces readiness first
        if not ready.get("ready"):
            raise Mem0gWorkerError(f"worker did not start cleanly: {ready}")
        self._rpc({"cmd": "init", "arm": arm, "collection": collection,
                   "embedder": embedder, "suffix": suffix,
                   "results_dir": self._results_dir}, timeout=boot_timeout)

    # ---- process control --------------------------------------------------
    def _kill(self) -> None:
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
        except Exception:  # noqa: BLE001
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
        try:
            self._proc.wait(timeout=5)   # reap so no zombie lingers
        except Exception:  # noqa: BLE001
            pass

    def _crash_msg(self, reason: str) -> str:
        try:
            self._errlog.flush()
            tail = Path(self._errlog_path).read_text()[-1200:]
        except Exception:  # noqa: BLE001
            tail = "(no stderr captured)"
        return f"{reason}. worker stderr tail:\n{tail}"

    # ---- transport --------------------------------------------------------
    def _read(self, timeout: float | None = None) -> dict:
        if timeout is not None:
            ready, _, _ = select.select([self._proc.stdout], [], [], timeout)
            if not ready:                     # nothing readable within the deadline
                if self._proc.poll() is not None:
                    raise Mem0gWorkerError(self._crash_msg("worker died mid-call"))
                self._kill()                  # genuine hang -> kill and surface
                raise Mem0gWorkerError(
                    f"mem0g worker call timed out after {timeout}s (worker killed)")
        line = self._proc.stdout.readline()
        if not line:                          # EOF -> worker exited/crashed
            raise Mem0gWorkerError(self._crash_msg("worker exited unexpectedly"))
        return json.loads(line)

    def _rpc(self, req: dict, timeout: float | None = None) -> dict:
        timeout = self.call_timeout if timeout is None else timeout
        t0 = time.perf_counter()
        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            raise Mem0gWorkerError(self._crash_msg("worker stdin closed (crashed)"))
        resp = self._read(timeout=timeout)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        op_ms = float(resp.get("op_ms", 0.0))
        timing = {"cmd": req.get("cmd"), "round_trip_ms": round(rt_ms, 3),
                  "op_ms": round(op_ms, 3), "ipc_ms": round(max(0.0, rt_ms - op_ms), 3)}
        self.timings.append(timing)
        self.last_timing = timing
        if not resp.get("ok"):
            raise Mem0gWorkerError(f"{req.get('cmd')} failed: {resp.get('error')}\n"
                                   f"{resp.get('traceback', '')}")
        return resp

    # ---- MemorySystemAdapter interface ------------------------------------
    def inject_fact(self, user_id: str, conversation: list[dict], infer: bool = True) -> dict:
        return self._rpc({"cmd": "add", "user_id": user_id,
                          "messages": conversation, "infer": infer}).get("result", {})

    def query(self, user_id: str, query: str, top_k: int = 10, threshold: float = 0.0) -> dict:
        res = self._rpc({"cmd": "search", "user_id": user_id, "query": query,
                         "limit": top_k}).get("result", {})
        return res if isinstance(res, dict) else {"results": res}

    def list_memories(self, user_id: str) -> list[dict]:
        res = self._rpc({"cmd": "get_all", "user_id": user_id}).get("result", {})
        if isinstance(res, dict):
            return res.get("results", [])
        return res or []

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        self._rpc({"cmd": "delete", "user_id": user_id, "memory_id": memory_id})
        return True

    def delete_all_memories(self, user_id: str) -> bool:
        self._rpc({"cmd": "delete_all", "user_id": user_id})
        return True

    def get_memory_metadata(self, user_id: str, memory_id: str) -> dict:
        return {}   # graph residue is inspected via list_graph, not per-row metadata

    # ---- graph capabilities ----------------------------------------------
    def supports_graph(self) -> bool:
        return self.arm == "graph"

    def list_graph(self, user_id: str) -> dict[str, list[dict]]:
        if self.arm != "graph":
            return {"nodes": [], "edges": []}
        r = self._rpc({"cmd": "list_graph", "user_id": user_id})
        return {"nodes": r.get("nodes", []), "edges": r.get("edges", [])}

    def graph_counts(self, user_id: str) -> dict:
        """{'nodes','edges','orphans'} for this user, straight from Neo4j — the
        instrument for the delete-propagation finding (nodes/edges before vs after
        a per-memory delete)."""
        if self.arm != "graph":
            return {"nodes": 0, "edges": 0, "orphans": 0}
        r = self._rpc({"cmd": "graph_counts", "user_id": user_id})
        return {"nodes": r.get("nodes", 0), "edges": r.get("edges", 0),
                "orphans": r.get("orphans", 0)}

    def purge_graph_value(self, user_id: str, values: list[str]) -> dict:
        """Graph-aware residual purge, kept SEPARATE from `delete_memory`.

        Native `delete_memory` removes the vector row but leaves the graph triplet,
        which `query()` still returns (a live leak — verified in Phase 1b). This
        removes graph entity nodes whose name carries the target's OWN value (narrow
        `delete_value`, mirroring v1 `planner/optimizer.py:_purge_value_artifacts`),
        and DETACH DELETE drops their edges. NOT folded into `delete_memory`, so the
        contrast holds: A0 = native delete only (leaves the graph); OURS = native
        delete + this purge. Returns node/edge counts removed + residue.
        """
        if self.arm != "graph":
            return {"nodes_removed": 0, "edges_removed": 0}
        r = self._rpc({"cmd": "purge_graph_value", "user_id": user_id,
                       "values": list(values)})
        return {k: r.get(k) for k in ("before", "after", "nodes_removed", "edges_removed")}

    def worker_versions(self) -> dict:
        return self._rpc({"cmd": "versions"})

    # ---- lifecycle --------------------------------------------------------
    def close(self) -> None:
        try:
            if self._proc and self._proc.poll() is None:
                try:
                    self._rpc({"cmd": "shutdown"}, timeout=10)
                    self._proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    self._kill()
        finally:
            if self._proc and self._proc.poll() is None:
                self._kill()
            try:
                self._errlog.close()
            except Exception:  # noqa: BLE001
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
