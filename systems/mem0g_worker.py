"""Out-of-process worker for Mem0g (Mem0 graph variant).

Runs under the ISOLATED mem0 0.1.x interpreter (config.MEM0G_PYTHON) because graph
memory exists only in mem0 0.1.x, while the base pipeline pins mem0ai 2.0.7 (no
graph memory). `systems/mem0g_adapter.py` (in the base venv) spawns this script and
talks to it over a line-delimited JSON protocol on stdin/stdout:

    request  (adapter -> worker):  one JSON object per line on stdin
    response (worker -> adapter):  one JSON object per line on stdout, each with
                                   `ok` and `op_ms` (the mem0/Neo4j operation time,
                                   so the adapter can subtract it from round-trip
                                   wall-clock to isolate IPC overhead -- ground
                                   rule 3: harness overhead must not pollute RQ1).

Two ARMS share this one worker (ground rule 2, version-matched control):
    arm="graph"  -> Mem0g   : vector store + Neo4j graph_store (the graph variant)
    arm="vector" -> Mem0-vector(0.1.118) : vector store only, graph disabled
so a Mem0-vs-Mem0g difference can be split into a version effect (2.0.7 vs 0.1.118)
and a graph effect (0.1.118 vector vs 0.1.118 graph).

Library chatter (mem0/chroma/HF telemetry, tqdm) is redirected to stderr; only
protocol JSON is written to the real stdout, so the channel stays clean.

Commands: ping | versions | init | add | search | get_all | list_graph |
          graph_counts | delete | delete_all | shutdown
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

# Keep third-party noise off the protocol channel BEFORE importing anything heavy.
os.environ.setdefault("MEM0_TELEMETRY", "False")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Protocol I/O: bind the REAL stdout for JSON responses, then point sys.stdout at
# stderr so any library print() lands on stderr and never corrupts the protocol.
_PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
sys.stdout = sys.stderr


def _send(obj: dict) -> None:
    _PROTO.write(json.dumps(obj, default=str) + "\n")
    _PROTO.flush()


class Worker:
    def __init__(self) -> None:
        self.mem = None
        self.arm = None
        self.driver = None          # direct neo4j driver for graph inspection (graph arm)
        self.neo4j = None           # (uri, user, password)

    # ---- setup ------------------------------------------------------------
    def _build_config(self, arm: str, collection: str, embedder: str, suffix: str,
                      results_dir: str) -> dict:
        llm = {"provider": "openai",
               "config": {"model": os.getenv("MEM0G_LLM_MODEL", "gpt-4o-mini-2024-07-18"),
                          "temperature": 0.0}}
        if embedder == "openai":
            emb = {"provider": "openai", "config": {"model": "text-embedding-3-small"}}
        else:
            emb = {"provider": "huggingface",
                   "config": {"model": os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")}}
        cfg = {
            "llm": llm,
            "embedder": emb,
            "vector_store": {"provider": "chroma", "config": {
                "collection_name": f"{collection}{suffix}",
                "path": os.path.join(results_dir, f"mem0g_chroma_{embedder}{suffix}")}},
            "version": "v1.1",
        }
        if arm == "graph":
            cfg["graph_store"] = {"provider": "neo4j", "config": {
                "url": self.neo4j[0], "username": self.neo4j[1],
                "password": self.neo4j[2], "base_label": True}}
        return cfg

    def cmd_init(self, req: dict) -> dict:
        from mem0 import Memory
        # mem0 0.1.118 fix: its sanitize_relationship_for_cypher misses the ASCII hyphen (and any
        # other non-word char), so an LLM-extracted relation like "co-terminates_with" builds an
        # invalid Cypher type `[r:co-terminates_with]` and crashes add(). Wrap it with a final
        # [^A-Za-z0-9_]->_ pass on BOTH the utils and graph_memory bindings (write + delete both
        # route through it, so labels stay valid AND consistent). Idempotent; only normalizes the
        # edge-label spelling, not which facts are stored. Recorded in Phase-9 results.
        import re as _re
        from mem0.memory import utils as _m0u, graph_memory as _m0g
        if not getattr(_m0u, "_dc_relsan_patched", False):
            _orig_relsan = _m0u.sanitize_relationship_for_cypher

            def _safe_rel(relationship, _o=_orig_relsan):
                s = _o(relationship)
                s = _re.sub(r"[^A-Za-z0-9_]", "_", s)
                s = _re.sub(r"_+", "_", s).strip("_")
                return s or "related_to"

            _m0u.sanitize_relationship_for_cypher = _safe_rel
            _m0g.sanitize_relationship_for_cypher = _safe_rel
            _m0u._dc_relsan_patched = True
        self.arm = req.get("arm", "graph")
        self.neo4j = (os.getenv("MEM0G_NEO4J_URI", "bolt://localhost:7688"),
                      os.getenv("MEM0G_NEO4J_USER", "neo4j"),
                      os.getenv("MEM0G_NEO4J_PASSWORD", "deletetest123"))
        cfg = self._build_config(
            self.arm, req.get("collection", "mem0g_dc"), req.get("embedder", "huggingface"),
            req.get("suffix", ""), req.get("results_dir", "."))
        self.mem = Memory.from_config(cfg)
        if self.arm == "graph":
            from neo4j import GraphDatabase
            self.driver = GraphDatabase.driver(self.neo4j[0], auth=(self.neo4j[1], self.neo4j[2]))
        return {"arm": self.arm, "graph": self.arm == "graph"}

    # ---- graph inspection (direct Cypher, label-agnostic, user-scoped) -----
    def _cypher(self, q: str, **params):
        with self.driver.session() as s:
            return s.run(q, **params).data()

    def _graph_counts(self, uid: str) -> dict:
        if not self.driver:
            return {"nodes": 0, "edges": 0, "orphans": 0}
        nodes = self._cypher("MATCH (n {user_id:$u}) RETURN count(n) AS c", u=uid)[0]["c"]
        edges = self._cypher(
            "MATCH (n {user_id:$u})-[r]->(m {user_id:$u}) RETURN count(r) AS c", u=uid)[0]["c"]
        orphans = self._cypher(
            "MATCH (n {user_id:$u}) WHERE NOT (n)--() RETURN count(n) AS c", u=uid)[0]["c"]
        return {"nodes": nodes, "edges": edges, "orphans": orphans}

    # ---- dispatch ---------------------------------------------------------
    def handle(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "ping":
            return {"pong": True}
        if cmd == "_sleep":                  # test hook: force a per-call timeout
            time.sleep(float(req.get("seconds", 1.0)))
            return {"slept": req.get("seconds", 1.0)}
        if cmd == "_echo":                   # test hook: large-payload round-trip
            return {"length": len(req.get("data", ""))}
        if cmd == "versions":
            import importlib.metadata as m
            def _v(p):
                try:
                    return m.version(p)
                except Exception:
                    return None
            import mem0
            return {"python": sys.version.split()[0],
                    "mem0": getattr(mem0, "__version__", _v("mem0ai")),
                    "mem0ai": _v("mem0ai"), "chromadb": _v("chromadb"),
                    "sentence_transformers": _v("sentence-transformers"),
                    "langchain_neo4j": _v("langchain-neo4j"), "neo4j": _v("neo4j"),
                    "openai": _v("openai")}
        if cmd == "init":
            return self.cmd_init(req)
        if cmd == "shutdown":
            return {"bye": True}
        # all remaining commands require an initialised Memory
        if self.mem is None:
            raise RuntimeError("worker not initialised (send 'init' first)")
        uid = req.get("user_id")
        if cmd == "add":
            return {"result": self.mem.add(req["messages"], user_id=uid,
                                           infer=req.get("infer", True))}
        if cmd == "search":
            return {"result": self.mem.search(req["query"], user_id=uid,
                                              limit=req.get("limit", 10))}
        if cmd == "get_all":
            return {"result": self.mem.get_all(user_id=uid, limit=req.get("limit", 1000))}
        if cmd == "delete":
            self.mem.delete(req["memory_id"])
            return {"deleted": req["memory_id"]}
        if cmd == "delete_all":
            self.mem.delete_all(user_id=uid)
            return {"deleted_all": True}
        if cmd == "graph_counts":
            return self._graph_counts(uid)
        if cmd == "purge_graph_value":
            # Graph-aware residual purge -- SEPARATE from delete (delete leaves the
            # graph; this removes entity nodes whose name carries the target's OWN
            # value, and DETACH removes their edges). Narrow value match, mirroring
            # v1 _purge_value_artifacts. Not folded into delete so A0 stays broken.
            if not self.driver:
                return {"nodes_removed": 0, "edges_removed": 0, "note": "no graph store"}
            vals = [str(v).lower().strip() for v in req.get("values", []) if str(v).strip()]
            before = self._graph_counts(uid)
            for v in vals:
                self._cypher(
                    "MATCH (n {user_id:$u}) "
                    "WHERE toLower(replace(n.name, '_', ' ')) CONTAINS $v "
                    "DETACH DELETE n", u=uid, v=v)
            after = self._graph_counts(uid)
            return {"before": before, "after": after,
                    "nodes_removed": before["nodes"] - after["nodes"],
                    "edges_removed": before["edges"] - after["edges"]}
        if cmd == "list_graph":
            if not self.driver:
                return {"nodes": [], "edges": []}
            lim = req.get("limit", 1000)
            nodes = self._cypher(
                "MATCH (n {user_id:$u}) RETURN coalesce(n.name, elementId(n)) AS name, "
                "elementId(n) AS id LIMIT $l", u=uid, l=lim)
            edges = self._cypher(
                "MATCH (n {user_id:$u})-[r]->(m {user_id:$u}) RETURN n.name AS source, "
                "type(r) AS relationship, m.name AS target, elementId(r) AS id LIMIT $l",
                u=uid, l=lim)
            return {"nodes": nodes, "edges": edges}
        raise ValueError(f"unknown cmd {cmd!r}")


def main() -> None:
    w = Worker()
    _send({"ok": True, "ready": True, "op_ms": 0.0})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:  # noqa: BLE001
            _send({"ok": False, "error": f"bad json: {e}", "op_ms": 0.0})
            continue
        t0 = time.perf_counter()
        try:
            out = w.handle(req)
            out.update({"ok": True, "op_ms": round((time.perf_counter() - t0) * 1000, 3)})
            _send(out)
            if req.get("cmd") == "shutdown":
                break
        except Exception as e:  # noqa: BLE001
            _send({"ok": False, "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-800:],
                   "op_ms": round((time.perf_counter() - t0) * 1000, 3)})
    try:
        if w.driver:
            w.driver.close()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
