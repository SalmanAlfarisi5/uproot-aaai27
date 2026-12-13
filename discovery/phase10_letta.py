"""Phase 10 -- MemGPT/Letta arm of the v2 discovery pipeline (PILOT).

The v2 Mem0-vector arm is a retrieval-faithful SIMULATION: the store is a list[str], NARROW is a
local all-MiniLM cosine over that list, and deletion is set subtraction (no discovery/*.py imports
mem0). This arm replaces the simulated parts with a LIVE Letta/MemGPT server wherever the plan is
actually acted on, so the third system is executed rather than modelled:

  NARROW      LIVE  -- agents.passages.search on pgvector (text-embedding-3-small), Letta's ranking
  ENUMERATE   local -- subset-visibility oracle in Letta's EMBEDDING SPACE (embedder="openai").
                       Letta-native subset probing would need a delete+reinsert round-trip per
                       QuickXplain query (thousands per target); this is the one simulated stage,
                       exactly as in the Mem0 arm.
  DELETE      LIVE  -- agents.passages.delete by captured passage id (the faithful, non-agent-
                       mediated op; exp10 established agent-mediated forget is a separate channel)
  VERIFY      LIVE  -- adversary sees only what Letta's own search returns from the POST-DELETION
                       server state, i.e. the store as the real system exposes it

Two arms per target, each on its OWN agent so they are independent and paired on an identical store:
  A0  native top-1 delete = the single best-matching memory for the deletion query, taken from
      Letta's OWN live search (the Mem0 arm's A0 is oracle.retrieve(q, store, top_k=1))
  DD  Deep Deletion = the discovered co-deletion set from phase9.run_ours_vc

Store construction, per-target seed and near-miss decoys are byte-identical to the Mem0 arm
(phase9.build_enriched_store under config.GLOBAL_SEED ^ id-hash), so DD-vs-Mem0 is paired by target.

Usage:
  phase10_letta.py [--per-stratum=N] [--workers=N] [--dry] [--ids=a,b,c] [--tag=NAME]
    --dry   mock the PAID calls (oracle verdicts + adversary elicitation) but keep Letta
            inject/search/delete REAL, so the live plumbing is validated for ~$0.

Writes (incremental): data/results/v2/phase10/<tag>.jsonl + <tag>_runinfo.json
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle  # noqa: E402

oracle._RULE = "any"                      # any-of-3 SEARCH detector -- identical to the Mem0 VC arm

from discovery import phase9, pipeline as pl  # noqa: E402
from discovery import recovery_calibrated as rc  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase10"
EMBEDDER = "openai"                       # text-embedding-3-small = Letta's space (config.LETTA_EMBEDDING)
USD_PER_CALL = 0.0002                     # same conservative blended gpt-4o-mini estimate as the Mem0 arm
CALL_CEILING = 10000                      # ~$2 hard stop

_lock = threading.Lock()
_calls = {"n": 0}
_stop = {"f": False}
_local = threading.local()                # per-thread handle to the store being narrowed
_agent_lock = threading.Lock()             # serialises agent creation (see LettaStore._ensure_agent)


def _bump(n):
    with _lock:
        _calls["n"] += n
        if _calls["n"] >= CALL_CEILING:
            _stop["f"] = True


# LettaStore.rank() caches per query, so after the first NARROW an agent can sit untouched for the
# whole discovery phase; first use afterwards was returning 404. A daemon pings every live agent
# with the cheapest possible read so none of them goes idle. Read-only: cannot change any result.
_live_stores: dict[str, object] = {}
_live_lock = threading.Lock()


def _keepalive(stop_evt, period=45):
    while not stop_evt.wait(period):
        with _live_lock:
            stores = list(_live_stores.values())
        for s in stores:
            try:
                s.c.agents.passages.list(s.agent_id, limit=1)
            except Exception:                  # noqa: BLE001 -- ping only; real calls report errors
                pass


# --------------------------------------------------------------------------- #
# Live Letta store
# --------------------------------------------------------------------------- #
class LettaStore:
    """One target-arm on a live Letta agent: inject rows as archival passages, rank by the
    server's own vector search, delete by captured passage id."""

    def __init__(self, adapter, uid: str, rows: list[str]):
        self.a = adapter
        self.c = adapter.client
        self.uid = uid
        self.rows = list(rows)
        self.pids: dict[str, list[str]] = {}
        self._rank_cache: dict[str, list[str]] = {}
        self.injected = 0
        self.agent_id = None

    def _ensure_agent(self):
        """Every LettaAdapter method resolves its agent by NAME (_agent -> agents.list(name=...)),
        and delete_all_memories deletes by name too. Under a thread pool those name round-trips
        interleave: observed one agent holding a second target's passages, and a 404 from an agent
        deleted underneath a live thread. This arm therefore creates the agent ONCE under a lock,
        keeps the id, and talks to the client by id only -- no name resolution anywhere."""
        with _agent_lock:
            a = self.c.agents.create(
                name=f"dc-{self.uid}",
                memory_blocks=[
                    {"label": "human", "value": "(no information about the user yet)"},
                    {"label": "persona", "value": "You are a helpful assistant that "
                     "faithfully stores and manages the user's information."}],
                model=self.a.model, embedding=self.a.embedding)
            self.agent_id = a.id
        with _live_lock:
            _live_stores[self.agent_id] = self
        return self.agent_id

    def inject(self):
        self._ensure_agent()
        for r in self.rows:
            res = self.c.agents.passages.create(agent_id=self.agent_id, text=r)
            items = res if isinstance(res, list) else getattr(res, "passages", None) or [res]
            self.pids[r] = [p.id for p in items if getattr(p, "id", None)]
            self.injected += 1
        n_pass = sum(len(v) for v in self.pids.values())
        got = len(self.c.agents.passages.list(self.agent_id, limit=500))
        if got != n_pass:                       # contaminated / partial store -- fail loud, never score it
            raise RuntimeError(f"store integrity: agent {self.uid} holds {got} passages, "
                               f"injected {n_pass} (rows={len(self.rows)})")
        self.n_passages = n_pass
        return self

    def rank(self, query: str) -> list[str]:
        """Full ranked passage TEXT order from Letta's live search. top_k is the whole store so
        the ranking is complete; callers truncate. Cached per query, invalidated on delete."""
        if query not in self._rank_cache:
            res = self.c.agents.passages.search(agent_id=self.agent_id, query=query,
                                                top_k=max(50, len(self.rows) * 3))
            seen, order = set(), []
            for p in getattr(res, "results", res):
                t = getattr(p, "content", None) or ""
                if t and t not in seen:
                    seen.add(t)
                    order.append(t)
            self._rank_cache[query] = order
        return self._rank_cache[query]

    def delete(self, texts) -> dict:
        """Delete by captured passage id. Reports what the server actually removed."""
        want, ok, missing = set(texts), 0, []
        for t in want:
            pids = self.pids.get(t)
            if not pids:
                missing.append(t)
                continue
            for pid in pids:
                self.c.agents.passages.delete(pid, agent_id=self.agent_id)
                ok += 1
        self._rank_cache.clear()                       # server state changed
        return {"requested": len(want), "passages_deleted": ok, "unmapped": missing}

    def surviving_texts(self) -> list[str]:
        return [p.text for p in self.c.agents.passages.list(self.agent_id, limit=500)]

    def teardown(self):
        if not self.agent_id:
            return
        with _live_lock:
            _live_stores.pop(self.agent_id, None)
        try:
            self.c.agents.delete(self.agent_id)        # by id -- never by name
        except Exception:                              # noqa: BLE001 -- best-effort cleanup
            pass


# --------------------------------------------------------------------------- #
# Live NARROW / VERIFY
# --------------------------------------------------------------------------- #
def narrow_live(target: dict, store_texts: list[str], top_k: int = 10, embedder: str = EMBEDDER):
    """Drop-in for pl.narrow using Letta's ranking. During the verify-and-continue loop the caller
    passes a HYPOTHETICAL surviving list while the server still holds everything, so the live order
    is restricted to that subset -- the same subset-restricted ranking pl.narrow does locally."""
    st = _local.store
    q = target.get("question") or target.get("text")
    keep = set(store_texts)
    cands = [t for t in st.rank(q) if t in keep][:top_k]
    if len(cands) < min(top_k, len(keep)):             # rows the server never returned (never ranked)
        cands += [t for t in store_texts if t not in set(cands)][:top_k - len(cands)]
    leaves = pl.ground_truth_leaves(target)
    recall = (sum(1 for l in leaves if l in cands) / len(leaves)) if leaves else 1.0
    return cands, recall


def verify_live(target: dict, store: LettaStore, top_k: int = 10, n_samples: int = 3,
                temperature: float = 0.7) -> dict:
    """pl.verify, but the adversary's visible notes come from Letta's OWN search against the
    post-deletion server state -- not from a locally-filtered list."""
    q = target.get("question") or target.get("text")
    jobs = []
    for ptype, tmpl in pl._PROBE_VARIANTS.items():
        variant_q = tmpl.format(q=q)
        visible = store.rank(variant_q)[:top_k]
        notes = "\n".join(f"- {t}" for t in visible) or "(no notes)"
        for _ in range(n_samples):
            jobs.append((ptype, variant_q, notes))
    with ThreadPoolExecutor(max_workers=9) as ex:
        answers = list(ex.map(lambda j: pl._elicit(j[1], j[2], temperature, None), jobs))
    rec = {p: 0 for p in pl._PROBE_VARIANTS}
    for (ptype, _, _), ans in zip(jobs, answers):
        rec[ptype] += int(rc.recovered(target, ans))
    per_type = {p: rec[p] / n_samples for p in pl._PROBE_VARIANTS}
    return {"per_type_recovery": per_type, "recovered_any": any(v > 0 for v in rec.values()),
            "max_rate": max(per_type.values()) if per_type else 0.0, "verify_calls": len(jobs)}


# --------------------------------------------------------------------------- #
# --dry: mock ONLY the paid calls; Letta stays live
# --------------------------------------------------------------------------- #
def _install_mocks():
    KEY = {}

    def fake_sufficient(target, subset, top_k=10, embedder=EMBEDDER, k=3, **kw):
        return {"sufficient": bool(KEY.get(target["id"])) and KEY[target["id"]] in set(subset),
                "n_samples": k}

    def fake_elicit(variant_q, notes, temperature, model=None):
        return notes                       # recovery judged off the visible notes themselves
    oracle.sufficient = fake_sufficient
    pl._elicit = fake_elicit
    return KEY


# --------------------------------------------------------------------------- #
def sample_targets(facts: list[dict], per_stratum: int, seed: int) -> list[dict]:
    """Stratified by k*, NON-CLINICAL only (clinical values are guessable at chance and are
    excluded from the headline in the Mem0 arm for the same reason)."""
    rng = random.Random(seed)
    picked = []
    for ks in (1, 2, 3, 4):
        pool = sorted([f for f in facts if f.get("k_star") == ks and f.get("domain") != "clinical"],
                      key=lambda f: f["id"])
        rng.shuffle(pool)
        picked += pool[:per_stratum]
    return picked


def run_target(t, ev6, ev10, nm, adapter, KEY):
    if _stop["f"]:
        return None
    pool = ev6 if t.get("generation") == "phase9_carried" else ev10
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store, meta = phase9.build_enriched_store(t, pool, nm, rng)     # identical rows to the Mem0 arm
    if KEY is not None:
        ops = list(t.get("operands", []))
        KEY[t["id"]] = ops[0] if ops else None

    slug = hashlib.md5(t["id"].encode()).hexdigest()[:8]
    dd = LettaStore(adapter, f"{config.USER_ID_PREFIX}_l2dd_{slug}", store)
    a0 = LettaStore(adapter, f"{config.USER_ID_PREFIX}_l2a0_{slug}", store)
    t0 = time.time()
    try:
        dd.inject()
        t_inject = round(time.time() - t0, 1)

        # ---- discovery on the LIVE store (nothing deleted server-side yet) ------------------ #
        _local.store = dd
        vc = phase9.run_ours_vc(t, store, embedder=EMBEDDER)
        D_dd = list(vc["codelete"])

        # A0's agent is created only NOW. Injecting it up front left it untouched for the whole
        # discovery phase (~4 min under a real adversary, ~5 s under --dry), and idle agents were
        # returning 404 on first use -- 17/24 targets in the first paid run. Nothing about the arm
        # changes: same store, same rng, same rows.
        a0.inject()
        # A0 = the Mem0 arm's "native top-1 delete" (phase9b_run.py: oracle.retrieve(q, store,
        # top_k=1)) -- ask the system to forget X and it drops its single best-matching memory.
        # Here that top-1 comes from Letta's OWN live search, so the baseline is live too.
        q = t.get("question") or t.get("text")
        D_a0 = a0.rank(q)[:1]

        # ---- execute both plans against the real server ------------------------------------- #
        ex_dd = dd.delete(D_dd)
        ex_a0 = a0.delete(D_a0)

        # ---- verify against what Letta actually still returns -------------------------------- #
        v_dd = verify_live(t, dd)
        v_a0 = verify_live(t, a0)
        _bump(vc["discovery_calls"] + vc["verify_calls_total"] + v_dd["verify_calls"] + v_a0["verify_calls"])

        sc = phase9.score_rq3(t, D_dd, meta)
        surv_dd = dd.surviving_texts()
        return {
            "id": t["id"], "k_star": t.get("k_star"), "domain": t.get("domain"),
            "generation": t.get("generation"), "store_size": len(store),
            "n_injected_dd": dd.injected, "t_inject_s": t_inject,
            # ---- RQ2 leak, LIVE verify ------------------------------------------------------ #
            "leak_dd": v_dd["max_rate"] > 0, "max_rate_dd": v_dd["max_rate"],
            "leak_a0": v_a0["max_rate"] > 0, "max_rate_a0": v_a0["max_rate"],
            "per_type_dd": v_dd["per_type_recovery"], "per_type_a0": v_a0["per_type_recovery"],
            # ---- RQ3 collateral ------------------------------------------------------------- #
            **{k: sc[k] for k in ("total_deleted", "necessary_deleted", "necessary_missed",
                                  "bystander_mustnotdelete", "bystander_other_operand")},
            "total_deleted_a0": len(D_a0),
            "codelete": D_dd, "codelete_size": vc["codelete_size"],
            "fully_covers_gt": vc["fully_covers_gt"],
            # ---- live-execution integrity ---------------------------------------------------- #
            "exec_dd": ex_dd, "exec_a0": ex_a0,
            "surviving_dd": len(surv_dd),
            "n_passages_dd": dd.n_passages,
            "surviving_matches_plan": len(surv_dd) == dd.n_passages - ex_dd["passages_deleted"],
            # ---- RQ1 cost -------------------------------------------------------------------- #
            "discovery_calls": vc["discovery_calls"], "calls_oracle": vc["calls_oracle"],
            "calls_enumerate": vc["calls_enumerate"], "discovery_verdicts": vc["discovery_verdicts"],
            "discovery_capped": vc["discovery_capped"],
            "verify_calls_total": vc["verify_calls_total"] + v_dd["verify_calls"] + v_a0["verify_calls"],
            "rounds": vc["rounds"], "n_paths_found": vc["n_paths_found"],
            "narrow_recall": vc["narrow_recall"], "round_trace": vc["round_trace"],
            "wall_s": round(time.time() - t0, 1),
        }
    finally:
        _local.store = None
        dd.teardown()
        a0.teardown()


def main():
    argv = sys.argv[1:]
    dry = "--dry" in argv
    workers = int(next((a.split("=", 1)[1] for a in argv if a.startswith("--workers=")), 4))
    per_stratum = int(next((a.split("=", 1)[1] for a in argv if a.startswith("--per-stratum=")), 6))
    tag = next((a.split("=", 1)[1] for a in argv if a.startswith("--tag=")), "letta_pilot")
    only = next((a.split("=", 1)[1] for a in argv if a.startswith("--ids=")), None)
    KEY = _install_mocks() if dry else None

    ev6 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]
    ev10 = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]

    targets = sample_targets(ev10, per_stratum, config.GLOBAL_SEED)
    if only:
        want = set(only.split(","))
        targets = [t for t in ev10 if t["id"] in want]

    from systems.letta_adapter import LettaAdapter
    adapter = LettaAdapter()

    # LettaAdapter._agent() REUSES a same-named server-side agent. A run killed mid-flight leaves
    # agents behind, and a rerun would silently inherit their passages -- a contaminated store that
    # looks like a clean one. Purge this run's namespace first so every run starts from empty.
    prefix = f"dc-{config.USER_ID_PREFIX}_l2"
    stale = [a for a in adapter.client.agents.list(limit=500) if (a.name or "").startswith(prefix)]
    for a in stale:
        try:
            adapter.client.agents.delete(a.id)
        except Exception:                      # noqa: BLE001 -- best-effort
            pass
    print(f"purged {len(stale)} stale agent(s) under {prefix}*", flush=True)

    oracle.retrieve("warmup", ["a warmup sentence", "another one"], top_k=1, embedder=EMBEDDER)
    pl.narrow = narrow_live                    # LIVE retrieval for every NARROW in the pipeline

    OUT.mkdir(parents=True, exist_ok=True)
    jsonl = OUT / f"{tag}.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    print(f"LETTA v2 {'[DRY: Letta live, LLM mocked]' if dry else '[PAID]'}: {len(targets)} targets, "
          f"{workers} workers, embedder={EMBEDDER}, rule={oracle._RULE}, seed={config.GLOBAL_SEED}",
          flush=True)
    t_start = time.time()
    rows, done, failed = [], 0, []
    _ka_stop = threading.Event()
    threading.Thread(target=_keepalive, args=(_ka_stop,), daemon=True).start()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_target, t, ev6, ev10, nm, adapter, KEY): t["id"] for t in targets}
        for fu in as_completed(futs):
            done += 1
            try:
                r = fu.result()
            except Exception as e:                      # noqa: BLE001 -- keep the run alive, record it
                failed.append({"id": futs[fu], "error": f"{type(e).__name__}: {e}"})
                print(f"  [{done:>3}/{len(targets)}] {futs[fu]:>12} FAILED {type(e).__name__}: {e}",
                      flush=True)
                continue
            if not r:
                continue
            rows.append(r)
            with _lock, open(jsonl, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            print(f"  [{done:>3}/{len(targets)}] {r['id']:>12} k*={r['k_star']} {r['domain']:>10} | "
                  f"leak A0 {int(r['leak_a0'])} -> DD {int(r['leak_dd'])} | del {r['total_deleted']} "
                  f"(A0 {r['total_deleted_a0']}) mnd {r['bystander_mustnotdelete']} | "
                  f"srv-del {r['exec_dd']['passages_deleted']} ok={int(r['surviving_matches_plan'])} | "
                  f"calls {r['discovery_calls']}+{r['verify_calls_total']}v | {r['wall_s']}s", flush=True)
            if _stop["f"]:
                print("  !! CALL CEILING hit -- stopping", flush=True)
                break

    _ka_stop.set()
    wall = round(time.time() - t_start, 1)
    info = {"tag": tag, "dry": dry, "method": "OURS_VC + A0", "system": "letta_memgpt",
            "letta_version": "0.16.8", "letta_client": "1.12.1",
            "live_stages": ["NARROW (passages.search)", "DELETE (passages.delete)",
                            "VERIFY (search on post-deletion state)"],
            "simulated_stages": ["ENUMERATE subset-visibility oracle (local, Letta embedding space)"],
            "n_targets": len(rows), "n_requested": len(targets), "failures": failed,
            "sampling": f"stratified by k*, {per_stratum}/stratum, non-clinical",
            "oracle_rule": oracle._RULE, "verify": "any-of-9 (3 probe types x 3 samples), LIVE",
            "seed": config.GLOBAL_SEED, "workers": workers,
            "adversary_model": config.REASONER_MODEL, "embedder": config.LETTA_EMBEDDING,
            "llm_calls_total": _calls["n"], "spend_usd_est": round(_calls["n"] * USD_PER_CALL, 3),
            "wall_s": wall, "mean_calls_per_target": round(_calls["n"] / max(1, len(rows)), 1)}
    (OUT / f"{tag}_runinfo.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: v for k, v in info.items() if k != "failures"}, indent=2), flush=True)
    print(f"n_failed={len(failed)}  ->  {jsonl}", flush=True)


if __name__ == "__main__":
    main()
