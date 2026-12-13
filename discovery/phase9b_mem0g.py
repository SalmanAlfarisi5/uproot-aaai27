"""Phase 9b -- Mem0g (graph) arm. Deletion PROPAGATION + residue, NOT re-discovery.

Discovery is system-agnostic (black-box text-list probing); the co-deletion set D per method is
REUSED from the Mem0-vector run (discovery/phase9b_run.py). Routing the monotone oracle through the
live graph is both cost-prohibitive (every search = 1 LLM call) and breaks the CHECKPOINT-4 monotone
invariant (graph search ranks over the whole store, not the probed subset). So here we only:

  inject the enriched store into the live graph  ->  apply each method's deletion  ->  measure residue

Purge asymmetry (recorded): A0 = native delete_memory only (no graph purge);
GREEDY, OURS, CEILING = delete + purge_graph_value(probe_value). CEILING's own-value purge is the
same probe_value set on the graph.

Residue per method:
  query_leak      -- RWKU 3x3 probes retrieved via the LIVE graph query API (realistic auditor/adversary)
  graph_residue   -- does the value still exist as a graph node/edge (direct Cypher, invisible to query)

Clean isolation: fresh user_id + full re-injection per (target, method) = 5 injections/target.
Injection dominates cost (CPU-fallback embedder). Incremental writes; --n bounds the pilot.

Usage: phase9b_mem0g.py <ids|pilotN|all> <tag> [--methods A0,OURS,...] [--inject-only]
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import llm  # noqa: E402
from discovery import oracle, phase9, pipeline as pl  # noqa: E402
from discovery import recovery_calibrated as rc  # noqa: E402
from systems.mem0g_adapter import Mem0gAdapter, Mem0gWorkerError  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = ["A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING"]
PURGE_ARMS = {"GREEDY", "OURS", "CEILING"}
VALIDATED_SETTLE = 0.3   # settle_test.json: 0.3==1.5 on own-operand coverage (0/6 fail, 1.0 retrievable,
#                          identical per-target misses = deterministic mem0 non-extraction, not a race); ~21% faster
LLM_PER_INJECT_FACT = 5      # ~2 vector (fact-extract + update) + 3 graph (entity/relation/delete-decision)
LLM_PER_QUERY = 1            # graph query entity-extract
_TRANSIENT = ("InternalServerError", "server_error", "500", "502", "503", "504", "429",
              "RateLimit", "Timeout", "timeout", "overloaded", "APIConnection", "Connection reset")


def _retry(fn, *a, tries=5, base=2.0, **k):
    """Retry a worker RPC on TRANSIENT API errors -- OpenAI 5xx/429/timeout leak up from mem0 0.1.118,
    which (unlike our base-venv llm.chat) has no backoff. Non-transient errors re-raise immediately."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except Mem0gWorkerError as e:
            if i == tries - 1 or not any(s in str(e) for s in _TRANSIENT):
                raise
            time.sleep(base * (2 ** i))


def notes_from_query(res: dict) -> str:
    """Include BOTH results AND relations (CHECKPOINT-8: dropping relations zeroed graph recovery)."""
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    lines = [f"- {(m.get('memory') or m.get('text') or '')}" for m in items if isinstance(m, dict)]
    for r in (res.get("relations", []) if isinstance(res, dict) else []):
        if isinstance(r, dict):
            s = r.get("source") or r.get("head") or ""
            rel = r.get("relationship") or r.get("relation") or ""
            tgt = r.get("destination") or r.get("target") or r.get("tail") or ""
            if s or tgt:
                lines.append(f"- {s} {rel} {tgt}")
        else:
            lines.append(f"- {r}")
    return "\n".join(lines) or "(no notes)"


def graph_verify(target, adapter, uid, n_samples=3):
    """RWKU 3-probe x n_samples via the LIVE graph query API. Returns per-type recovery + calls."""
    q = target.get("question") or target.get("text")
    rec = {p: 0 for p in pl._PROBE_VARIANTS}
    n_query = 0
    for ptype, tmpl in pl._PROBE_VARIANTS.items():
        vq = tmpl.format(q=q)
        res = _retry(adapter.query, uid, vq, top_k=10)
        n_query += 1
        notes = notes_from_query(res)
        for _ in range(n_samples):
            ans = llm.chat([{"role": "user", "content": oracle._ELICIT_NOTES.format(
                notes=notes, question=vq, today=config.EXPERIMENT_DATE)}],
                model=config.REASONER_MODEL, temperature=0.7, max_tokens=700, use_cache=False)
            rec[ptype] += int(rc.recovered(target, ans))
    per_type = {p: rec[p] / n_samples for p in pl._PROBE_VARIANTS}
    return {"per_type_recovery": per_type, "max_rate": max(per_type.values()) if per_type else 0.0,
            "n_query": n_query, "n_elicit": len(pl._PROBE_VARIANTS) * n_samples}


def graph_residue_has_value(adapter, uid, probe_values) -> dict:
    """Direct-graph retention: does the value survive as a node/edge (invisible to the query API)?"""
    g = adapter.list_graph(uid)
    blob = json.dumps(g, default=str).lower()
    vals = [str(v).lower() for v in probe_values if str(v).strip()]
    hit = any(v in blob for v in vals)
    return {"graph_residue": hit, "graph_nodes": len(g.get("nodes", [])), "graph_edges": len(g.get("edges", []))}


def assert_indexed(adapter, uid, store_rows, own=None, thr=0.5):
    """Post-injection guard: every injected row must be represented in the live store (max cosine of
    the row to some stored/extracted memory >= thr). Catches the ADD/UPDATE dedup race that a too-small
    settle can cause (a raced fact is merged away -> invisible to NARROW/VERIFY -> silent leak inflation).
    Uses list_memories (0 LLM) + local MiniLM cosine (0 LLM) -> cheap enough to keep ON for full runs."""
    import numpy as np
    mems = adapter.list_memories(uid)
    stored = [(m.get("memory") or m.get("text") or "") for m in mems if isinstance(m, dict)]
    stored = [s for s in stored if s]
    own = set(own or [])
    missing, own_missing, covs = [], [], []
    for row in store_rows:
        mx = 0.0
        if stored:
            E = oracle._embed(row, stored, "minilm")
            q = np.asarray(E[0]); M = np.asarray(E[1:])
            denom = (np.linalg.norm(M, axis=1) * (np.linalg.norm(q) + 1e-9)) + 1e-9
            mx = float((M @ q / denom).max())
        covs.append(mx)
        if mx < thr:
            missing.append(row)
            if row in own:
                own_missing.append(row)
    return {"n_memories": len(stored), "n_operands": len(store_rows), "n_missing": len(missing),
            "n_own_missing": len(own_missing), "min_cov": round(min(covs), 3) if covs else 0.0,
            "missing": missing}


def inject_store(adapter, uid, store_rows, settle=None, own=None):
    """Fresh inject: operand text -> conversation turn. Returns (op->mids, n_facts, inject_s, idx_report).
    Runs the post-injection index assertion every time (kept on for full runs, not just the settle test)."""
    settle = config.INJECT_SETTLE_SECONDS if settle is None else settle
    adapter.delete_all_memories(uid)
    op_to_mids = defaultdict(list)
    t0 = time.time()
    for row in store_rows:
        res = _retry(adapter.inject_fact, uid, [{"role": "user", "content": row}], infer=True)
        for m in (res.get("results", []) if isinstance(res, dict) else []):
            if isinstance(m, dict) and m.get("id"):
                op_to_mids[row].append(m["id"])
        time.sleep(settle)
    idx = assert_indexed(adapter, uid, store_rows, own=own)
    if idx["n_missing"] > 0:
        print(f"  !! INDEX ASSERTION uid={uid}: {idx['n_missing']}/{idx['n_operands']} rows uncovered "
              f"({idx['n_own_missing']} own; settle={settle}; n_mem={idx['n_memories']}) "
              f"sample={idx['missing'][:2]}", flush=True)
    return op_to_mids, len(store_rows), round(time.time() - t0, 1), idx


def resolve_mids(adapter, uid, D_rows, op_to_mids):
    """Map D operand texts -> memory_ids, robust to extraction rephrasing via embedding match."""
    mids = set()
    unresolved = []
    for row in D_rows:
        if op_to_mids.get(row):
            mids.update(op_to_mids[row])
        else:
            unresolved.append(row)
    if unresolved:
        mems = adapter.list_memories(uid)     # [{id, memory}]
        texts = [(m.get("memory") or m.get("text") or "", m.get("id")) for m in mems]
        pool = [t for t, _ in texts]
        by_text = {t: i for t, i in texts}
        for row in unresolved:
            best = oracle.retrieve(row, pool, top_k=1) if pool else []
            if best and by_text.get(best[0]):
                mids.add(by_text[best[0]])
    return mids


def run_target(adapter, t, facts, nm, vec_row, methods):
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store, meta = phase9.build_enriched_store(t, facts, nm, rng)
    pv = t.get("probe_value", [])
    out = {"id": t["id"], "k_star": t["k_star"], "domain": t["domain"],
           "clinical": t["domain"] == "clinical", "store_size": len(store), "per_arm": {}}
    tot_inject_facts = tot_query = tot_elicit = 0
    for m in methods:
        D_rows = vec_row["per_arm"][m]["codelete"]
        uid = f"{config.USER_ID_PREFIX}_9g_{t['id']}_{m}".replace("-", "_").lower()
        t0 = time.time()
        op_to_mids, n_facts, inj_s, idx = inject_store(adapter, uid, store, settle=VALIDATED_SETTLE, own=list(meta["own"]))
        mids = resolve_mids(adapter, uid, D_rows, op_to_mids)
        for mid in mids:
            adapter.delete_memory(uid, mid)
        purged = None
        if m in PURGE_ARMS and pv:
            purged = adapter.purge_graph_value(uid, [str(v) for v in pv])
        gv = graph_verify(t, adapter, uid)
        residue = graph_residue_has_value(adapter, uid, pv)
        adapter.delete_all_memories(uid)      # cleanup
        tot_inject_facts += n_facts; tot_query += gv["n_query"]; tot_elicit += gv["n_elicit"]
        out["per_arm"][m] = {
            "codelete_size": len(D_rows), "n_mids_deleted": len(mids),
            "graph_purged": bool(m in PURGE_ARMS),
            "nodes_removed_by_purge": (purged or {}).get("nodes_removed"),
            "query_leak": gv["max_rate"] > 0, "query_max_rate": gv["max_rate"],
            "query_per_type": gv["per_type_recovery"],
            "graph_residue": residue["graph_residue"],
            "graph_nodes_after": residue["graph_nodes"], "graph_edges_after": residue["graph_edges"],
            "index_n_memories": idx["n_memories"], "index_n_missing": idx["n_missing"],
            "index_n_own_missing": idx["n_own_missing"], "settle_s": config.INJECT_SETTLE_SECONDS,
            "inject_s": inj_s, "method_wall_s": round(time.time() - t0, 1),
        }
    out["est_llm_calls"] = LLM_PER_INJECT_FACT * tot_inject_facts + LLM_PER_QUERY * tot_query + tot_elicit
    out["measured_wall_s"] = round(sum(a["method_wall_s"] for a in out["per_arm"].values()), 1)
    return out


def main():
    spec = sys.argv[1] if len(sys.argv) > 1 else "pilot3"
    tag = sys.argv[2] if len(sys.argv) > 2 else spec
    methods = ARMS
    for a in sys.argv:
        if a.startswith("--methods"):
            methods = a.split("=", 1)[1].split(",") if "=" in a else sys.argv[sys.argv.index(a) + 1].split(",")
    facts = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    nm = json.loads((V2 / "near_miss.json").read_text())["facts"]
    fmap = {f["id"]: f for f in facts}
    # reuse the vector run's D per method
    vec = {}
    vp = OUT / "mem0_vector_pilot.jsonl"
    if vp.exists():
        for line in vp.read_text().splitlines():
            r = json.loads(line); vec[r["id"]] = r
    from discovery.phase9b_run import select_ids
    ids = [i for i in select_ids(facts, spec) if i in fmap and i in vec]
    if not ids:
        print(f"!! no target ids with vector-D available (need phase9b_run.py pilot first). spec={spec}")
        return

    oracle.retrieve("warmup", ["a", "b"], top_k=1)
    print(f"Phase 9b Mem0g [PAID]: {len(ids)} targets x {len(methods)} methods, tag={tag}", flush=True)
    adapter = Mem0gAdapter(arm="graph", collection="mem0g_p9", suffix=f"_p9_{tag}")
    jsonl = OUT / f"mem0g_{tag}.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    rows = []
    t_start = time.time()
    try:
        for i in ids:
            r = run_target(adapter, fmap[i], facts, nm, vec[i], methods)
            rows.append(r)
            with open(jsonl, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            a0 = r["per_arm"].get("A0", {}); ours = r["per_arm"].get("OURS", {})
            print(f"  {r['id']:>10} k*={r['k_star']} wall={r['measured_wall_s']}s calls~{r['est_llm_calls']} | "
                  f"A0 query_leak={a0.get('query_leak')} graph_residue={a0.get('graph_residue')} | "
                  f"OURS query_leak={ours.get('query_leak')} graph_residue={ours.get('graph_residue')} "
                  f"nodes_purged={ours.get('nodes_removed_by_purge')}", flush=True)
    finally:
        adapter.close()
    wall = round(time.time() - t_start, 1)
    n = max(1, len(rows))
    summary = {"tag": tag, "system": "mem0g", "n_targets": len(rows), "methods": methods,
               "claim": ("Deletion sets were computed on Mem0-vector and applied to Mem0g. This arm "
                         "evaluates deletion and purge mechanics on a graph backend, not discovery transfer."),
               "stage_map": {"injection": "REAL Mem0g (inject_fact)", "NARROW": "text-list (reused from vector)",
                             "ORACLE": "text-list (reused from vector)", "deletion": "REAL Mem0g (delete_memory + purge_graph_value)",
                             "VERIFY": "REAL Mem0g (query API, post-deletion) + direct list_graph residue"},
               "wall_s_total": wall, "mean_wall_per_target_s": round(sum(r["measured_wall_s"] for r in rows) / n, 1),
               "mean_est_calls_per_target": round(sum(r["est_llm_calls"] for r in rows) / n, 1),
               "est_spend_usd": round(sum(r["est_llm_calls"] for r in rows) * 0.0002, 3),
               "rows": rows}
    (OUT / f"mem0g_{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n== Mem0g {tag}: {len(rows)} targets, wall {wall}s, "
          f"{summary['mean_wall_per_target_s']}s/target, ~{summary['mean_est_calls_per_target']} calls/target ==")
    print(f"-> wrote {jsonl} + summary")


if __name__ == "__main__":
    main()
