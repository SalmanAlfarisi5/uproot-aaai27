"""Track B (Phase 10) -- Mem0g DELETION + VERIFY on the pre-staged stores.

Attaches to the persistent stores from phase9b_mem0g_inject.py (via mem0g_stage_manifest.json), reuses
the Mem0-vector deletion sets per method, applies the purge asymmetry, and measures on the LIVE graph:
  graph_residue  -- does the value survive as a node/edge?  (per-target + pooled; the strong result)
  query-API leak -- 3-probe x 3-sample recovery through mem0g.search  (POOLED only; n=35 too small to stratify)

Purge asymmetry: A0 = native delete only. OURS_no_purge = native delete D0, NO purge. OURS = native delete
D0 (+ any own-value rows) + purge_graph_value. GREEDY, CEILING = native delete + purge.
OURS_no_purge and OURS SHARE one store (the 'chain' uid): delete D0 -> measure OURS_no_purge -> delete the
extra own-value rows + purge -> measure OURS. A0/GREEDY/CEILING each use their own staged store.

First runs a NESTING-EQUIVALENCE check on 3 targets (chain-sequential OURS vs a fresh-injected control).
Full RQ1 instrumentation (planning reused from vector; deletion + verification measured here).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, phase9  # noqa: E402
from discovery.phase9b_mem0g import (VALIDATED_SETTLE, _retry, graph_residue_has_value,  # noqa: E402
                                     graph_verify, inject_store, resolve_mids)
from systems.mem0g_adapter import Mem0gAdapter  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
ARMS = ["A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING"]
PURGE_ARMS = {"GREEDY", "OURS", "CEILING"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def _delete_rows(adapter, uid, rows):
    mids = resolve_mids(adapter, uid, rows, {}) if rows else set()   # {} -> resolve by embedding match on live store
    for mid in mids:
        _retry(adapter.delete_memory, uid, mid)
    return len(mids)


def measure(adapter, uid, target, pv):
    t = time.time()
    gv = graph_verify(target, adapter, uid)
    ms_ver = round((time.time() - t) * 1000, 1)
    res = graph_residue_has_value(adapter, uid, pv)
    return {"query_leak": gv["max_rate"] > 0, "query_max_rate": gv["max_rate"],
            "query_per_type": gv["per_type_recovery"], "n_query": gv["n_query"], "n_elicit": gv["n_elicit"],
            "graph_residue": res["graph_residue"], "graph_nodes": res["graph_nodes"],
            "graph_edges": res["graph_edges"], "ms_verification": ms_ver}


def run_target(adapter, t, uids, vec_row):
    pv = [str(v) for v in t.get("probe_value", [])]
    pa = vec_row["per_arm"]
    out = {}

    # --- A0 / GREEDY / CEILING: own store, delete (+purge for GREEDY/CEILING), measure ---
    for m in ("A0", "GREEDY", "CEILING"):
        uid = uids[{"A0": "a0", "GREEDY": "greedy", "CEILING": "ceiling"}[m]]
        t0 = time.time()
        nmid = _delete_rows(adapter, uid, pa[m]["codelete"])
        purged = _retry(adapter.purge_graph_value, uid, pv) if (m in PURGE_ARMS and pv) else None
        ms_del = round((time.time() - t0) * 1000, 1)
        mrec = measure(adapter, uid, t, pv)
        out[m] = {**mrec, "n_mids_deleted": nmid, "nodes_removed_by_purge": (purged or {}).get("nodes_removed"),
                  "ms_deletion": ms_del, "llm_calls_planning": pa[m]["planning_calls"],
                  "llm_calls_verification": mrec["n_query"] + mrec["n_elicit"]}

    # --- chain store: OURS_no_purge -> OURS (shared discovery) ---
    uid = uids["chain"]
    D0 = pa["OURS_no_purge"]["codelete"]
    OURS_rows = pa["OURS"]["codelete"]
    extra = [r for r in OURS_rows if r not in set(D0)]     # own-value rows beyond the hitting set
    t0 = time.time(); nmid0 = _delete_rows(adapter, uid, D0); ms_del_np = round((time.time() - t0) * 1000, 1)
    m_np = measure(adapter, uid, t, pv)
    t0 = time.time(); nmidx = _delete_rows(adapter, uid, extra)
    purged = _retry(adapter.purge_graph_value, uid, pv) if pv else None
    ms_del_ours = round((time.time() - t0) * 1000, 1)
    m_ours = measure(adapter, uid, t, pv)
    out["OURS_no_purge"] = {**m_np, "n_mids_deleted": nmid0, "nodes_removed_by_purge": None,
                            "ms_deletion": ms_del_np, "llm_calls_planning": pa["OURS_no_purge"]["planning_calls"],
                            "llm_calls_verification": m_np["n_query"] + m_np["n_elicit"]}
    out["OURS"] = {**m_ours, "n_mids_deleted": nmid0 + nmidx, "nodes_removed_by_purge": (purged or {}).get("nodes_removed"),
                   "ms_deletion": round(ms_del_np + ms_del_ours, 1),   # cumulative deletion cost on the store
                   "llm_calls_planning": vec_row.get("discovery_calls", 0),
                   "llm_calls_verification": m_ours["n_query"] + m_ours["n_elicit"]}
    for m in ARMS:
        o = out[m]
        o["llm_calls_total"] = o["llm_calls_planning"] + o["llm_calls_verification"]
        o["ms_total_deletion_op"] = o["ms_deletion"]   # narrow+planning were on Mem0-vector (reused); see note
    return out


def nesting_check(adapter, facts_map, facts_list, nm, vec, ids):
    """Verify chain-sequential OURS == fresh-build-minus-rows OURS on 3 targets, on FRESH control stores
    (does not touch the staged stores). 'seq' = delete D0, measure OURS_no_purge, delete extra + purge,
    measure OURS. 'ctl' = single-shot delete (D0 ∪ extra) + purge, measure OURS. They must match."""
    import random
    checks = []
    for i in ids[:3]:
        t = facts_map[i]; pv = [str(v) for v in t.get("probe_value", [])]
        pa = vec[i]["per_arm"]; D0 = pa["OURS_no_purge"]["codelete"]; OURS_rows = pa["OURS"]["codelete"]
        extra = [r for r in OURS_rows if r not in set(D0)]
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, meta = phase9.build_enriched_store(t, facts_list, nm, rng)
        own = list(meta["own"])
        us = f"nestseq_{i}".lower().replace("-", "_")
        inject_store(adapter, us, store, settle=VALIDATED_SETTLE, own=own)
        _delete_rows(adapter, us, D0); measure(adapter, us, t, pv)          # OURS_no_purge step (read-only measure)
        _delete_rows(adapter, us, extra)
        if pv:
            _retry(adapter.purge_graph_value, us, pv)
        seq = measure(adapter, us, t, pv); adapter.delete_all_memories(us)
        uc = f"nestctl_{i}".lower().replace("-", "_")
        inject_store(adapter, uc, store, settle=VALIDATED_SETTLE, own=own)
        _delete_rows(adapter, uc, list(set(D0) | set(extra)))
        if pv:
            _retry(adapter.purge_graph_value, uc, pv)
        ctl = measure(adapter, uc, t, pv); adapter.delete_all_memories(uc)
        match = (seq["graph_residue"] == ctl["graph_residue"]) and (seq["query_leak"] == ctl["query_leak"])
        checks.append({"id": i, "match": match, "seq_residue": seq["graph_residue"], "ctl_residue": ctl["graph_residue"],
                       "seq_query_leak": seq["query_leak"], "ctl_query_leak": ctl["query_leak"]})
        print(f"  nesting-check {i}: match={match} (seq residue/qleak {seq['graph_residue']}/{seq['query_leak']} "
              f"vs ctl {ctl['graph_residue']}/{ctl['query_leak']})", flush=True)
    return checks


def main():
    manifest = json.loads((OUT / "mem0g_stage_manifest.json").read_text())
    staged = {tid: {role: r["uid"] for role, r in v["roles"].items() if r.get("staged")}
              for tid, v in manifest["targets"].items()}
    staged = {tid: u for tid, u in staged.items() if all(k in u for k in ("a0", "chain", "greedy", "ceiling"))}
    facts = {f["id"]: f for f in json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]}
    vec = {}
    for line in (OUT / "mem0_vector_all.jsonl").read_text().splitlines():
        r = json.loads(line); vec[r["id"]] = r
    ids = [i for i in staged if i in vec and i in facts]
    oracle.retrieve("warmup", ["a", "b"], top_k=1)
    print(f"Track B Mem0g deletion+VERIFY: {len(ids)} staged targets", flush=True)

    adapter = Mem0gAdapter(arm="graph", collection="mem0g_p9stage", suffix="_p9stage")
    nm = json.loads((V2 / "near_miss.json").read_text())["facts"]
    facts_list = list(facts.values())
    rows = []
    nchecks = []
    t_start = time.time()
    jsonl = OUT / "mem0g_delete.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    try:
        print("Nesting-equivalence check (3 targets, fresh control stores)...", flush=True)
        nchecks = nesting_check(adapter, facts, facts_list, nm, vec, ids)
        for i in ids:
            per_arm = run_target(adapter, facts[i], staged[i], vec[i])
            row = {"id": i, "k_star": facts[i]["k_star"], "domain": facts[i]["domain"],
                   "clinical": facts[i]["domain"] == "clinical", "per_arm": per_arm}
            rows.append(row)
            with open(jsonl, "a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            a0 = per_arm["A0"]; ou = per_arm["OURS"]
            print(f"  {i} k*={row['k_star']} | A0 residue={a0['graph_residue']} qleak={a0['query_leak']} | "
                  f"OURS residue={ou['graph_residue']} qleak={ou['query_leak']} purged={ou['nodes_removed_by_purge']}",
                  flush=True)
    finally:
        adapter.close()

    # ---- aggregate: residue/purge per-target+pooled; query-leak pooled + Wilson CI ----
    n = len(rows)
    agg = {}
    for m in ARMS:
        ms = [r["per_arm"][m] for r in rows]
        ql = sum(x["query_leak"] for x in ms)
        gr = sum(x["graph_residue"] for x in ms)
        agg[m] = {
            "query_leak_pooled": round(ql / n, 3), "query_leak_CI": wilson(ql, n),
            "graph_residue_pooled": round(gr / n, 3), "graph_residue_CI": wilson(gr, n),
            "purge_nodes_removed_gt0": sum((x.get("nodes_removed_by_purge") or 0) > 0 for x in ms) if m in PURGE_ARMS else None,
            "mean_llm_calls_planning": round(sum(x["llm_calls_planning"] for x in ms) / n, 1),
            "mean_llm_calls_verification": round(sum(x["llm_calls_verification"] for x in ms) / n, 1),
            "mean_ms_deletion": round(sum(x["ms_deletion"] for x in ms) / n, 1),
            "mean_ms_verification": round(sum(x["ms_verification"] for x in ms) / n, 1),
        }
    out = {"experiment": "phase9b_mem0g_delete", "system": "mem0g", "n_targets": n,
           "claim": ("Deletion sets were computed on Mem0-vector and applied to Mem0g. This arm evaluates "
                     "deletion and purge mechanics on a graph backend, not discovery transfer."),
           "stage_map": {"injection": "REAL Mem0g", "NARROW": "text-list (reused)", "ORACLE": "text-list (reused)",
                         "deletion": "REAL Mem0g (delete_memory + purge_graph_value)",
                         "VERIFY": "REAL Mem0g (query API post-deletion) + direct list_graph residue"},
           "reporting_note": ("query-leak is POOLED only (n=35 too small to stratify by k*); graph_residue and "
                              "purge success are the strong per-target+pooled result. RQ1: planning (llm_calls_planning, "
                              "ms_planning/ms_narrow) was performed on Mem0-vector and reused; ms_total_deletion_op here "
                              "is the graph delete+purge cost. A0/CEILING planning LLM calls are 0."),
           "nesting_equivalence_check": nchecks, "per_arm": agg, "rows": rows,
           "wall_s": round(time.time() - t_start, 1)}
    (OUT / "mem0g_results.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n== Track B done: {n} targets, wall {out['wall_s']}s ==")
    for m in ARMS:
        a = agg[m]
        print(f"  {m:>13}: graph_residue {a['graph_residue_pooled']} {a['graph_residue_CI']} | "
              f"query_leak {a['query_leak_pooled']} {a['query_leak_CI']} | purge_nodes>0 {a['purge_nodes_removed_gt0']}")
    print(f"-> wrote {OUT/'mem0g_results.json'}")


if __name__ == "__main__":
    main()
