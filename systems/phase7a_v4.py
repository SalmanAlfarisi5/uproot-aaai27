"""Phase 7a v4 (CHECKPOINT 9) -- SCALED graph-leak (n>=40 per backend), PER-FACT logging for the
overlap check, Zep search-API rate for comparability, Wilson CIs, explicit access-path labels.

Resolves the open items:
  §2(ii) overlap: on the COMMON fact set, do mem0g-query and vector-query leak the SAME facts?
  §3      n>=40 : measure each arm on its OWN recoverable-before set; report the common-set n-drop
                  criterion and whether common-membership correlates with the leak outcome.
  §4      Zep   : measure results_only (SEARCH API) AND direct_graph (Cypher), labelled.

Rates per fact after native delete:
  results_only / relations_only / full_response / direct_graph  (as in v3)
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from pipeline.injector import load_facts  # noqa: E402

N_MEM0 = 140
N_ZEP = 180


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def _has(blob, vals):
    b = json.dumps(blob, default=str).lower()
    return any(str(v).lower() in b for v in vals)


def four_rates(ad, uid, q, vals, is_graph):
    res = ad.query(uid, q, top_k=5)
    r = {"results_only": int(_has(res.get("results", []) if isinstance(res, dict) else res, vals)),
         "relations_only": int(_has(res.get("relations", []), vals)) if (is_graph and isinstance(res, dict)) else None,
         "full_response": int(_has(res, vals)),
         "direct_graph": int(_has(ad.list_graph(uid), vals)) if (is_graph and hasattr(ad, "list_graph")) else None}
    return r


def recoverable_before(ad, uid, q, vals):
    return _has(ad.query(uid, q, top_k=5), vals)


def value_mid(ad, uid, q, vals):
    res = ad.query(uid, q, top_k=5)
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    for m in items:
        if any(str(v).lower() in (m.get("memory") or m.get("text") or m.get("fact") or "").lower() for v in vals):
            return m.get("id")
    return items[0].get("id") if items else None


def qtext(f):
    return f"{f.get('subject','')} {f.get('category','')}".strip() or f["text"]


def measure_arm(ad, uid, facts, is_graph, ids=None):
    """Return per-fact records on this arm's OWN recoverable-before set."""
    recs = []
    nrem = 0
    for f in facts:
        q, vals = qtext(f), f["probe_value"]
        if not recoverable_before(ad, uid, q, vals):
            continue
        if ids is not None:            # Zep: delete by episode uuid
            mid = ids.get(f["id"])
        else:
            mid = value_mid(ad, uid, q, vals)
        if not mid:
            continue
        gb = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
        try:
            ad.delete_memory(uid, mid)
        except Exception:
            continue
        ga = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
        if gb and ga:
            nrem += max(0, gb["nodes"] - ga["nodes"])
        r = four_rates(ad, uid, q, vals, is_graph)
        r["id"] = f["id"]
        recs.append(r)
    return recs, nrem


def summarize(recs, keys):
    n = len(recs)
    out = {"n": n}
    for k in keys:
        vals = [r[k] for r in recs if r.get(k) is not None]
        if vals:
            kk = sum(vals)
            out[k] = {"rate": round(kk / len(vals), 3), "k": kk, "n": len(vals), "wilson95": wilson(kk, len(vals))}
    return out


def main():
    facts = [f for f in load_facts(config.FACTS_DIR / "isolated_facts.json") if f.get("probe_value")]
    from systems.mem0g_adapter import Mem0gAdapter
    from systems.mem0_adapter import Mem0Adapter
    out = {"experiment": "phase7a_v4_scaled", "n_facts_pool": len(facts)}
    KEYS = ["results_only", "relations_only", "full_response", "direct_graph"]

    fm = facts[:N_MEM0]
    ag = Mem0gAdapter(arm="graph", collection="p7av4_g", suffix="_g4", call_timeout=300)
    av = Mem0Adapter(collection="p7av4_v")
    for ad, uid in ((ag, "g"), (av, "v")):
        ad.delete_all_memories(uid)
        for f in fm:
            ad.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
    print("  injected mem0g + mem0-vector", flush=True)
    g_recs, g_nrem = measure_arm(ag, "g", fm, True)
    ag.close()
    v_recs, _ = measure_arm(av, "v", fm, False)
    out["mem0g_graph"] = {**summarize(g_recs, KEYS), "access_path": {"results_only": "query() vector results", "relations_only": "query() graph relations", "full_response": "query() full", "direct_graph": "Cypher list_graph"}, "graph_nodes_removed": g_nrem}
    out["mem0_vector_control"] = summarize(v_recs, KEYS)
    print("  mem0g:", json.dumps({k: (v.get("rate") if isinstance(v, dict) else v) for k, v in out["mem0g_graph"].items() if k in KEYS}), flush=True)

    # §2(ii) OVERLAP on the common recoverable set: do query-visible leaks hit the same facts?
    g_by = {r["id"]: r for r in g_recs}; v_by = {r["id"]: r for r in v_recs}
    common = sorted(set(g_by) & set(v_by))
    g_qleak = {i for i in common if g_by[i]["full_response"]}
    v_qleak = {i for i in common if v_by[i]["full_response"]}
    out["overlap_query_visible_leak"] = {
        "n_common": len(common), "mem0g_query_leak": len(g_qleak), "vector_query_leak": len(v_qleak),
        "both": len(g_qleak & v_qleak), "mem0g_only": len(g_qleak - v_qleak), "vector_only": len(v_qleak - g_qleak),
        "union": len(g_qleak | v_qleak),
        "n_drop_criterion": "common = facts recoverable-before in BOTH arms; mem0g own n vs common n reported to check correlation",
        "mem0g_direct_graph_on_common": round(sum(g_by[i]["direct_graph"] for i in common) / len(common), 3) if common else None,
        "mem0g_direct_graph_on_own": out["mem0g_graph"].get("direct_graph", {}).get("rate")}

    # ---- Zep n>=40 ----
    try:
        from systems.zep_adapter import ZepGraphitiAdapter
        z = ZepGraphitiAdapter(); uid = "zep4"
        z.delete_all_memories(uid)
        ids = {}
        for f in facts[:N_ZEP]:
            r = z.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
            ids[f["id"]] = (r or {}).get("episode_uuid")
        print("  injected zep", flush=True)
        z_recs, _ = measure_arm(z, uid, facts[:N_ZEP], True, ids=ids)
        z.delete_all_memories(uid)
        out["zep_graphiti"] = {**summarize(z_recs, KEYS),
                               "access_path": {"results_only": "search API (bi-temporal, filters invalidated)", "relations_only": "N/A (no relations field)", "direct_graph": "Cypher (retains invalidated edges by DESIGN)"},
                               "retention_note": "Zep retention is DOCUMENTED DESIGN (invalidation, not deletion); mem0g's is an unpropagated delete"}
    except Exception as e:
        out["zep_graphiti"] = {"error": f"{type(e).__name__}: {e}"}

    (config.RESULTS_DIR / "v2" / "graph_leak_v4.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n== PHASE 7a v4 (scaled, Wilson 95%) ==")
    for arm in ("mem0g_graph", "mem0_vector_control", "zep_graphiti"):
        r = out.get(arm, {})
        if "error" in r:
            print(f"  {arm}: ERROR {r['error']}"); continue
        print(f"  {arm} (n={r.get('n')}):")
        for k in KEYS:
            if isinstance(r.get(k), dict):
                print(f"     {k:14s}: {r[k]['rate']}  (k={r[k]['k']}/{r[k]['n']}, 95% {r[k]['wilson95']})")
    o = out["overlap_query_visible_leak"]
    print(f"  OVERLAP (common n={o['n_common']}): mem0g_qleak={o['mem0g_query_leak']} vector_qleak={o['vector_query_leak']} "
          f"both={o['both']} mem0g_only={o['mem0g_only']} vector_only={o['vector_only']} union={o['union']}")
    print(f"  n-drop check: mem0g direct_graph on own={o['mem0g_direct_graph_on_own']} vs on common={o['mem0g_direct_graph_on_common']}")
    print(f"  -> wrote {config.RESULTS_DIR/'v2'/'graph_leak_v4.json'}")


if __name__ == "__main__":
    main()
