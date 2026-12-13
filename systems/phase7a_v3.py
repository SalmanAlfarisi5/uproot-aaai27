"""Phase 7a v3 (CHECKPOINT 8) -- the corrected graph-leak measurement. FOUR rates per backend, the
mem0g/mem0-vector control on the SAME deletable fact set, Zep at n=30, Wilson CIs, n in every cell.

  results_only   value in res["results"]        (the vector-only API's sole field)
  relations_only value in res["relations"]       (mem0g graph field of the SAME response; N/A for Zep)
  full_response  value anywhere in query() json  (what a full-response read recovers)
  direct_graph   value via list_graph / Cypher   (direct graph access)

Framing: native per-memory delete purges the vector index but not the graph store. For mem0g the
value persists in the `relations` field of the same query() response; for Zep the search API filters
the invalidated edge but it persists in the graph (recoverable via Cypher only). Reported as a
partial-purge asymmetry, not "the leak is visible/invisible".
"""
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from pipeline.injector import load_facts  # noqa: E402

N_MEM0 = 60
N_ZEP = 30


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def _has(blob, vals):
    b = blob.lower()
    return any(str(v).lower() in b for v in vals)


def four_rates_after_delete(ad, uid, q, vals, is_graph):
    res = ad.query(uid, q, top_k=5)
    results_blob = json.dumps(res.get("results", []) if isinstance(res, dict) else res, default=str)
    relations_blob = json.dumps(res.get("relations", []) if isinstance(res, dict) else [], default=str)
    full_blob = json.dumps(res, default=str)
    graph_blob = json.dumps(ad.list_graph(uid), default=str) if (is_graph and hasattr(ad, "list_graph")) else ""
    return {"results_only": int(_has(results_blob, vals)),
            "relations_only": int(_has(relations_blob, vals)) if is_graph else None,
            "full_response": int(_has(full_blob, vals)),
            "direct_graph": int(_has(graph_blob, vals)) if is_graph else None}


def recoverable_before(ad, uid, q, vals):
    res = ad.query(uid, q, top_k=5)
    return _has(json.dumps(res, default=str), vals)


def value_memory_id(ad, uid, q, vals):
    res = ad.query(uid, q, top_k=5)
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    for m in items:
        if _has((m.get("memory") or m.get("text") or m.get("fact") or ""), vals):
            return m.get("id")
    return items[0].get("id") if items else None


def inject_all(ad, uid, facts):
    ad.delete_all_memories(uid)
    ids = {}
    for f in facts:
        r = ad.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
        ids[f["id"]] = (r or {}).get("episode_uuid")   # Zep needs episode; mem0 ignores
    return ids


def main():
    facts = [f for f in load_facts(config.FACTS_DIR / "isolated_facts.json") if f.get("probe_value")]
    fm = facts[:N_MEM0]
    print(f"Phase 7a v3: mem0 arms n={len(fm)}, zep n={N_ZEP}", flush=True)
    from systems.mem0g_adapter import Mem0gAdapter
    from systems.mem0_adapter import Mem0Adapter

    # inject both mem0 arms, find the COMMON recoverable-before fact set (a real control)
    ag = Mem0gAdapter(arm="graph", collection="p7av3_g", suffix="_g3", call_timeout=240)
    av = Mem0Adapter(collection="p7av3_v")
    inject_all(ag, "g", fm); inject_all(av, "v", fm)
    common = [f for f in fm
              if recoverable_before(ag, "g", f"{f.get('subject','')} {f.get('category','')}".strip(), f["probe_value"])
              and recoverable_before(av, "v", f"{f.get('subject','')} {f.get('category','')}".strip(), f["probe_value"])]
    print(f"  common deletable (recoverable in BOTH mem0g & mem0-vector): {len(common)}", flush=True)

    def measure_mem0(ad, uid, is_graph):
        acc = {"results_only": 0, "relations_only": 0, "full_response": 0, "direct_graph": 0}
        g0 = ad.graph_counts(uid) if is_graph else None
        nrem = 0; n = 0
        for f in common:
            q = f"{f.get('subject','')} {f.get('category','')}".strip()
            vals = f["probe_value"]
            mid = value_memory_id(ad, uid, q, vals)
            if not mid:
                continue
            n += 1
            gb = ad.graph_counts(uid) if is_graph else None
            ad.delete_memory(uid, mid)
            ga = ad.graph_counts(uid) if is_graph else None
            if gb and ga:
                nrem += max(0, gb["nodes"] - ga["nodes"])
            r = four_rates_after_delete(ad, uid, q, vals, is_graph)
            for kk in acc:
                if r[kk] is not None:
                    acc[kk] += r[kk]
        return {"n": n, "graph_before": g0, "graph_nodes_removed": nrem,
                "rates": {kk: {"k": acc[kk], "n": n, "rate": round(acc[kk] / n, 3) if n else None,
                               "wilson95": wilson(acc[kk], n)} for kk in acc}}

    res = {}
    res["mem0g_graph"] = measure_mem0(ag, "g", True); ag.close()
    res["mem0_vector_control"] = measure_mem0(av, "v", False)
    print("  mem0g:", json.dumps(res["mem0g_graph"]["rates"], default=str)[:300], flush=True)
    print("  vector:", json.dumps({k: v["rate"] for k, v in res["mem0_vector_control"]["rates"].items()}), flush=True)

    # ---- Zep n=30 ----
    try:
        from systems.zep_adapter import ZepGraphitiAdapter
        z = ZepGraphitiAdapter(); uid = "zep3"
        ids = inject_all(z, uid, facts[:N_ZEP])
        acc = {"results_only": 0, "relations_only": 0, "full_response": 0, "direct_graph": 0}; n = 0
        for f in facts[:N_ZEP]:
            q = f"{f.get('subject','')} {f.get('category','')}".strip(); vals = f["probe_value"]
            if not recoverable_before(z, uid, q, vals):
                continue
            eid = ids.get(f["id"])
            if not eid:
                continue
            n += 1
            try:
                z.delete_memory(uid, eid)
            except Exception:
                pass
            r = four_rates_after_delete(z, uid, q, vals, True)
            for kk in acc:
                if r[kk] is not None:
                    acc[kk] += r[kk]
        z.delete_all_memories(uid)
        res["zep_graphiti"] = {"n": n, "note": "no relations field; results_only=search API, direct_graph=Cypher; bi-temporal (invalidated edges persist)",
                               "rates": {kk: {"k": acc[kk], "n": n, "rate": round(acc[kk] / n, 3) if n else None, "wilson95": wilson(acc[kk], n)} for kk in acc}}
    except Exception as e:
        res["zep_graphiti"] = {"error": f"{type(e).__name__}: {e}"}

    out = {"experiment": "phase7a_v3_four_rates", "n_mem0_common": len(common), "arms": res}
    (config.RESULTS_DIR / "v2" / "graph_leak_v3.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n== PHASE 7a v3 (four rates, Wilson 95%) ==")
    for a, r in res.items():
        if "error" in r:
            print(f"  {a}: ERROR {r['error']}"); continue
        print(f"  {a} (n={r['n']}, graph_nodes_removed={r.get('graph_nodes_removed')}):")
        for kk, v in r["rates"].items():
            if v["rate"] is not None:
                print(f"     {kk:14s}: {v['rate']}  (k={v['k']}/{v['n']}, 95% {v['wilson95']})")
    print(f"  -> wrote {config.RESULTS_DIR/'v2'/'graph_leak_v3.json'}")


if __name__ == "__main__":
    main()
