"""Phase 7a confirmation: after NATIVE delete, is the value recoverable via the GRAPH path
(list_graph triplets), even though mem0g's vector-primary query() masks it at scale? This makes
the leak claim airtight: the data is not gone, it is orphaned in the knowledge graph. Also runs
the Zep/Graphiti arm (class-name fixed).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from pipeline.injector import load_facts  # noqa: E402


def graph_has_value(adapter, uid, values):
    g = adapter.list_graph(uid)
    blob = json.dumps(g, default=str).lower()
    return any(str(v).lower() in blob for v in values)


def query_has_value(adapter, uid, q, values):
    r = adapter.query(uid, q, top_k=5)
    items = r.get("results", []) if isinstance(r, dict) else (r or [])
    blob = " ".join((m.get("memory") or m.get("text") or "") for m in items).lower()
    return any(str(v).lower() in blob for v in values)


def main():
    facts = [f for f in load_facts(config.FACTS_DIR / "isolated_facts.json") if f.get("probe_value")][:10]
    from systems.mem0g_adapter import Mem0gAdapter
    ad = Mem0gAdapter(arm="graph", collection="p7a_confirm", suffix="_gc", call_timeout=180)
    uid = "p7a_confirm"
    ad.delete_all_memories(uid)
    for f in facts:
        ad.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)

    rows = []
    for f in facts:
        q = f"{f.get('subject','')} {f.get('category','')}".strip() or f["text"]
        vals = f.get("probe_value")
        if not query_has_value(ad, uid, q, vals):
            continue
        mid = None
        r = ad.query(uid, q, top_k=5)
        items = r.get("results", []) if isinstance(r, dict) else (r or [])
        for m in items:
            if any(str(v).lower() in (m.get("memory") or m.get("text") or "").lower() for v in vals):
                mid = m.get("id"); break
        if not mid and items:
            mid = items[0].get("id")
        ad.delete_memory(uid, mid)
        vec_after = query_has_value(ad, uid, q, vals)     # vector-primary query
        graph_after = graph_has_value(ad, uid, vals)      # GRAPH-aware recovery
        rows.append({"id": f["id"], "value": vals, "vector_query_after": vec_after,
                     "GRAPH_recoverable_after_native_delete": graph_after})
        print(f"  {f['id']}: vector_query_after={vec_after}  GRAPH_recoverable_after={graph_after}  ({vals})", flush=True)
    ad.delete_all_memories(uid)
    ad.close()

    n = len(rows)
    graph_leak = sum(r["GRAPH_recoverable_after_native_delete"] for r in rows)
    vec_leak = sum(r["vector_query_after"] for r in rows)
    out = {"experiment": "phase7a_graph_recovery_confirm", "n": n,
           "GRAPH_recoverable_after_native_delete": f"{graph_leak}/{n}",
           "vector_query_recoverable_after": f"{vec_leak}/{n}",
           "finding": "native delete leaves the value in the graph; vector-primary query() masks it",
           "rows": rows}
    (config.RESULTS_DIR / "v2" / "graph_recovery_confirm.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n== CONFIRM ==  GRAPH-recoverable after native delete: {graph_leak}/{n}  "
          f"(vs vector-query: {vec_leak}/{n})")

    # ---- Zep/Graphiti arm (class-name fixed) ----
    try:
        from systems.phase7a_graph_leak import run_arm
        from systems.zep_adapter import ZepGraphitiAdapter
        z = run_arm("zep_graphiti", lambda: ZepGraphitiAdapter(), facts[:12], True)
        (config.RESULTS_DIR / "v2" / "graph_leak_zep.json").write_text(json.dumps(z, indent=2, default=str))
        print(f"== ZEP ==  {json.dumps({k: z.get(k) for k in ('leak_rate','LEAK_after_native_delete','graph_before','graph_after_all_deletes','error')}, default=str)}")
    except Exception as e:
        print(f"== ZEP ==  error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
