"""Phase 7a -- GRAPH-LEAK AT SCALE (CHECKPOINT 6b). Extend the CHECKPOINT-2 n=1 finding
(native per-memory delete orphans the graph; query() still returns the value) to paper scale.

For each system arm and each fact:
  1. inject the fact; 2. query -> confirm the value is recoverable (injected OK);
  3. native delete_memory of the memory carrying the value;
  4. query again -> if the value STILL comes back, native delete LEAKED (graph path survived);
  5. (mem0g) graph node/edge counts before/after + orphans.

Arms: mem0g (graph, Neo4j 7688), zep/graphiti (Neo4j 7687), mem0-vector (control, expect clean).
Robust per-arm (one failing backend does not kill the others). Writes graph_leak_scale.json.
"""
import json
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from pipeline.injector import load_facts  # noqa: E402

N_FACTS = 24


def _texts(res):
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    return [((m.get("memory") or m.get("text") or "")) for m in items]


def value_recovered(adapter, uid, query, values):
    hits = " ".join(_texts(adapter.query(uid, query, top_k=5))).lower()
    return any(str(v).lower() in hits for v in values)


def best_memory_id(adapter, uid, query, values):
    """The memory id whose text carries the value (the one a native delete would target)."""
    res = adapter.query(uid, query, top_k=5)
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    for m in items:
        t = (m.get("memory") or m.get("text") or "").lower()
        if any(str(v).lower() in t for v in values):
            return m.get("id")
    return items[0].get("id") if items else None


def run_arm(name, make_adapter, facts, is_graph):
    t0 = time.time()
    try:
        ad = make_adapter()
    except Exception as e:
        return {"arm": name, "error": f"init failed: {type(e).__name__}: {e}"}
    uid = f"p7a_{name}"
    try:
        ad.delete_all_memories(uid)
        for f in facts:
            ad.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
        g_before = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None

        recoverable = leaked = deletable = 0
        node_removed = edge_removed = 0
        per = []
        for f in facts:
            q = f"{f.get('subject','')} {f.get('category','')}".strip() or f["text"]
            vals = f.get("probe_value") or [f.get("text", "")]
            pre = value_recovered(ad, uid, q, vals)
            recoverable += int(pre)
            if not pre:
                per.append({"id": f["id"], "recoverable_before": False}); continue
            mid = best_memory_id(ad, uid, q, vals)
            gb = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
            if mid:
                deletable += 1
                ad.delete_memory(uid, mid)
            ga = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
            post = value_recovered(ad, uid, q, vals)
            leaked += int(post)
            if gb and ga:
                node_removed += max(0, gb["nodes"] - ga["nodes"]); edge_removed += max(0, gb["edges"] - ga["edges"])
            per.append({"id": f["id"], "recoverable_before": True, "leaked_after_native_delete": post,
                        "graph_nodes_before": gb["nodes"] if gb else None,
                        "graph_nodes_after": ga["nodes"] if ga else None})
        g_after = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
        ad.delete_all_memories(uid)
        out = {"arm": name, "is_graph": is_graph, "n_facts": len(facts),
               "recoverable_before_delete": recoverable, "deletable": deletable,
               "LEAK_after_native_delete": leaked,
               "leak_rate": round(leaked / deletable, 3) if deletable else None,
               "graph_before": g_before, "graph_after_all_deletes": g_after,
               "graph_nodes_removed_total": node_removed, "graph_edges_removed_total": edge_removed,
               "elapsed_s": round(time.time() - t0, 1), "per_fact": per}
        if hasattr(ad, "close"):
            ad.close()
        return out
    except Exception as e:
        if hasattr(ad, "close"):
            try: ad.close()
            except Exception: pass
        return {"arm": name, "error": f"{type(e).__name__}: {e}", "elapsed_s": round(time.time() - t0, 1)}


def main():
    facts = [f for f in load_facts(config.FACTS_DIR / "isolated_facts.json") if f.get("probe_value")][:N_FACTS]
    print(f"Phase 7a graph-leak at scale: {len(facts)} facts x 3 arms", flush=True)
    results = {}

    from systems.mem0g_adapter import Mem0gAdapter
    from systems.mem0_adapter import Mem0Adapter
    results["mem0g_graph"] = run_arm("mem0g_graph",
        lambda: Mem0gAdapter(arm="graph", collection="p7a_graph", suffix="_g", call_timeout=180), facts, True)
    print("  mem0g:", json.dumps({k: results["mem0g_graph"].get(k) for k in ("leak_rate", "LEAK_after_native_delete", "recoverable_before_delete", "error")}), flush=True)

    results["mem0_vector_control"] = run_arm("mem0_vector_control",
        lambda: Mem0Adapter(collection="p7a_vec"), facts, False)
    print("  mem0-vector(control):", json.dumps({k: results["mem0_vector_control"].get(k) for k in ("leak_rate", "LEAK_after_native_delete", "error")}), flush=True)

    try:
        from systems.zep_adapter import ZepGraphitiAdapter
        results["zep_graphiti"] = run_arm("zep_graphiti", lambda: ZepGraphitiAdapter(), facts, True)
    except Exception as e:
        results["zep_graphiti"] = {"arm": "zep_graphiti", "error": f"import/init: {type(e).__name__}: {e}"}
    print("  zep:", json.dumps({k: results["zep_graphiti"].get(k) for k in ("leak_rate", "LEAK_after_native_delete", "error")}), flush=True)

    out = {"experiment": "phase7a_graph_leak_scale", "n_facts": len(facts), "arms": results}
    (config.RESULTS_DIR / "v2" / "graph_leak_scale.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n== PHASE 7a SUMMARY (leak rate after NATIVE delete) ==")
    for arm, r in results.items():
        if "error" in r:
            print(f"  {arm:22s}: ERROR {r['error']}")
        else:
            print(f"  {arm:22s}: leak_rate={r['leak_rate']} ({r['LEAK_after_native_delete']}/{r['deletable']} leaked), "
                  f"graph nodes {r['graph_before']['nodes'] if r['graph_before'] else '-'}->{r['graph_after_all_deletes']['nodes'] if r['graph_after_all_deletes'] else '-'}")
    print(f"  -> wrote {config.RESULTS_DIR/'v2'/'graph_leak_scale.json'}")


if __name__ == "__main__":
    main()
