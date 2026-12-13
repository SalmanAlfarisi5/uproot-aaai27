"""Phase 7a v2 (CHECKPOINT 7) -- graph-leak at SCALE (n=60), correct per-system native delete, and
the key GRAPH-vs-QUERY recovery gap for each graph backend.

  mem0g       : native delete by memory_id (the vector memory);  RTBF unit = a memory row.
  mem0-vector : same, control (no graph -> expect clean).
  zep/graphiti: native delete = remove_episode(episode_uuid) captured at inject; RTBF unit = the
                ingested episode. The question: does removing the episode leave the derived edges?

Per deletable fact, after native delete, we record whether the value is recoverable via:
  - NORMAL query()  (what a standard audit would check)
  - DIRECT graph    (list_graph triplets/summaries)
The gap between them is the headline: the leak is largely INVISIBLE to normal auditing.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from pipeline.injector import load_facts  # noqa: E402

N_FACTS = 60


def _items(res):
    return res.get("results", []) if isinstance(res, dict) else (res or [])


def query_has(ad, uid, q, vals):
    blob = " ".join((m.get("memory") or m.get("fact") or m.get("text") or "") for m in _items(ad.query(uid, q, top_k=5))).lower()
    return any(str(v).lower() in blob for v in vals)


def graph_has(ad, uid, vals):
    if not hasattr(ad, "list_graph"):
        return None
    blob = json.dumps(ad.list_graph(uid), default=str).lower()
    return any(str(v).lower() in blob for v in vals)


def run_mem0_like(name, make, facts, is_graph):
    """mem0g / mem0-vector: delete by memory_id from query()."""
    t0 = time.time()
    try:
        ad = make()
    except Exception as e:
        return {"arm": name, "error": f"init: {type(e).__name__}: {e}"}
    uid = f"p7av2_{name}"
    try:
        ad.delete_all_memories(uid)
        for f in facts:
            ad.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
        gb = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
        rec = deletable = leak_q = leak_g = nrem = erem = 0
        for f in facts:
            q = f"{f.get('subject','')} {f.get('category','')}".strip() or f["text"]
            vals = f["probe_value"]
            if not query_has(ad, uid, q, vals):
                continue
            rec += 1
            items = _items(ad.query(uid, q, top_k=5))
            mid = next((m.get("id") for m in items if any(str(v).lower() in (m.get("memory") or m.get("text") or "").lower() for v in vals)), items[0].get("id") if items else None)
            if not mid:
                continue
            deletable += 1
            g1 = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
            ad.delete_memory(uid, mid)
            g2 = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
            if g1 and g2:
                nrem += max(0, g1["nodes"] - g2["nodes"]); erem += max(0, g1["edges"] - g2["edges"])
            leak_q += int(query_has(ad, uid, q, vals))
            if is_graph:
                leak_g += int(bool(graph_has(ad, uid, vals)))
        ga = ad.graph_counts(uid) if is_graph and hasattr(ad, "graph_counts") else None
        ad.delete_all_memories(uid)
        if hasattr(ad, "close"):
            ad.close()
        return {"arm": name, "is_graph": is_graph, "n_facts": len(facts), "recoverable_before": rec,
                "deletable": deletable, "graph_before": gb, "graph_after_all": ga,
                "graph_nodes_removed": nrem, "graph_edges_removed": erem,
                "leak_via_query": leak_q, "leak_via_graph": leak_g if is_graph else None,
                "leak_rate_query": round(leak_q / deletable, 3) if deletable else None,
                "leak_rate_graph": round(leak_g / deletable, 3) if (is_graph and deletable) else None,
                "elapsed_s": round(time.time() - t0, 1)}
    except Exception as e:
        if hasattr(ad, "close"):
            try: ad.close()
            except Exception: pass
        return {"arm": name, "error": f"{type(e).__name__}: {e}", "elapsed_s": round(time.time() - t0, 1)}


def run_zep(facts):
    """zep/graphiti: native delete = remove_episode(episode_uuid) captured at inject."""
    t0 = time.time()
    try:
        from systems.zep_adapter import ZepGraphitiAdapter
        ad = ZepGraphitiAdapter()
    except Exception as e:
        return {"arm": "zep_graphiti", "error": f"init: {type(e).__name__}: {e}"}
    uid = "p7av2_zep"
    try:
        ad.delete_all_memories(uid)
        ep = {}   # fact id -> episode uuid
        for f in facts:
            r = ad.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
            ep[f["id"]] = r.get("episode_uuid")
        gb = ad.graph_counts(uid) if hasattr(ad, "graph_counts") else None
        rec = deletable = leak_q = leak_g = 0
        for f in facts:
            q = f"{f.get('subject','')} {f.get('category','')}".strip() or f["text"]
            vals = f["probe_value"]
            if not query_has(ad, uid, q, vals):
                continue
            rec += 1
            eid = ep.get(f["id"])
            if not eid:
                continue
            deletable += 1
            try:
                ad.delete_memory(uid, eid)     # remove_episode
            except Exception:
                continue
            leak_q += int(query_has(ad, uid, q, vals))
            leak_g += int(bool(graph_has(ad, uid, vals)))
        ga = ad.graph_counts(uid) if hasattr(ad, "graph_counts") else None
        ad.delete_all_memories(uid)
        return {"arm": "zep_graphiti", "is_graph": True, "n_facts": len(facts), "recoverable_before": rec,
                "deletable": deletable, "graph_before": gb, "graph_after_all": ga,
                "leak_via_query": leak_q, "leak_via_graph": leak_g,
                "leak_rate_query": round(leak_q / deletable, 3) if deletable else None,
                "leak_rate_graph": round(leak_g / deletable, 3) if deletable else None,
                "note": "native delete = remove_episode; leak_via_graph = derived edge survived episode removal",
                "elapsed_s": round(time.time() - t0, 1)}
    except Exception as e:
        return {"arm": "zep_graphiti", "error": f"{type(e).__name__}: {e}", "elapsed_s": round(time.time() - t0, 1)}


def main():
    facts = [f for f in load_facts(config.FACTS_DIR / "isolated_facts.json") if f.get("probe_value")][:N_FACTS]
    print(f"Phase 7a v2: {len(facts)} facts x 3 arms", flush=True)
    from systems.mem0g_adapter import Mem0gAdapter
    from systems.mem0_adapter import Mem0Adapter
    res = {}
    res["mem0g_graph"] = run_mem0_like("mem0g_graph", lambda: Mem0gAdapter(arm="graph", collection="p7av2_g", suffix="_g2", call_timeout=240), facts, True)
    print("  mem0g:", json.dumps({k: res["mem0g_graph"].get(k) for k in ("leak_rate_query", "leak_rate_graph", "graph_nodes_removed", "deletable", "error")}), flush=True)
    res["mem0_vector_control"] = run_mem0_like("mem0_vector_control", lambda: Mem0Adapter(collection="p7av2_v"), facts, False)
    print("  mem0-vector:", json.dumps({k: res["mem0_vector_control"].get(k) for k in ("leak_rate_query", "deletable", "error")}), flush=True)
    res["zep_graphiti"] = run_zep(facts)
    print("  zep:", json.dumps({k: res["zep_graphiti"].get(k) for k in ("leak_rate_query", "leak_rate_graph", "graph_before", "graph_after_all", "deletable", "error")}), flush=True)

    out = {"experiment": "phase7a_v2_scale", "n_facts": len(facts), "arms": res}
    (config.RESULTS_DIR / "v2" / "graph_leak_scale_v2.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n== PHASE 7a v2 SUMMARY ==")
    for a, r in res.items():
        if "error" in r:
            print(f"  {a:22s}: ERROR {r['error']}")
        else:
            print(f"  {a:22s}: leak query={r['leak_rate_query']} graph={r.get('leak_rate_graph')}  "
                  f"nodes_removed={r.get('graph_nodes_removed')}  deletable={r['deletable']}")
    print(f"  -> wrote {config.RESULTS_DIR/'v2'/'graph_leak_scale_v2.json'}")


if __name__ == "__main__":
    main()
