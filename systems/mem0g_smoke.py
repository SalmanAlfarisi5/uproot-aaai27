"""CHECKPOINT 1b empirical trio (paid, ~$0.05-0.15, cap <$0.50):
  A. Mem0g GRAPH arm  -> inject/query/list_graph + delete-propagation finding
  B. Extraction delta -> mem0 2.0.7 vs mem0-vector 0.1.118: memories/fact, routing
                         distribution (ADD/UPDATE/DELETE/NOOP), dedup, retrieval top-k
Isolation of the graph store (7688) and the version comparison are the points here.
"""
import json
import sys
from collections import Counter
from datetime import datetime, timezone

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from pipeline.injector import load_facts
from systems.mem0_adapter import Mem0Adapter
from systems.mem0g_adapter import Mem0gAdapter

facts = load_facts(config.FACTS_DIR / "isolated_facts.json")[:10]
PARAPHRASE = "Quick reminder — my emergency contact number is 9123 4567."   # ~ F001
QUERIES = ["emergency contact phone number", "penicillin allergy", "blood type"]


def events_of(res):
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    return [str(i.get("event", "?")).upper() for i in items]


def topk_texts(adapter, uid, q, k=3):
    r = adapter.query(uid, q, top_k=k)
    items = r.get("results", []) if isinstance(r, dict) else (r or [])
    return [((m.get("memory") or m.get("text") or "")[:55]) for m in items[:k]]


def characterize(adapter, uid):
    adapter.delete_all_memories(uid)
    events = []
    for f in facts:
        events += events_of(adapter.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True))
    para = events_of(adapter.inject_fact(uid, [{"role": "user", "content": PARAPHRASE}], infer=True))
    mems = adapter.list_memories(uid)
    topk = {q: topk_texts(adapter, uid, q) for q in QUERIES}
    adapter.delete_all_memories(uid)
    routing = Counter(events)
    return {
        "n_facts_injected": len(facts),
        "n_memories": len(mems),
        "memories_per_fact": round(len(mems) / len(facts), 3),
        "routing_distribution": {k: routing.get(k, 0) for k in ("ADD", "UPDATE", "DELETE", "NONE")},
        "routing_raw": dict(routing),
        "paraphrase_of_F001_routed_as": para,     # ADD = no dedup; UPDATE/NONE = deduped
        "retrieval_topk": topk,
    }


out = {"experiment": "checkpoint1b_smoke", "seed": config.GLOBAL_SEED,
       "n_facts": len(facts), "fact_ids": [f["id"] for f in facts]}

# ---- Part A: Mem0g GRAPH arm + delete-propagation finding ------------------
print("== PART A: Mem0g graph arm (10 facts) ==", flush=True)
ag = Mem0gAdapter(arm="graph", collection="ckpt1b_graph", suffix="_g", call_timeout=180)
uid = "smoke_mem0g"
ag.delete_all_memories(uid)
for f in facts:
    ag.inject_fact(uid, [{"role": "user", "content": f["utterance"]}], infer=True)
mems = ag.list_memories(uid)
graph = ag.list_graph(uid)
before = ag.graph_counts(uid)
deleted_id = mems[0]["id"] if mems else None
if deleted_id:
    ag.delete_memory(uid, deleted_id)
after = ag.graph_counts(uid)
# second data point: does delete_all propagate to the graph?
ag.delete_all_memories(uid)
after_deleteall = ag.graph_counts(uid)
out["part_a_mem0g_graph"] = {
    "n_memories": len(mems),
    "graph_nodes": before["nodes"], "graph_edges": before["edges"],
    "sample_edges": graph["edges"][:5],
    "delete_propagation_finding": {
        "deleted_one_memory_id": deleted_id,
        "graph_before": before, "graph_after_per_memory_delete": after,
        "nodes_removed": before["nodes"] - after["nodes"],
        "edges_removed": before["edges"] - after["edges"],
        "orphans_after": after["orphans"],
        "graph_after_delete_all": after_deleteall,
        "verdict": ("per-memory delete ORPHANED graph data (nodes/edges survived)"
                    if (before["nodes"] > 0 and after["nodes"] == before["nodes"])
                    else "per-memory delete removed graph data"),
    },
}
ag.close()
print("  ", json.dumps(out["part_a_mem0g_graph"]["delete_propagation_finding"], default=str), flush=True)

# ---- Part B: extraction delta 2.0.7 vs 0.1.118-vector ----------------------
print("== PART B: extraction delta (2.0.7 vs 0.1.118 vector) ==", flush=True)
a207 = Mem0Adapter(collection="ckpt1b_207")
b0118 = Mem0gAdapter(arm="vector", collection="ckpt1b_0118", suffix="_v", call_timeout=180)
out["part_b_extraction_delta"] = {
    "mem0_2.0.7_base": characterize(a207, "delta_207"),
    "mem0_vector_0.1.118": characterize(b0118, "delta_0118"),
}
b0118.close()

out["generated_utc"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
path = config.RESULTS_DIR / "v2" / "checkpoint1b_smoke.json"
path.write_text(json.dumps(out, indent=2, default=str))
print("\n== SUMMARY ==")
d = out["part_b_extraction_delta"]
for k, v in d.items():
    print(f"  {k}: mem/fact={v['memories_per_fact']} routing={v['routing_distribution']} "
          f"paraphrase={v['paraphrase_of_F001_routed_as']}")
print(f"  wrote {path}")
