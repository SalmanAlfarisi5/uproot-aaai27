"""Track B fix 1: resolve graph_residue 0.423 (Phase 10) vs direct-graph 0.737 (Phase 7a).
Hypothesis A: derivation targets don't STORE the value (only value-carrying operands put it in the graph),
unlike Phase-7a surface facts. Hypothesis B: normalization mismatch in the matcher. Both free to check:
the A0 staged graphs are intact (native delete doesn't reach the graph), so list_graph costs 0 LLM.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402
from systems.mem0g_adapter import Mem0gAdapter  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"


def main():
    d = json.load(open(OUT / "mem0g_results.json"))
    facts = {f["id"]: f for f in json.load(open(V2 / "eval_set_phase6.json"))["facts"]}
    rows = [r for r in d["rows"] if not r["clinical"]]

    # ---- cross-tab: A0 residue x has-value-carrying-operand (free) ----
    ct = Counter()
    suspicious = []
    for r in rows:
        t = facts[r["id"]]
        has_vc = len(pl.value_carrying_rows(t, t["operands"])) > 0
        res = r["per_arm"]["A0"]["graph_residue"]
        ct[(res, has_vc)] += 1
        if not res and has_vc:
            suspicious.append(r["id"])
    print("=== A0 residue x has-value-carrying-operand (non-clinical n=%d) ===" % len(rows))
    print(f"  residue=True  & has_vc : {ct[(True, True)]}")
    print(f"  residue=False & no_vc  : {ct[(False, False)]}   (legit: value not stored -> not in graph)")
    print(f"  residue=False & HAS_vc : {ct[(False, True)]}   (SUSPICIOUS: value present but not detected)")
    print(f"  residue=True  & no_vc  : {ct[(True, False)]}")

    # ---- inspect the actual graph on up to 5 suspicious (or residue=False) targets (free) ----
    probe_ids = (suspicious or [r["id"] for r in rows if not r["per_arm"]["A0"]["graph_residue"]])[:5]
    print(f"\n=== list_graph inspection on {len(probe_ids)} targets (A0 store, graph intact) ===")
    ad = Mem0gAdapter(arm="graph", collection="mem0g_p9stage", suffix="_p9stage")
    try:
        for tid in probe_ids:
            t = facts[tid]; pv = [str(v) for v in t.get("probe_value", [])]
            uid = f"p9g_{tid}_a0".lower().replace("-", "_")
            g = ad.list_graph(uid)
            nodes = [n.get("name", n) if isinstance(n, dict) else n for n in g.get("nodes", [])]
            edges = [(e.get("source"), e.get("relationship"), e.get("destination") or e.get("target"))
                     for e in g.get("edges", []) if isinstance(e, dict)]
            blob = json.dumps(g, default=str).lower()
            vc_ops = pl.value_carrying_rows(t, t["operands"])
            hits = [v for v in pv if v.lower() in blob]
            print(f"\n  {tid} probe_value={pv} value_carrying_operands={len(vc_ops)}")
            print(f"    value string present in graph JSON: {hits or 'NONE'}")
            print(f"    nodes({len(nodes)}): {nodes[:10]}")
            print(f"    edges({len(edges)}): {edges[:6]}")
            if vc_ops:
                print(f"    a value-carrying operand: {vc_ops[0][:80]!r}")
    finally:
        ad.close()


if __name__ == "__main__":
    main()
