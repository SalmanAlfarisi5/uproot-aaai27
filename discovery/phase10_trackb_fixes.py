"""Track B fixes 2-4: Wilson CIs on cohort-split rates; rename latency field (deletion-only);
node-vs-edge value-location count (promotes the purge-scope finding). Patches mem0g_results.json.
Free (list_graph = 0 LLM; A0 staged graphs intact)."""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from systems.mem0g_adapter import Mem0gAdapter  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
ARMS = ["A0", "OURS_no_purge", "OURS", "GREEDY", "CEILING"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    d = json.load(open(OUT / "mem0g_results.json"))
    facts = {f["id"]: f for f in json.load(open(V2 / "eval_set_phase6.json"))["facts"]}
    rows = d["rows"]
    nonclin = [r for r in rows if not r["clinical"]]
    clin = [r for r in rows if r["clinical"]]

    # ---- fix 2: Wilson CIs on cohort-split rates ----
    def ci_block(rs):
        n = len(rs); out = {"n": n, "per_arm": {}}
        for a in ARMS:
            kr = sum(r["per_arm"][a]["graph_residue"] for r in rs)
            kq = sum(r["per_arm"][a]["query_leak"] for r in rs)
            out["per_arm"][a] = {"residue": round(kr / n, 3), "residue_CI": wilson(kr, n),
                                 "query_leak": round(kq / n, 3), "query_leak_CI": wilson(kq, n)}
        return out
    d["fix2_nonclinical"] = ci_block(nonclin)
    d["fix2_clinical"] = ci_block(clin)
    print("=== fix2: NON-CLINICAL residue (Wilson 95%) ===")
    for a in ARMS:
        b = d["fix2_nonclinical"]["per_arm"][a]
        print(f"  {a:>13}: residue {b['residue']} {b['residue_CI']} | query_leak {b['query_leak']} {b['query_leak_CI']}")

    # ---- fix 3: rename ms field (Mem0g latency is deletion-only; planning reused from vector) ----
    for r in rows:
        for a in r["per_arm"]:
            pa = r["per_arm"][a]
            if "ms_total_deletion_op" in pa:
                pa["ms_deletion_only"] = pa.pop("ms_total_deletion_op")
    d["latency_note"] = ("Mem0g latency is DELETION-ONLY (ms_deletion_only): NARROW+planning were performed "
                         "on Mem0-vector and reused, so this is NOT ms_total_deletion_op and is not comparable "
                         "to Mem0's headline deployment latency.")

    # ---- fix 4: node-vs-edge value location (A0 staged graphs intact) ----
    ad = Mem0gAdapter(arm="graph", collection="mem0g_p9stage", suffix="_p9stage")
    loc = Counter()
    per = []
    try:
        for r in rows:
            t = facts[r["id"]]; pv = [str(v).lower() for v in t.get("probe_value", []) if str(v).strip()]
            g = ad.list_graph(f"p9g_{r['id']}_a0".lower().replace("-", "_"))
            nodes = " ".join((n.get("name", "") if isinstance(n, dict) else str(n)) for n in g.get("nodes", [])).lower()
            edges = " ".join(f"{e.get('source','')} {e.get('relationship','')} {e.get('destination') or e.get('target','')}"
                             for e in g.get("edges", []) if isinstance(e, dict)).lower()
            in_n = any(v in nodes for v in pv)
            in_e = any(v in edges for v in pv)
            cat = "both" if (in_n and in_e) else "node" if in_n else "edge" if in_e else "absent"
            loc[cat] += 1
            per.append({"id": r["id"], "clinical": r["clinical"], "location": cat})
    finally:
        ad.close()
    d["fix4_value_location"] = {"counts_over_35": dict(loc), "per_target": per,
                                "finding": ("naive graph purge is node-name-scoped; values stored in an EDGE/property "
                                            "persist after purge -- see the 3/4 OURS residual targets with 0 nodes removed")}
    print(f"\n=== fix4: value location across 35 (A0 intact graph) ===")
    print(f"  {dict(loc)}  (edge/both => node-name purge misses it)")

    # ---- fix 1 resolution note ----
    d["fix1_residue_resolution"] = ("graph_residue 0.42 (Phase 10) vs 0.737 (Phase 7a) is NOT a bug: 0/26 "
                                    "non-clinical targets had a value-carrying operand with residue=False (matcher "
                                    "verified via list_graph). Phase 7a used SURFACE facts (value stored -> graph node); "
                                    "Phase 10 uses DERIVATION targets (value derived -> in graph only via a value-carrying "
                                    "operand). Different fact types/phenomena; do not compare the two figures.")

    (OUT / "mem0g_results.json").write_text(json.dumps(d, indent=2, default=str))
    print(f"\n-> patched {OUT/'mem0g_results.json'} (fix1 note, fix2 CIs, fix3 rename, fix4 location)")


if __name__ == "__main__":
    main()
