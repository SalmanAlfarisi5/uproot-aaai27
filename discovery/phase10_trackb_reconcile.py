"""Track B follow-ups 1-3 (free, list_graph): conditional graph-channel rate; reconcile the purge
arithmetic against the observed survivors (node-name purge + DETACH DELETE vs relationship-type values);
value-location split by clinical/non-clinical. Patches mem0g_results.json.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from systems.mem0g_adapter import Mem0gAdapter  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
ARMS = ["A0", "OURS_no_purge", "OURS", "GREEDY", "CEILING"]


def norm(s):
    return str(s).lower().replace("_", " ")


def hit(text, vals):
    t = norm(text)
    return any(v in t for v in vals)


def main():
    d = json.load(open(OUT / "mem0g_results.json"))
    facts = {f["id"]: f for f in json.load(open(V2 / "eval_set_phase6.json"))["facts"]}
    rows = d["rows"]
    ad = Mem0gAdapter(arm="graph", collection="mem0g_p9stage", suffix="_p9stage")
    info = {}
    try:
        for r in rows:
            t = facts[r["id"]]; vals = [str(v).lower() for v in t.get("probe_value", []) if str(v).strip()]
            a0g = ad.list_graph(f"p9g_{r['id']}_a0".lower().replace("-", "_"))         # intact
            node_names = [n.get("name", "") for n in a0g.get("nodes", [])]
            rel_types = [e.get("relationship", "") for e in a0g.get("edges", [])]
            in_node = any(hit(nm, vals) for nm in node_names)
            in_rel = any(hit(rt, vals) for rt in rel_types)
            present = json.dumps(a0g, default=str).lower()
            present_json = any(v in present for v in vals)
            loc = ("both" if in_node and in_rel else "node" if in_node else "rel_type" if in_rel
                   else "other_json" if present_json else "absent")
            # OURS post-purge: what survives?
            surv = None
            if r["per_arm"]["OURS"]["graph_residue"]:
                cg = ad.list_graph(f"p9g_{r['id']}_chain".lower().replace("-", "_"))
                sn = [nm for nm in (e.get("name", "") for e in cg.get("nodes", [])) if hit(nm, vals)]
                sr = [rt for rt in (e.get("relationship", "") for e in cg.get("edges", [])) if hit(rt, vals)]
                surv = {"in_node_names": sn[:3], "in_rel_types": sr[:3]}
            info[r["id"]] = {"clinical": r["clinical"], "present": present_json, "location": loc, "survivor": surv}
    finally:
        ad.close()

    # ---- follow-up 3: reconcile present count vs run A0 residue; split by cohort ----
    run_a0 = {r["id"]: r["per_arm"]["A0"]["graph_residue"] for r in rows}
    disc = [i for i in info if info[i]["present"] != run_a0[i]]
    print("=== follow-up 3: value-location by cohort ===")
    for coh in (False, True):
        sub = {i: v for i, v in info.items() if v["clinical"] == coh}
        loc = Counter(v["location"] for v in sub.values())
        pres = sum(v["present"] for v in sub.values())
        print(f"  {'CLINICAL' if coh else 'NON-CLINICAL'} (n={len(sub)}): present={pres}  loc={dict(loc)}")
    print(f"  present-count vs run A0-residue mismatches: {disc} "
          f"(whole-JSON vs node/rel structured check)")

    # ---- follow-up 1: conditional (given value in graph) per arm ----
    present_ids = [i for i in info if info[i]["present"]]
    nc_present = [i for i in present_ids if not info[i]["clinical"]]
    print(f"\n=== follow-up 1: conditional residue (value IS in graph) ===")
    print(f"  value-present targets: {len(present_ids)} total, {len(nc_present)} non-clinical")
    resid = {r["id"]: r["per_arm"] for r in rows}
    for a in ARMS:
        cond = sum(resid[i][a]["graph_residue"] for i in present_ids) / max(1, len(present_ids))
        cond_nc = sum(resid[i][a]["graph_residue"] for i in nc_present) / max(1, len(nc_present))
        marg = sum(r["per_arm"][a]["graph_residue"] for r in rows) / len(rows)
        print(f"  {a:>13}: conditional {cond:.3f} ({sum(resid[i][a]['graph_residue'] for i in present_ids)}/{len(present_ids)}) "
              f"| cond non-clin {cond_nc:.3f} | marginal {marg:.3f}")

    # ---- follow-up 2: OURS survivors detail ----
    survs = {i: v["survivor"] for i, v in info.items() if v["survivor"]}
    print(f"\n=== follow-up 2: OURS residue survivors ({len(survs)}) ===")
    for i, s in survs.items():
        print(f"  {i} loc={info[i]['location']} clin={info[i]['clinical']}: "
              f"survives in rel_types={s['in_rel_types']} node_names={s['in_node_names']}")

    d["followup1_conditional_graph_channel"] = {
        "value_present_total": len(present_ids), "value_present_nonclinical": len(nc_present),
        "A0_conditional_residue": round(sum(resid[i]["A0"]["graph_residue"] for i in present_ids) / max(1, len(present_ids)), 3),
        "OURS_conditional_residue": round(sum(resid[i]["OURS"]["graph_residue"] for i in present_ids) / max(1, len(present_ids)), 3),
        "note": "conditional = residue GIVEN the value is in the graph (deletion mechanism); marginal reflects dataset composition"}
    d["followup2_survivors"] = {i: {"location": info[i]["location"], **s} for i, s in survs.items()}
    d["followup3_location_by_cohort"] = {
        ("clinical" if c else "nonclinical"): dict(Counter(v["location"] for v in info.values() if v["clinical"] == c))
        for c in (False, True)}
    (OUT / "mem0g_results.json").write_text(json.dumps(d, indent=2, default=str))
    print(f"\n-> patched {OUT/'mem0g_results.json'}")


if __name__ == "__main__":
    main()
