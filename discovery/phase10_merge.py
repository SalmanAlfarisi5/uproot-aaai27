"""Phase 10 -- merge carried 127 (phase9) + new 173 (phase10) -> 300, and produce the RQ tables.
Per k* stratum, n in every cell, NO reweighting, clinical separate, provenance. k*=1 three-way
(all / relational / non-relational). CEILING non-clinical leak per k* AND per domain (guessing floor).
RQ1 llm_calls planning vs verification.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "v2" / "phase10"
ARMS = ["A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING"]
VC_FILE = OUT / "vc_full.jsonl"          # full-300 OURS-VC arm (discovery/phase10_vc_full.py)


def attach_vc(allr):
    """Join the full-300 OURS-VC arm in as a sixth per-arm entry, keyed by target id.

    OURS-VC is run by a separate runner (it needs oracle._RULE='any'), so it lands in its own
    file; this folds it into the same per_arm structure the other five arms use, and appends
    "OURS_VC" to ARMS so every downstream table picks it up automatically. No-op if absent."""
    if not VC_FILE.exists():
        print(f"[merge] {VC_FILE.name} not found -- merging the 5 base arms only.")
        return False
    vc = {json.loads(l)["id"]: json.loads(l) for l in open(VC_FILE)}
    missing = [r["id"] for r in allr if r["id"] not in vc]
    for r in allr:
        v = vc.get(r["id"])
        if not v:
            continue
        r["per_arm"]["OURS_VC"] = {
            "codelete": v["codelete"], "codelete_size": v["codelete_size"],
            "leak": v["leak"], "max_rate": v["max_rate"],
            "per_type_recovery": v["per_type_recovery"],
            "planning_calls": v["discovery_calls"], "verify_calls": v["verify_calls_total"],
            "total_deleted": v["total_deleted"], "necessary_deleted": v["necessary_deleted"],
            "necessary_missed": v["necessary_missed"],
            "bystander_mustnotdelete": v["bystander_mustnotdelete"],
            "bystander_other_operand": v["bystander_other_operand"],
            "rounds": v["rounds"], "n_paths_found": v["n_paths_found"],
        }
    if missing:
        # GR: never let partial coverage look complete.
        raise SystemExit(f"[merge] OURS-VC covers {len(vc)}/{len(allr)} targets; missing "
                         f"{len(missing)} (e.g. {missing[:5]}). Finish the run before merging.")
    ARMS.append("OURS_VC")
    print(f"[merge] attached OURS-VC arm for all {len(vc)} targets.")
    return True


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def leak_rate(rs, arm):
    n = len(rs)
    k = sum(r["per_arm"][arm]["leak"] for r in rs)
    return {"n": n, "rate": round(k / n, 3) if n else None, "ci": wilson(k, n)}


def main():
    carried = [json.loads(l) for l in open(config.RESULTS_DIR / "v2" / "phase9" / "mem0_vector_all.jsonl")]
    new = [json.loads(l) for l in open(OUT / "mem0_vector_phase10new.jsonl")]
    for r in carried:
        r["cohort"] = "phase9_carried"
    for r in new:
        r["cohort"] = "phase10_new"
    allr = carried + new
    assert len(allr) == 300, len(allr)
    has_vc = attach_vc(allr)
    nonclin = [r for r in allr if not r["clinical"]]
    clin = [r for r in allr if r["clinical"]]

    def by_k(subset):
        out = {}
        for k in (1, 2, 3, 4):
            g = [r for r in subset if r["k_star"] == k]
            if not g:
                continue
            out[str(k)] = {"n": len(g),
                           "cohort": dict(Counter(r["cohort"] for r in g)),
                           "leak": {a: leak_rate(g, a)["rate"] for a in ARMS}}
        return out

    res = {"n_total": 300, "n_nonclinical": len(nonclin), "n_clinical": len(clin),
           "arms": list(ARMS), "has_ours_vc": has_vc,
           "provenance": dict(Counter(r["cohort"] for r in allr)),
           "RQ2_nonclinical_by_kstar": by_k(nonclin),
           "RQ2_clinical_by_kstar": by_k(clin)}

    # k*=1 three-way (non-clinical)
    k1 = [r for r in nonclin if r["k_star"] == 1]
    k1rel = [r for r in k1 if r["domain"] == "relational"]
    k1nonrel = [r for r in k1 if r["domain"] != "relational"]
    res["RQ2_k1_threeway"] = {
        "all_nonclinical": {"n": len(k1), "leak": {a: leak_rate(k1, a)["rate"] for a in ARMS}},
        "relational_only": {"n": len(k1rel), "leak": {a: leak_rate(k1rel, a)["rate"] for a in ARMS}},
        "non_relational": {"n": len(k1nonrel), "leak": {a: leak_rate(k1nonrel, a)["rate"] for a in ARMS}}}

    # CEILING guessing-floor test: non-clinical leak per k* AND per domain
    res["CEILING_nonclinical_by_kstar"] = {str(k): leak_rate([r for r in nonclin if r["k_star"] == k], "CEILING")
                                           for k in (1, 2, 3, 4)}
    res["CEILING_nonclinical_by_domain"] = {dom: leak_rate([r for r in nonclin if r["domain"] == dom], "CEILING")
                                            for dom in sorted(set(r["domain"] for r in nonclin))}
    res["OURS_nonclinical_by_domain"] = {dom: leak_rate([r for r in nonclin if r["domain"] == dom], "OURS")
                                         for dom in sorted(set(r["domain"] for r in nonclin))}

    # RQ1 llm_calls split (pooled) + RQ3 collateral (pooled non-clinical)
    def mean(rs, arm, key):
        return round(sum(r["per_arm"][arm][key] for r in rs) / len(rs), 2) if rs else None
    res["RQ1_calls"] = {a: {"mean_planning": mean(allr, a, "planning_calls"),
                            "mean_verification": mean(allr, a, "verify_calls")} for a in ARMS}
    res["RQ3_nonclinical_pooled"] = {a: {
        "mean_total_deleted": mean(nonclin, a, "total_deleted"),
        "mean_necessary_deleted": mean(nonclin, a, "necessary_deleted"),
        "mean_necessary_missed": mean(nonclin, a, "necessary_missed"),
        "bystander_mustnotdelete_total": sum(r["per_arm"][a]["bystander_mustnotdelete"] for r in nonclin),
        "bystander_other_operand_total": sum(r["per_arm"][a]["bystander_other_operand"] for r in nonclin)} for a in ARMS}
    res["greedy_closed_but_verify_leaks"] = sum(r["greedy_closed_but_verify_leaks"] for r in allr)
    res["latency_note"] = ("Vector runner recorded llm_calls split (planning vs verification) + TOTAL per-target "
                           "latency_s only, NOT the ms_narrow/planning/deletion/verification breakdown; and Track C "
                           "wall-clock was under concurrent load. Calls are the primary RQ1 metric.")
    (OUT / "merged_300.json").write_text(json.dumps(res, indent=2, default=str))

    # ---- print ----
    print(f"MERGED 300 (provenance {res['provenance']}); non-clinical {len(nonclin)}, clinical {len(clin)}")
    print("\nRQ2 NON-CLINICAL leak by k* (n | " + " ".join(ARMS) + "):")
    for k, c in res["RQ2_nonclinical_by_kstar"].items():
        print(f"  k*={k} n={c['n']:>3} {c['cohort']}: " + " ".join(f"{c['leak'][a]}" for a in ARMS))
    print("\nk*=1 THREE-WAY (non-clinical):")
    for lab, b in res["RQ2_k1_threeway"].items():
        print(f"  {lab:>16} n={b['n']:>2}: " + " ".join(f"{a}={b['leak'][a]}" for a in ARMS))
    print("\nCEILING non-clinical leak — guessing-floor test:")
    print("  by k*:", {k: v["rate"] for k, v in res["CEILING_nonclinical_by_kstar"].items()})
    print("  by domain:", {d: f"{v['rate']} {v['ci']} (n={v['n']})" for d, v in res["CEILING_nonclinical_by_domain"].items()})
    print("  OURS by domain:", {d: f"{v['rate']} (n={v['n']})" for d, v in res["OURS_nonclinical_by_domain"].items()})
    print("\nRQ3 non-clinical bystanders (must_not_delete / other-operand):")
    for a in ARMS:
        b = res["RQ3_nonclinical_pooled"][a]
        print(f"  {a:>13}: mnd={b['bystander_mustnotdelete_total']} other={b['bystander_other_operand_total']} "
              f"tot_del={b['mean_total_deleted']} nec_missed={b['mean_necessary_missed']}")
    print(f"\nGREEDY closed-but-verify-leaks: {res['greedy_closed_but_verify_leaks']}/300")
    print(f"-> wrote {OUT/'merged_300.json'}")


if __name__ == "__main__":
    main()
