"""CHECKPOINT 6 analysis: separate the CLINICAL guessing-floor from the clean discovery metric.

Phase 6 found CEILING (the ground-truth ceiling) leaks 42% on CLINICAL and 0% on
arithmetic/temporal/relational. Clinical eligibility is near-binary ('eligible'/'qualifies'/'yes'),
so an adversary guesses it ~half the time regardless of deletion -- an irreducible floor, not a
deletion failure. Per the value-space audit this is the H3 set; we report it SEPARATELY and base
the headline discovery metric on the higher-entropy (non-clinical) domains, where CEILING == 0.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

RES = config.RESULTS_DIR / "v2"
METHODS = ["OURS", "A0", "A2", "CEILING", "B3"]


def leak(m):
    return m["verify"]["max_rate"] > 0


def by_stratum(rows):
    strata = defaultdict(list)
    for r in rows:
        strata[r["k_star"]].append(r)
    out = {}
    for k in sorted(strata):
        rs = strata[k]; n = len(rs)
        o = [r["methods"]["OURS"] for r in rs]; c = [r["methods"]["CEILING"] for r in rs]
        out[str(k)] = {
            "n": n,
            "RQ1_mean_calls": {m: round(sum(r["methods"][m]["total_calls"] for r in rs) / n, 1) for m in METHODS},
            "RQ1_ours_discovery_calls": round(sum(x["discovery_calls"] for x in o) / n, 1),
            "RQ1_narrow_recall": round(sum(x["narrow_recall"] for x in o) / n, 3),
            "RQ1_capped_frac": round(sum(x.get("discovery_capped", False) for x in o) / n, 3),
            "RQ2_leak": {m: round(sum(leak(r["methods"][m]) for r in rs) / n, 3) for m in METHODS},
            "RQ2_discovery_error_OURS_minus_CEILING": round((sum(leak(x) for x in o) - sum(leak(x) for x in c)) / n, 3),
            "RQ3_mean_codelete": {m: round(sum(r["methods"][m]["codelete_size"] for r in rs) / n, 2) for m in METHODS},
            "RQ3_ours_under": round(sum(x["n_under_deletion"] for x in o) / n, 2),
            "RQ3_ours_over": round(sum(x["n_over_deletion"] for x in o) / n, 2),
            "RQ3_ours_bystander_violations": sum(x["n_bystander_deleted"] > 0 for x in o),
            "RQ3_ours_fully_covers": round(sum(bool(x["fully_covers_gt"]) for x in o) / n, 3),
        }
    return out


def main():
    d = json.loads((RES / "phase6_results.json").read_text())
    rows = d["rows"]
    rw = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["manifest"]["reweight_per_target"]
    nonclin = [r for r in rows if r["domain"] != "clinical"]
    clin = [r for r in rows if r["domain"] == "clinical"]

    def wmean(rs, fn):
        num = den = 0.0
        for r in rs:
            w = rw.get(str(r["k_star"]), 1.0); num += w * fn(r); den += w
        return round(num / den, 3) if den else 0.0

    # oracle-noise diagnosis: k*=1 targets where OURS found NO path (deleted nothing) yet verify leaked
    noise = [r["id"] for r in rows if r["k_star"] == 1 and r["methods"]["OURS"]["codelete_size"] == 0
             and leak(r["methods"]["OURS"])]

    out = {
        "experiment": "phase6_analysis_clinical_separated",
        "actual_spend_usd": d["actual_spend_usd"], "n_total": len(rows),
        "clinical_floor": {
            "finding": "CEILING leaks 42% on clinical, 0% on arithmetic/temporal/relational",
            "cause": "clinical eligibility is near-binary (eligible/qualifies/yes) -> ~50% guess floor, not a deletion failure",
            "n_clinical": len(clin),
            "ceiling_leak_clinical": wmean(clin, lambda r: leak(r["methods"]["CEILING"])) if clin else None,
            "decision": "report clinical SEPARATELY; headline discovery metric on non-clinical (CEILING==0)",
        },
        "oracle_noise_kstar1": {
            "n_no_path_but_leak": len(noise), "ids": noise,
            "note": "discovery's k=3 adversary failed to derive from the operands while verify's succeeded -> oracle variance, contributes to k*=1 discovery error; a limitation of the k=3 budget",
        },
        "NONCLINICAL_by_kstar": by_stratum(nonclin),
        "NONCLINICAL_reweighted": {
            "OURS_leak": wmean(nonclin, lambda r: leak(r["methods"]["OURS"])),
            "CEILING_leak": wmean(nonclin, lambda r: leak(r["methods"]["CEILING"])),
            "A0_leak": wmean(nonclin, lambda r: leak(r["methods"]["A0"])),
            "A2_leak": wmean(nonclin, lambda r: leak(r["methods"]["A2"])),
            "discovery_error_OURS_minus_CEILING": round(
                wmean(nonclin, lambda r: leak(r["methods"]["OURS"])) - wmean(nonclin, lambda r: leak(r["methods"]["CEILING"])), 3),
            "mean_calls": {m: wmean(nonclin, lambda r, m=m: r["methods"][m]["total_calls"]) for m in METHODS},
        },
        "CLINICAL_by_kstar": by_stratum(clin) if clin else {},
        "nonclinical_stratum_n": {str(k): len([r for r in nonclin if r["k_star"] == k]) for k in (1, 2, 3, 4)},
    }
    (RES / "phase6_analysis.json").write_text(json.dumps(out, indent=2, default=str))

    nc = out["NONCLINICAL_reweighted"]
    print("== PHASE 6 ANALYSIS (clinical-separated) ==")
    print(f"  spend ${out['actual_spend_usd']};  non-clinical n={len(nonclin)}  clinical n={len(clin)}")
    print(f"  CLINICAL FLOOR: CEILING leaks {out['clinical_floor']['ceiling_leak_clinical']} (binary value) -> reported separately")
    print(f"  ORACLE NOISE (k*=1, no-path-but-leak): {out['oracle_noise_kstar1']['n_no_path_but_leak']} targets")
    print(f"\n  NON-CLINICAL RQ2 leak by k*:")
    for k, s in out["NONCLINICAL_by_kstar"].items():
        print(f"    k*={k} n={s['n']:>2}: OURS={s['RQ2_leak']['OURS']:.2f} A0={s['RQ2_leak']['A0']:.2f} "
              f"A2={s['RQ2_leak']['A2']:.2f} CEIL={s['RQ2_leak']['CEILING']:.2f} | disc_err={s['RQ2_discovery_error_OURS_minus_CEILING']:.2f}")
    print(f"\n  NON-CLINICAL reweighted: OURS_leak={nc['OURS_leak']} CEILING_leak={nc['CEILING_leak']} "
          f"A0_leak={nc['A0_leak']} discovery_error={nc['discovery_error_OURS_minus_CEILING']}")
    print(f"  -> wrote {RES/'phase6_analysis.json'}")


if __name__ == "__main__":
    main()
