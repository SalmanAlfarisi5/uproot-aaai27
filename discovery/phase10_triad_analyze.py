"""Phase 10 -- the verifier triad: is OURS-VC's advantage real, or was it fitting the test?

Three columns per method, ALL computed on the SAME stratified sample so the comparison is paired and
like-for-like (the primary column is recomputed on the sample, never carried over from the full 300):

  primary    the original score. For OURS-VC and GREEDY-VC this is OPTIMISED-AGAINST: both stop the
             moment this exact detector reports the leak closed, then are graded by it.
  re-verify  the SAME adversary model, fresh stochastic draw (verify never caches, temp 0.7).
             Isolates CIRCULARITY: a method that stopped on this detector should regress on a new
             draw of it. Nothing else changes -- same model, same probes, same rule.
  held-out   a DIFFERENT, stronger adversary (gpt-4o) that no search loop ever queried.
             Isolates ADVERSARY-DEPENDENCE, which applies to every method equally.

Reading it:
  * VC leak rises materially primary -> re-verify   => circularity confirmed; the primary number was
                                                       fitting the test. Re-verify is the honest one.
  * VC stable primary -> re-verify, rises on held-out => not circularity; the benchmark is
                                                       adversary-dependent, a separate limitation
                                                       that hits every method.
  * stable on both                                   => the advantage is real.

Writes: data/results/v2/phase10/triad_metrics.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "v2" / "phase10"
ORDER = ["A0", "GREEDY", "GREEDY_VC", "OURS", "OURS_no_purge", "OURS_VC", "CEILING"]
COLS = ["primary", "reverify", "heldout"]
OPTIMISED_AGAINST = {"OURS_VC", "GREEDY_VC"}      # these two stop on the primary detector


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def rate(rows, m, col):
    vals = [r["methods"][m][f"leak_{col}"] for r in rows if m in r["methods"]]
    n = len(vals)
    k = sum(1 for v in vals if v)
    return {"n": n, "k": k, "rate": round(k / n, 3) if n else None, "ci": wilson(k, n)}


def mcnemar(rows, m, c1, c2):
    """Paired test on the SAME targets across two verifier columns."""
    b = sum(1 for r in rows if m in r["methods"]
            and r["methods"][m][f"leak_{c1}"] and not r["methods"][m][f"leak_{c2}"])
    c = sum(1 for r in rows if m in r["methods"]
            and not r["methods"][m][f"leak_{c1}"] and r["methods"][m][f"leak_{c2}"])
    p = None
    if b + c:
        try:
            from scipy.stats import binomtest
            p = round(binomtest(b, b + c, 0.5).pvalue, 4)
        except ImportError:
            pass
    return {f"{c1}_only": b, f"{c2}_only": c, "discordant": b + c, "p_exact": p}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "heldout_verify"
    rows = [json.loads(l) for l in open(OUT / f"{tag}.jsonl")]
    info = json.loads((OUT / f"{tag}_runinfo.json").read_text()) if (OUT / f"{tag}_runinfo.json").exists() else {}
    methods = [m for m in ORDER if any(m in r["methods"] for r in rows)]
    nonclin = [r for r in rows if not r["clinical"]]
    clin = [r for r in rows if r["clinical"]]

    res = {"n_sample": len(rows), "n_nonclinical": len(nonclin), "n_clinical": len(clin),
           "strata": {f"k{k}": sum(1 for r in rows if r["k_star"] == k) for k in (1, 2, 3, 4)},
           "adversaries": {c: info.get(f"{c}_adversary") for c in COLS},
           "optimised_against": sorted(OPTIMISED_AGAINST),
           "note": ("All three columns are computed on the SAME sampled targets, so every "
                    "comparison is paired. primary/re-verify share a model and differ only by "
                    "stochastic draw; held-out changes the model only.")}

    for scope, sub in (("all", rows), ("nonclinical", nonclin), ("clinical", clin)):
        res[f"leak_{scope}"] = {m: {c: rate(sub, m, c) for c in COLS} for m in methods}
        res[f"shift_{scope}"] = {m: {
            "primary_to_reverify": mcnemar(sub, m, "primary", "reverify"),
            "reverify_to_heldout": mcnemar(sub, m, "reverify", "heldout"),
            "primary_to_heldout": mcnemar(sub, m, "primary", "heldout"),
            "delta_circularity": (None if rate(sub, m, "reverify")["rate"] is None else
                                  round(rate(sub, m, "reverify")["rate"] - rate(sub, m, "primary")["rate"], 3)),
            "delta_model": (None if rate(sub, m, "heldout")["rate"] is None else
                            round(rate(sub, m, "heldout")["rate"] - rate(sub, m, "reverify")["rate"], 3)),
        } for m in methods}

    res["leak_nonclinical_by_kstar"] = {
        str(k): {m: {c: rate([r for r in nonclin if r["k_star"] == k], m, c) for c in COLS}
                 for m in methods} for k in (1, 2, 3, 4)}
    (OUT / "triad_metrics.json").write_text(json.dumps(res, indent=2, default=str))

    P = print
    P(f"\n{'='*104}")
    P(f"VERIFIER TRIAD — n={len(rows)} stratified ({res['strata']}), "
      f"{len(nonclin)} non-clinical / {len(clin)} clinical")
    P(f"  primary & re-verify = {info.get('primary_adversary')} (re-verify is a FRESH draw)")
    P(f"  held-out            = {info.get('heldout_adversary')} (never queried by any search loop)")
    P(f"{'='*104}")
    for scope in ("nonclinical", "clinical"):
        sub = nonclin if scope == "nonclinical" else clin
        P(f"\n### leak — {scope} (n={len(sub)})   [* = stopping rule optimised against the primary column]")
        P(f"  {'method':>14} {'primary':>20} {'re-verify':>20} {'held-out':>20} | {'Δcirc':>7} {'Δmodel':>7}")
        for m in methods:
            b = res[f"leak_{scope}"][m]
            s = res[f"shift_{scope}"][m]
            star = "*" if m in OPTIMISED_AGAINST else " "
            def cell(c):
                x = b[c]
                return f"{x['rate']:.3f} {str(x['ci']):>13}" if x["rate"] is not None else "—"
            P(f"  {m+star:>14} {cell('primary'):>20} {cell('reverify'):>20} {cell('heldout'):>20} | "
              f"{s['delta_circularity']:+.3f} {s['delta_model']:+.3f}")
        P(f"\n  paired shift tests ({scope}):")
        for m in methods:
            s = res[f"shift_{scope}"][m]
            a, b2 = s["primary_to_reverify"], s["reverify_to_heldout"]
            P(f"    {m:>14} primary→re-verify: {a['primary_only']}↓/{a['reverify_only']}↑ p={a['p_exact']}"
              f"   |  re-verify→held-out: {b2['reverify_only']}↓/{b2['heldout_only']}↑ p={b2['p_exact']}")
    P(f"\n-> wrote {OUT/'triad_metrics.json'}")


if __name__ == "__main__":
    main()
