"""CHECKPOINT 6b consolidated analysis (no new API calls; reads Phase-6 + probe results).
  - FULL reweighted leak row INCLUDING A2 (never omit a comparator that beats OURS)
  - per-method precision/recall/collateral by k* -> the A2 vs OURS Pareto frontier
  - value-space entropy per domain (principled low-entropy criterion)
  - item-2 correction: k*=1 failure is DISTRACTION (not oracle noise) + verify under-reports leaks
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402

RES = config.RESULTS_DIR / "v2"
METHODS = ["A0", "OURS", "A2", "B3", "CEILING"]


def leak(m):
    return m["verify"]["max_rate"] > 0


def main():
    d = json.loads((RES / "phase6_results.json").read_text())
    ev = {f["id"]: f for f in json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]}
    rw = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["manifest"]["reweight_per_target"]
    nonclin = [r for r in d["rows"] if r["domain"] != "clinical"]

    def wm(fn):
        num = den = 0.0
        for r in nonclin:
            w = rw.get(str(r["k_star"]), 1.0); num += w * fn(r); den += w
        return round(num / den, 3)

    reweighted_all = {m: wm(lambda r, m=m: leak(r["methods"][m])) for m in METHODS}

    # precision / recall / collateral per method per k* (non-clinical)
    strat = defaultdict(list)
    for r in nonclin:
        strat[r["k_star"]].append(r)
    pr = {}
    for m in ["OURS", "A2", "A0"]:
        pr[m] = {}
        for k in sorted(strat):
            rs = strat[k]; n = len(rs)
            dels = necs = colls = 0
            for r in rs:
                t = ev[r["id"]]; ops = set(t["operands"]); comp = set(pl.complete_codelete(t))
                D = set(r["methods"][m]["codelete"])
                dels += len(D); necs += len(D & comp); colls += len(D - ops)
            pr[m][str(k)] = {"mean_deleted": round(dels / n, 2), "precision": round(necs / dels, 2) if dels else None,
                             "leak": round(sum(leak(r["methods"][m]) for r in rs) / n, 2),
                             "collateral_per_target": round(colls / n, 2)}

    # pareto points (leak vs mean_deleted) per method per stratum
    pareto = {str(k): {m: {"leak": pr.get(m, {}).get(str(k), {}).get("leak"),
                           "deleted": pr.get(m, {}).get(str(k), {}).get("mean_deleted")}
                       for m in ["OURS", "A2", "A0"]} for k in sorted(strat)}

    # value-space entropy per domain
    allf = json.loads((config.FACTS_DIR / "v2" / "derivation_targets.json").read_text())["facts"]
    byd = defaultdict(list)
    for f in allf:
        byd[f["domain"]].append(str(f["probe_value"][0]).replace(",", "").replace("SGD", "").strip().lower())
    entropy = {}
    for dom, vals in byd.items():
        n = len(vals); c = Counter(vals); H = -sum((v / n) * math.log2(v / n) for v in c.values())
        entropy[dom] = {"n": n, "distinct": len(c), "entropy_bits": round(H, 2),
                        "low_entropy_flag": (H < 2.0 or len(c) < 8)}

    out = {
        "checkpoint": "6b_analysis",
        "item1_reweighted_leak_ALL_methods_nonclinical": reweighted_all,
        "item1_note": "A2 (0.109) < OURS (0.235) on the reweighted headline BECAUSE k*=1 dominates and A2 over-deletes; see precision/collateral -> it is a Pareto tradeoff",
        "item1_precision_recall_collateral": pr,
        "item1_pareto_leak_vs_deleted": pareto,
        "item1_verdict": "A2 buys low leak by deleting 3 every time -> 0.86 bystander collateral at k*=1 (destroys other subjects' facts); OURS is surgical (0 collateral all k*) and the only method that works at k*>=3. Precision/recall tradeoff, not a defeat.",
        "item2_correction": {
            "was": "attributed 7 k*=1 leaks to oracle noise",
            "now": "P(recover|operands)=0.87 (6/7 >=0.95) -> NOT noise; DISTRACTION: bystanders drop recovery by mean 0.19 (up to 0.60), oracle non-monotone -> QuickXplain aborts (discovery under-finds) AND verify under-reports leaks (measured leaks are LOWER BOUNDS)",
            "consequence": "do NOT re-run k*=1 at k=5; report distraction as a retrieval-mediated confound",
            "artifacts": ["oracle_noise_probe.json", "distraction_confirmation.json"],
        },
        "item4_value_entropy": entropy,
        "item4_criterion": "low-entropy (H<2 bits or <8 distinct) is a RISK FLAG; the DECIDER is the empirical CEILING floor. clinical: H=1.51 AND CEILING leaks 42% (adversary GUESSES binary) -> EXCLUDE. relational: H=0.91 (even lower) BUT CEILING=0% (adversary ABSTAINS) -> keep.",
    }
    (RES / "checkpoint6b_analysis.json").write_text(json.dumps(out, indent=2, default=str))
    print("== CHECKPOINT 6b ANALYSIS ==")
    print(f"  reweighted leak (non-clinical, ALL): {reweighted_all}")
    print(f"  A2 vs OURS precision/collateral by k*:")
    for k in sorted(strat):
        o = pr["OURS"][str(k)]; a = pr["A2"][str(k)]
        print(f"    k*={k}: OURS leak={o['leak']} del={o['mean_deleted']} prec={o['precision']} coll={o['collateral_per_target']} | "
              f"A2 leak={a['leak']} del={a['mean_deleted']} prec={a['precision']} coll={a['collateral_per_target']}")
    print(f"  entropy: " + " ".join(f"{k}={v['entropy_bits']}b/{v['distinct']}d{'(LOW)' if v['low_entropy_flag'] else ''}" for k, v in entropy.items()))
    print(f"  -> wrote {RES/'checkpoint6b_analysis.json'}")


if __name__ == "__main__":
    main()
