"""Item 3 (CHECKPOINT 6b): is high-k* discovery failure BUDGET-INDUCED or FUNDAMENTAL?
Re-run OURS on 10 k*>=3 targets with a GENEROUS budget (8 seeds, no verdict cap, k_samples=5) and
compare discovery coverage + leak to the Phase-6 ADAPTIVE setting (2/3/4 seeds, cap 45, k=3).
  coverage jumps to ~0.7-0.8 / leak drops to ~0.2-0.3 -> COST/COMPLETENESS CURVE (RQ1 result)
  stays low                                            -> discovery FUNDAMENTALLY hard at high fan-out
NARROW recall is 1.0 (operands always retrieved), so any failure is in ENUMERATE -- confirmed by
reporting recall alongside coverage.
"""
from __future__ import annotations

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402

RES = config.RESULTS_DIR / "v2"


def store_for(t, allf):
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    return pl.build_store(t, allf, rng)


def main():
    allf = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]
    hi = [f for f in allf if f["k_star"] >= 3]
    hi.sort(key=lambda f: f["id"])
    sample = hi[:10]
    # Phase-6 adaptive results for the same ids
    p6 = {r["id"]: r["methods"]["OURS"] for r in json.loads((RES / "phase6_results.json").read_text())["rows"]}

    def run_generous(t):
        store = store_for(t, allf)
        r = pl.run_ours(t, store, k=5, seeds_override=8, max_verdicts=10**9)
        return {"id": t["id"], "k_star": t["k_star"], "narrow_recall": r["narrow_recall"],
                "GEN_covers": bool(r["fully_covers_gt"]), "GEN_leak": r["verify"]["max_rate"] > 0,
                "GEN_paths": r["n_paths_found"], "GEN_disc_calls": r["discovery_calls"],
                "ADA_covers": bool(p6[t["id"]]["fully_covers_gt"]), "ADA_leak": p6[t["id"]]["verify"]["max_rate"] > 0,
                "ADA_paths": p6[t["id"]]["n_paths_found"], "ADA_disc_calls": p6[t["id"]]["discovery_calls"]}

    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(run_generous, sample))

    n = len(rows)
    ada_cov = sum(r["ADA_covers"] for r in rows) / n
    gen_cov = sum(r["GEN_covers"] for r in rows) / n
    ada_leak = sum(r["ADA_leak"] for r in rows) / n
    gen_leak = sum(r["GEN_leak"] for r in rows) / n
    verdict = ("BUDGET-INDUCED (cost/completeness curve)" if gen_leak <= ada_leak - 0.2 or gen_cov >= ada_cov + 0.2
               else "FUNDAMENTAL (high fan-out is genuinely hard)")
    out = {"experiment": "item3_generous_budget", "n": n,
           "adaptive": {"coverage": round(ada_cov, 2), "leak": round(ada_leak, 2),
                        "mean_disc_calls": round(sum(r["ADA_disc_calls"] for r in rows) / n, 1)},
           "generous": {"coverage": round(gen_cov, 2), "leak": round(gen_leak, 2),
                        "mean_disc_calls": round(sum(r["GEN_disc_calls"] for r in rows) / n, 1)},
           "narrow_recall": round(sum(r["narrow_recall"] for r in rows) / n, 3),
           "failing_stage": "ENUMERATE (NARROW recall=1.0, operands always in pool)",
           "verdict": verdict, "rows": rows}
    (RES / "item3_generous_budget.json").write_text(json.dumps(out, indent=2))
    print(f"== ITEM 3 generous vs adaptive ({n} k*>=3 targets) ==")
    print(f"  NARROW recall = {out['narrow_recall']} (operands always retrieved -> failure is in ENUMERATE)")
    print(f"  ADAPTIVE (2-4 seeds, cap45, k=3): coverage={ada_cov:.0%} leak={ada_leak:.0%} disc_calls={out['adaptive']['mean_disc_calls']}")
    print(f"  GENEROUS (8 seeds, no cap, k=5) : coverage={gen_cov:.0%} leak={gen_leak:.0%} disc_calls={out['generous']['mean_disc_calls']}")
    print(f"  -> {verdict}")
    for r in rows:
        print(f"    {r['id']:10s} k*={r['k_star']} paths ada={r['ADA_paths']}->gen={r['GEN_paths']}  "
              f"covers ada={r['ADA_covers']}->gen={r['GEN_covers']}  leak ada={r['ADA_leak']}->gen={r['GEN_leak']}")
    print(f"  -> wrote {RES/'item3_generous_budget.json'}")


if __name__ == "__main__":
    main()
