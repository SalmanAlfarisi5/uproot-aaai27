"""Item 5 (optional, ~$0.50): does a larger NARROW cutoff net-help despite distraction?
10 k*>=3 targets at store=2000, run OURS discovery at cutoff/oracle-top_k = 10 vs 40. Report
discovery coverage + leak under both. cutoff40 wins -> recall gain > distraction (recommend it);
cutoff10 wins -> NARROW has an interior optimum (too narrow misses operands, too wide distracts).
"""
from __future__ import annotations

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import pipeline as pl, run_phase6b as p6b  # noqa: E402

RES = config.RESULTS_DIR / "v2"


def main():
    ev = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]
    hi = sorted([f for f in ev if f["k_star"] >= 3], key=lambda f: f["id"])[:10]
    pool = p6b.filler_pool()

    def run(t, cutoff):
        store = p6b.build_sized_store(t, 2000, pool)
        r = pl.run_ours(t, store, top_k=cutoff, k=3, max_verdicts=80)
        return {"id": t["id"], "k_star": t["k_star"], "cutoff": cutoff,
                "narrow_recall": r["narrow_recall"], "covers": bool(r["fully_covers_gt"]),
                "leak": r["verify"]["max_rate"] > 0, "disc_calls": r["discovery_calls"]}

    jobs = [(t, c) for t in hi for c in (10, 40)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(lambda j: run(*j), jobs))

    out = {"experiment": "item5_narrow_cutoff", "n": len(hi)}
    for c in (10, 40):
        rs = [r for r in rows if r["cutoff"] == c]; n = len(rs)
        out[f"cutoff_{c}"] = {"narrow_recall": round(sum(r["narrow_recall"] for r in rs) / n, 3),
                              "coverage": round(sum(r["covers"] for r in rs) / n, 3),
                              "leak": round(sum(r["leak"] for r in rs) / n, 3),
                              "mean_disc_calls": round(sum(r["disc_calls"] for r in rs) / n, 1)}
    c10, c40 = out["cutoff_10"], out["cutoff_40"]
    out["verdict"] = ("cutoff40 WINS: recall gain outweighs distraction -> recommend larger cutoff"
                      if c40["leak"] < c10["leak"] - 0.1 or c40["coverage"] > c10["coverage"] + 0.1
                      else "cutoff10 WINS or tie: NARROW has an interior optimum (recall vs distraction)")
    out["rows"] = rows
    (RES / "item5_cutoff.json").write_text(json.dumps(out, indent=2, default=str))
    print("== ITEM 5: NARROW cutoff 10 vs 40 (10 k*>=3 targets, store=2000) ==")
    for c in (10, 40):
        s = out[f"cutoff_{c}"]
        print(f"  cutoff={c}: recall@k={s['narrow_recall']} coverage={s['coverage']} leak={s['leak']} disc_calls={s['mean_disc_calls']}")
    print(f"  -> {out['verdict']}")
    print(f"  -> wrote {RES/'item5_cutoff.json'}")


if __name__ == "__main__":
    main()
