"""3.2 -- second adversary at VERIFY (attacks rejection risk #1 and objection 4's three-roles
contamination). Re-verify the Phase-6 deletion sets of OURS / A0 / A2 with the stronger, DIFFERENT
model (config.SECOND_MODEL = gpt-4o), and compare leak per method under both adversaries. Scoped to a
k*-stratified non-clinical subsample to fit budget (gpt-4o is ~15x pricier than the mini adversary).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402

RES = config.RESULTS_DIR / "v2"
METHODS = ["OURS", "A0", "A2"]
N_SUB = 60


def store_for(t, allf):
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    return pl.build_store(t, allf, rng)


def main():
    ev = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]
    evm = {f["id"]: f for f in ev}
    rows0 = json.loads((RES / "phase6_results.json").read_text())["rows"]
    nonclin = [r for r in rows0 if r["domain"] != "clinical"]
    # k*-stratified subsample
    by = defaultdict(list)
    for r in nonclin: by[r["k_star"]].append(r)
    rng = random.Random(config.GLOBAL_SEED)
    sub = []
    for k in sorted(by):
        rng.shuffle(by[k]); sub += by[k][:max(1, N_SUB * len(by[k]) // len(nonclin))]
    sub = sub[:N_SUB]
    print(f"3.2: re-verify {len(sub)} non-clinical targets x {len(METHODS)} methods with {config.SECOND_MODEL}", flush=True)

    def one(r):
        t = evm[r["id"]]; store = store_for(t, ev)
        res = {"id": r["id"], "k_star": r["k_star"]}
        for m in METHODS:
            D = set(r["methods"][m]["codelete"])
            surviving = [x for x in store if x not in D]
            v = pl.verify(t, surviving, adversary_model=config.SECOND_MODEL)
            res[m] = {"leak_gpt4o": v["max_rate"] > 0, "leak_mini": r["methods"][m]["verify"]["max_rate"] > 0}
        return res

    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, sub))

    n = len(rows)
    out = {"experiment": "second_adversary", "second_model": config.SECOND_MODEL, "n": n, "per_method": {}}
    for m in METHODS:
        mini = sum(r[m]["leak_mini"] for r in rows) / n
        gpt4o = sum(r[m]["leak_gpt4o"] for r in rows) / n
        flipped = sum(r[m]["leak_gpt4o"] != r[m]["leak_mini"] for r in rows)
        out["per_method"][m] = {"leak_mini": round(mini, 3), "leak_gpt4o": round(gpt4o, 3),
                                "delta": round(gpt4o - mini, 3), "flipped": flipped}
    ranking_stable = (out["per_method"]["A2"]["leak_gpt4o"] <= out["per_method"]["OURS"]["leak_gpt4o"]) == \
                     (out["per_method"]["A2"]["leak_mini"] <= out["per_method"]["OURS"]["leak_mini"])
    out["a0_still_fails"] = out["per_method"]["A0"]["leak_gpt4o"]
    out["ours_vs_a2_ranking_stable"] = ranking_stable
    out["verdict"] = ("leaks STABLE across adversaries -> single-adversary objection largely dissolves"
                      if all(abs(out["per_method"][m]["delta"]) <= 0.1 for m in METHODS)
                      else "leaks ADVERSARY-DEPENDENT -> every number must be reported 'under adversary X'")
    (RES / "second_adversary.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"== 3.2 second adversary ({config.SECOND_MODEL}, n={n}) ==")
    print(f"  {'method':>6} | {'leak mini':>9} {'leak gpt4o':>10} {'delta':>6} {'flipped':>7}")
    for m in METHODS:
        pm = out["per_method"][m]
        print(f"  {m:>6} | {pm['leak_mini']:>9} {pm['leak_gpt4o']:>10} {pm['delta']:>6} {pm['flipped']:>7}")
    print(f"  OURS-vs-A2 ranking stable: {ranking_stable}; A0 still fails: {out['a0_still_fails']}")
    print(f"  -> {out['verdict']}")
    print(f"  -> wrote {RES/'second_adversary.json'}")


if __name__ == "__main__":
    main()
