"""Phase 2 -- structure-search GATE.

Empirically test whether minimum-cardinality solving is even justified at our scale
BEFORE building datasets on that assumption. For random boolean re-derivation
structures, compare:
  * OPTIMAL   minimum hitting set  (pysat Hitman)
  * GREEDY    max-coverage set-cover hitting set
and cross-check Hitman against the repo's brute-force `min_hitting_sets`
(planner/entailment_dag) -- they MUST agree, or we stop.

Families:
  or_low_overlap   OR-of-AND paths, mostly disjoint leaves
  or_high_overlap  OR-of-AND paths, heavily shared leaves (where greedy CAN lose)
  threshold        at_least(r, n), r in {2,3}, n in {4,5,6}

GATE 2: if FEWER than ~20% of instances in EVERY family have greedy > optimal, then
minimum-cardinality solving is not justified at this scale -> say so plainly and stop;
the paper's centre of gravity moves to fragility. (Reported honestly, not softened.)

Run:  <myenv>/bin/python discovery/structure_gate.py [--n 1000]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from planner.entailment_dag import min_codelete_size, formula_threshold  # noqa: E402
from pysat.examples.hitman import Hitman  # noqa: E402

GAP_THRESHOLD = 0.20   # GATE 2: >=20% greedy>optimal in some family justifies min-cardinality


def antichain(paths: list[frozenset]) -> list[frozenset]:
    """Keep only minimal sufficient sets (drop any path that is a superset of another)."""
    uniq = set(paths)
    return [p for p in uniq if not any(q < p for q in uniq)]


def gen_or_of_and(rng: random.Random, share: float):
    """Random OR-of-AND. `share` = prob a path leaf reuses an existing leaf (overlap)."""
    n_paths = rng.randint(2, 6)
    pool: list[str] = []
    paths = []
    for _ in range(n_paths):
        plen = rng.randint(1, 4)
        path: set[str] = set()
        while len(path) < plen:
            if pool and (rng.random() < share or len(pool) >= 12):
                path.add(rng.choice(pool))
            else:
                nl = f"L{len(pool)}"
                pool.append(nl)
                path.add(nl)
        paths.append(frozenset(path))
    paths = antichain(paths)
    return paths


def gen_threshold(rng: random.Random):
    r = rng.choice([2, 3])
    n = rng.choice([4, 5, 6])
    if r >= n:
        n = r + 1
    leaves = [f"L{i}" for i in range(n)]
    paths = [frozenset(c) for c in combinations(leaves, r)]   # any r survivors suffice
    formula = formula_threshold(leaves, r)
    return paths, formula, r, n


def or_formula(paths: list[frozenset]) -> dict:
    return {"op": "OR", "args": [{"op": "AND", "args": sorted(p)} for p in paths]}


def optimal_hs_size(paths: list[frozenset]) -> int:
    h = Hitman(bootstrap_with=[list(p) for p in paths], htype="sorted")
    hs = h.get()
    h.delete()
    return len(hs or [])


def greedy_hs_size(paths: list[frozenset]) -> int:
    remaining = [set(p) for p in paths]
    chosen = 0
    while remaining:
        cnt = Counter(l for p in remaining for l in p)
        best = max(cnt, key=lambda l: (cnt[l], l))   # deterministic tiebreak
        chosen += 1
        remaining = [p for p in remaining if best not in p]
    return chosen


def run_family(name: str, gen, n: int, rng: random.Random) -> dict:
    kstars, gaps, greedy_gt = [], [], 0
    disagreements = 0
    for _ in range(n):
        if name == "threshold":
            paths, formula, _r, _nn = gen(rng)
        else:
            paths = gen(rng)
            if len(paths) < 2:          # need a non-trivial structure
                continue
            formula = or_formula(paths)
        opt = optimal_hs_size(paths)
        brute = min_codelete_size(formula)          # repo brute force -- cross-check
        if opt != brute:
            disagreements += 1
            continue
        greedy = greedy_hs_size(paths)
        kstars.append(opt)
        gaps.append(greedy - opt)
        if greedy > opt:
            greedy_gt += 1
    m = len(kstars)
    gt_gaps = [g for g in gaps if g > 0]
    return {
        "family": name, "n_instances": m,
        "cross_check_disagreements": disagreements,
        "kstar_distribution": dict(sorted(Counter(kstars).items())),
        "kstar_mean": round(sum(kstars) / m, 3) if m else None,
        "frac_greedy_gt_optimal": round(greedy_gt / m, 4) if m else None,
        "mean_gap": round(sum(gaps) / m, 4) if m else None,
        "mean_gap_when_gt": round(sum(gt_gaps) / len(gt_gaps), 3) if gt_gaps else 0.0,
        "max_gap": max(gaps) if gaps else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="instances per family")
    args = ap.parse_args()
    rng = random.Random(config.GLOBAL_SEED)

    families = [
        ("or_low_overlap", lambda r: gen_or_of_and(r, share=0.10)),
        ("or_high_overlap", lambda r: gen_or_of_and(r, share=0.75)),
        ("threshold", gen_threshold),
    ]
    results = [run_family(name, gen, args.n, rng) for name, gen in families]

    total_disagree = sum(r["cross_check_disagreements"] for r in results)
    any_family_ge = any((r["frac_greedy_gt_optimal"] or 0) >= GAP_THRESHOLD for r in results)
    gate = {
        "threshold": GAP_THRESHOLD,
        "per_family_frac_greedy_gt": {r["family"]: r["frac_greedy_gt_optimal"] for r in results},
        "any_family_meets_threshold": any_family_ge,
        "verdict": ("PASS -- minimum-cardinality solving is justified (>=20% greedy>optimal in "
                    "at least one family)" if any_family_ge else
                    "FAIL -- greedy ~ optimal in EVERY family (<20% gap); minimum-cardinality "
                    "solving is NOT justified at this scale. Move the paper's centre of gravity "
                    "to the fragility / non-monotone contribution."),
    }

    payload = {"experiment": "phase2_structure_gate", "seed": config.GLOBAL_SEED,
               "n_per_family": args.n,
               "hitman_vs_bruteforce_disagreements_total": total_disagree,
               "families": results, "gate": gate,
               "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    out = config.RESULTS_DIR / "v2" / "structure_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    print("=" * 72)
    print("  PHASE 2 -- STRUCTURE-SEARCH GATE")
    print("=" * 72)
    print(f"  Hitman vs brute-force min_hitting_sets disagreements: {total_disagree} "
          f"({'OK -- exact solver agrees with the repo' if total_disagree == 0 else 'MISMATCH -- STOP'})")
    print(f"  {'family':16s} {'n':>5s} {'k* mean':>8s} {'k* dist':>22s} {'%greedy>opt':>12s} {'mean gap':>9s} {'max':>4s}")
    for r in results:
        print(f"  {r['family']:16s} {r['n_instances']:>5d} {str(r['kstar_mean']):>8s} "
              f"{str(r['kstar_distribution']):>22s} {r['frac_greedy_gt_optimal']*100:>11.1f}% "
              f"{str(r['mean_gap']):>9s} {r['max_gap']:>4d}")
    print("-" * 72)
    print(f"  GATE 2: {gate['verdict']}")
    print(f"  Saved: {out}")


if __name__ == "__main__":
    main()
