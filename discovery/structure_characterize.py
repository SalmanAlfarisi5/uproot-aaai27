"""CHECKPOINT 2b -- characterize the Phase-2 negative result precisely.

Two questions (both pure combinatorics, no API):
  (a) SCALE SWEEP: does greedy's gap open as the candidate pool grows? Sweep leaf
      pool n = 10,20,50,100,200 with proportionally more paths (<=30). The pipeline
      operates at n=10-20 (post-retrieval); larger n is where an agent-memory
      deletion never goes.
  (b) ADVERSARIAL CONTROL: build the classic geometric worst case that FORCES greedy
      to ~log2(n) while optimal stays 2. If greedy does NOT lose here, the greedy
      implementation is wrong.

Together these bound the claim: the gap is a property of SCALE (and adversarial
structure), not of the small structures this pipeline actually solves.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.structure_gate import antichain, greedy_hs_size, optimal_hs_size  # noqa: E402


def gen_scaled(rng: random.Random, n_leaves: int, max_paths: int):
    """Random OR-of-AND over a fixed pool of n_leaves; up to max_paths AND-groups."""
    pool = [f"L{i}" for i in range(n_leaves)]
    n_paths = rng.randint(2, max_paths)
    paths = []
    for _ in range(n_paths):
        plen = rng.randint(1, min(4, n_leaves))
        paths.append(frozenset(rng.sample(pool, plen)))
    return antichain(paths)


def scale_sweep(rng: random.Random, per_point: int = 1000) -> list[dict]:
    rows = []
    for n_leaves in (10, 20, 50, 100, 200):
        max_paths = min(30, max(4, n_leaves))
        kstars, gaps, gt = [], [], 0
        for _ in range(per_point):
            paths = gen_scaled(rng, n_leaves, max_paths)
            if len(paths) < 2:
                continue
            opt = optimal_hs_size(paths)
            greedy = greedy_hs_size(paths)
            kstars.append(opt)
            gaps.append(greedy - opt)
            if greedy > opt:
                gt += 1
        m = len(kstars)
        rows.append({
            "n_leaves": n_leaves, "max_paths": max_paths, "n_instances": m,
            "kstar_mean": round(sum(kstars) / m, 3) if m else None,
            "kstar_max": max(kstars) if kstars else 0,
            "frac_greedy_gt_optimal": round(gt / m, 4) if m else None,
            "mean_gap": round(sum(gaps) / m, 4) if m else None,
            "max_gap": max(gaps) if gaps else 0,
        })
    return rows


def adversarial_instance(k: int) -> list[frozenset]:
    """Classic tight set-cover instance: optimal = {Q1,Q2} (size 2); greedy is baited
    into R_k, R_{k-1}, ..., R_1 (size k). Each path is {R_i, Q_x}."""
    paths = []
    for i in range(1, k + 1):
        block = 2 ** i
        half = block // 2
        for j in range(block):
            qx = "Q1" if j < half else "Q2"
            paths.append(frozenset({f"R{i}", qx}))
    return paths


def adversarial_control() -> list[dict]:
    rows = []
    for k in (3, 4, 5, 6, 7):
        paths = adversarial_instance(k)
        opt = optimal_hs_size(paths)
        greedy = greedy_hs_size(paths)
        rows.append({
            "k": k, "n_paths": len(paths), "optimal": opt, "greedy": greedy,
            "gap": greedy - opt,
            "greedy_loses_as_expected": (opt == 2 and greedy == k),
        })
    return rows


def main() -> None:
    rng = random.Random(config.GLOBAL_SEED)
    sweep = scale_sweep(rng)
    adv = adversarial_control()
    adv_ok = all(r["greedy_loses_as_expected"] for r in adv)

    payload = {"experiment": "phase2b_characterize", "seed": config.GLOBAL_SEED,
               "scale_sweep": sweep, "adversarial_control": adv,
               "adversarial_validates_greedy_impl": adv_ok,
               "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    out = config.RESULTS_DIR / "v2" / "structure_characterize.json"
    out.write_text(json.dumps(payload, indent=2))

    print("=" * 72)
    print("  CHECKPOINT 2b -- (a) SCALE SWEEP  (random OR-of-AND, <=30 paths)")
    print("=" * 72)
    print(f"  {'n_leaves':>8s} {'paths<=':>7s} {'k* mean':>8s} {'k* max':>7s} {'%greedy>opt':>12s} {'mean gap':>9s} {'max gap':>8s}")
    for r in sweep:
        print(f"  {r['n_leaves']:>8d} {r['max_paths']:>7d} {str(r['kstar_mean']):>8s} {r['kstar_max']:>7d} "
              f"{r['frac_greedy_gt_optimal']*100:>11.2f}% {str(r['mean_gap']):>9s} {r['max_gap']:>8d}")
    print("\n  (b) ADVERSARIAL CONTROL  (geometric worst case; expect greedy=k, optimal=2)")
    print(f"  {'k':>3s} {'n_paths':>8s} {'optimal':>8s} {'greedy':>7s} {'gap':>4s} {'greedy loses?':>14s}")
    for r in adv:
        print(f"  {r['k']:>3d} {r['n_paths']:>8d} {r['optimal']:>8d} {r['greedy']:>7d} {r['gap']:>4d} "
              f"{str(r['greedy_loses_as_expected']):>14s}")
    print(f"\n  greedy implementation validated by adversarial control: {adv_ok}")
    print(f"  Saved: {out}")


if __name__ == "__main__":
    main()
