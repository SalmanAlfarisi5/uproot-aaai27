"""CHECKPOINT 3a §1 -- is the greedy gap governed by OVERLAP DENSITY, not pool size n?

The earlier sweep capped paths at 30 while n grew, so density (paths per leaf) fell as
n rose -- which may be why the gap rose then fell. Two controlled sweeps to separate the
two:
  (A) CONSTANT density: grow n with paths proportional (paths = n/2). If the gap is
      density-driven it should stay ~flat across n; if pool-size-driven it should move.
  (B) FIXED n=20, vary density (n_paths): the gap should track density.

Density metric = mean leaf-reuse = (sum of path lengths) / (# distinct leaves). >1 means
leaves are shared across paths (overlap). Pure combinatorics, no API.
"""
from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.structure_gate import antichain, greedy_hs_size, optimal_hs_size  # noqa: E402


def gen(rng, n_leaves, n_paths):
    pool = [f"L{i}" for i in range(n_leaves)]
    paths = [frozenset(rng.sample(pool, rng.randint(1, min(4, n_leaves)))) for _ in range(n_paths)]
    return antichain(paths)


def measure(rng, n_leaves, n_paths, per=1500):
    kk, gg, gt, dens = [], [], 0, []
    for _ in range(per):
        p = gen(rng, n_leaves, n_paths)
        if len(p) < 2:
            continue
        opt = optimal_hs_size(p)
        gr = greedy_hs_size(p)
        kk.append(opt)
        gg.append(gr - opt)
        if gr > opt:
            gt += 1
        distinct = len(set().union(*p))
        dens.append(sum(len(x) for x in p) / distinct)
    m = len(kk)
    return {"n_leaves": n_leaves, "n_paths": n_paths, "n": m,
            "paths_per_leaf": round(n_paths / n_leaves, 2),
            "mean_leaf_reuse_density": round(sum(dens) / m, 3) if m else None,
            "kstar_mean": round(sum(kk) / m, 2) if m else None,
            "frac_greedy_gt": round(gt / m, 4) if m else None,
            "mean_gap": round(sum(gg) / m, 4) if m else None,
            "max_gap": max(gg) if gg else 0}


def main():
    rng = random.Random(config.GLOBAL_SEED)
    constant = [measure(rng, n, max(2, n // 2)) for n in (10, 20, 40, 80, 160)]
    fixed_n = [measure(rng, 20, npaths) for npaths in (5, 10, 15, 20, 30, 40, 60)]

    payload = {"experiment": "phase3a_density", "seed": config.GLOBAL_SEED,
               "constant_density_sweep": constant, "fixed_n_density_sweep": fixed_n,
               "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    out = config.RESULTS_DIR / "v2" / "structure_density.json"
    out.write_text(json.dumps(payload, indent=2))

    print("=" * 74)
    print("  (A) CONSTANT density (paths = n/2): gap vs n at fixed paths-per-leaf=0.5")
    print("=" * 74)
    print(f"  {'n_leaves':>8s} {'n_paths':>7s} {'density':>8s} {'k* mean':>8s} {'%greedy>opt':>12s} {'mean gap':>9s}")
    for r in constant:
        print(f"  {r['n_leaves']:>8d} {r['n_paths']:>7d} {r['mean_leaf_reuse_density']:>8.2f} "
              f"{r['kstar_mean']:>8.2f} {r['frac_greedy_gt']*100:>11.2f}% {r['mean_gap']:>9.4f}")
    print("\n  (B) FIXED n=20, varying density (n_paths): gap vs density")
    print(f"  {'n_paths':>7s} {'density':>8s} {'k* mean':>8s} {'%greedy>opt':>12s} {'mean gap':>9s} {'max':>4s}")
    for r in fixed_n:
        print(f"  {r['n_paths']:>7d} {r['mean_leaf_reuse_density']:>8.2f} {r['kstar_mean']:>8.2f} "
              f"{r['frac_greedy_gt']*100:>11.2f}% {r['mean_gap']:>9.4f} {r['max_gap']:>4d}")
    print(f"\n  Saved: {out}")


if __name__ == "__main__":
    main()
