"""Item 2 (2026-07-25): build the k*-STRATIFIED Phase-6 evaluation set.

357 salvaged targets are 81% k*=1 -- near-trivial for discovery (one leak path, one fact).
Spending the budget there buys little and drags every aggregate toward the easy case. So the
Phase-6 set is:
  - EVERY target with k* >= 2   (the multi-path cases the contribution rests on)
  - a random sample of 60 with k* = 1  (characterise the easy case; show OURS does not
    over-delete on it)

Results are reported BY k* stratum, never pooled. Aggregates are reweighted to the TRUE k*
distribution over all 357 (weights recorded here) and that is stated.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
V2 = config.FACTS_DIR / "v2"

N_EASY_SAMPLE = 60


def main():
    facts = json.loads((V2 / "derivation_targets.json").read_text())["facts"]
    true_hist = Counter(f["k_star"] for f in facts)
    N = len(facts)

    multi = [f for f in facts if f["k_star"] >= 2]
    easy = [f for f in facts if f["k_star"] == 1]
    easy_sample = _rng.sample(easy, min(N_EASY_SAMPLE, len(easy)))
    eval_set = multi + easy_sample

    # reweight factor: each stratum's true share / its sampled share
    sampled_hist = Counter(f["k_star"] for f in eval_set)
    weights = {}
    for ks in sorted(true_hist):
        true_share = true_hist[ks] / N
        samp = sampled_hist.get(ks, 0)
        # per-target weight so sum over sampled stratum == true share
        weights[str(ks)] = round((true_share) / (samp / len(eval_set)), 4) if samp else 0.0

    manifest = {
        "built_by": "build_eval_set.py (item 2, 2026-07-25)",
        "seed": config.GLOBAL_SEED,
        "policy": "ALL k*>=2 + random 60 of k*=1; report by stratum; reweight aggregates to true dist",
        "n_eval": len(eval_set),
        "true_kstar_hist_over_357": {str(k): v for k, v in sorted(true_hist.items())},
        "sampled_kstar_hist": {str(k): v for k, v in sorted(sampled_hist.items())},
        "reweight_per_target": weights,
        "by_derived_from": dict(Counter(f["derived_from"] for f in eval_set)),
        "by_domain": dict(Counter(f["domain"] for f in eval_set)),
    }
    out = {"manifest": manifest, "facts": eval_set}
    (V2 / "eval_set_phase6.json").write_text(json.dumps(out, indent=2))

    print("== k*-STRATIFIED Phase-6 EVAL SET ==")
    print(f"  true k* dist over 357 : {manifest['true_kstar_hist_over_357']}")
    print(f"  eval set              : {len(eval_set)} targets")
    print(f"     k*>=2 (all)        : {len(multi)}   {dict(Counter(f['k_star'] for f in multi))}")
    print(f"     k*=1  (sample 60)  : {len(easy_sample)}")
    print(f"  sampled k* dist       : {manifest['sampled_kstar_hist']}")
    print(f"  reweight/target       : {weights}   (k*=1 down-weighted, k*>=2 up to true share)")
    print(f"  by derived_from       : {manifest['by_derived_from']}")
    print(f"  by domain             : {manifest['by_domain']}")
    print(f"  -> wrote {V2/'eval_set_phase6.json'}")


if __name__ == "__main__":
    main()
