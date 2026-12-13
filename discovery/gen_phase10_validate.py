"""Phase 10 A2 validation: NARROW recall on the 173 new targets (free) + parametric gate (paid ~$0.10).

Recall: build each new target's enriched store (operands + 6 near_miss + 8 bystanders, top_k=10) and
measure ground-truth-leaf recall -- reported by k* and merged with the carried-127 grid (full 300).
Gate: run the base-model guessability check on all 173 new facts; report drops by domain (expect 0).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, phase9, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase10"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    do_gate = "--gate" in sys.argv
    facts = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    new = [t for t in facts if t.get("generation") == "phase10_new"]
    oracle.retrieve("warmup", ["a", "b"], top_k=1)

    # ---- NARROW recall @10 on the 173 new (free) ----
    byk = defaultdict(list)
    for t in new:
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, _ = phase9.build_enriched_store(t, facts, nm, rng)
        leaves = pl.ground_truth_leaves(t)
        cands = oracle.retrieve(t.get("question") or t.get("text"), store, top_k=10, embedder="minilm")
        rec = sum(1 for l in leaves if l in cands) / len(leaves) if leaves else 1.0
        byk[t["k_star"]].append(rec)
    recall = {str(k): {"n": len(v), "mean": round(sum(v) / len(v), 3), "below_1.0": sum(x < 1.0 for x in v)}
              for k, v in sorted(byk.items())}
    print("== NARROW recall @10 on 173 NEW targets, by k* ==")
    for k, r in recall.items():
        print(f"  k*={k}: n={r['n']:>3} mean={r['mean']} below1.0={r['below_1.0']}")

    result = {"phase": "phase10_validate", "n_new": len(new), "recall_new_by_kstar": recall}

    # ---- parametric gate on all 173 new (paid) ----
    if do_gate:
        from discovery.parametric_gate import _guessable
        drops = defaultdict(list)
        for t in new:
            if _guessable(t, k=3):
                drops[t["domain"]].append(t["id"])
        n_drop = sum(len(v) for v in drops.values())
        result["parametric_gate"] = {"n_gated": len(new), "n_dropped": n_drop,
                                     "dropped_by_domain": {d: len(v) for d, v in drops.items()},
                                     "dropped_ids": [i for v in drops.values() for i in v]}
        print(f"\n== parametric gate (k=3) on {len(new)} new facts: {n_drop} dropped ==")
        print(f"  by domain: {result['parametric_gate']['dropped_by_domain'] or '(none)'}")
    else:
        print("\n(gate skipped; pass --gate to run the paid parametric gate)")

    (OUT / "phase10_validate.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"-> wrote {OUT/'phase10_validate.json'}")


if __name__ == "__main__":
    main()
