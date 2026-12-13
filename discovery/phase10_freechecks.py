"""Phase 10 -- FREE parts of the three pre-merge checks (no API; no Track C results needed).
  Check 1 (partial): probe_value SHARING distribution (guessing-floor exposure).
  Check 3: fraction of operands that are name-less (shared template proxy) + are the low-recall
           targets concentrated among name-less operands (mechanical explanation of the recall caveat).
The results-dependent parts (CEILING non-clinical leak; k*=1 3-way relational split) run once Track C lands.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, phase9, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"


def main():
    facts = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    nonclin = [t for t in facts if t["domain"] != "clinical"]

    # ---- Check 1 (partial): probe_value sharing distribution ----
    def share_dist(cohort, label):
        c = Counter()
        for t in cohort:
            for v in t.get("probe_value", []):
                c[str(v)] += 1
        top = c.most_common(5)
        in_top5 = sum(n for _, n in top)
        print(f"  [{label}] n={len(cohort)}; top value shared by {top[0][1]} targets; "
              f"top-5 values cover {in_top5}/{len(cohort)} ({in_top5/len(cohort):.0%})")
        print(f"    top5: {[(v[:22], n) for v, n in top]}")
    print("=== CHECK 1 (partial): probe_value sharing ===")
    share_dist(facts, "all 300")
    share_dist(nonclin, "non-clinical")

    # ---- name-less proxy: an operand shared by >1 target (name-bearing operands are unique) ----
    owner = defaultdict(set)
    for t in facts:
        for op in t["operands"]:
            owner[op].add(t["id"])
    def nameless(op):
        return len(owner[op]) > 1
    all_ops = [op for t in facts for op in t["operands"]]
    frac_nl = sum(nameless(op) for op in all_ops) / len(all_ops)
    print(f"\n=== CHECK 3: name-less operands ===")
    print(f"  operands that are name-less (shared template, >1 owner): {frac_nl:.1%} of {len(all_ops)} operand-instances")

    # ---- low-recall targets (recall@10 < 1.0) + are they name-less-heavy? ----
    oracle.retrieve("warmup", ["a", "b"], top_k=1)
    low = []
    for t in facts:
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, _ = phase9.build_enriched_store(t, facts, nm, rng)
        leaves = pl.ground_truth_leaves(t)
        cands = oracle.retrieve(t.get("question") or t.get("text"), store, top_k=10, embedder="minilm")
        missing = [l for l in leaves if l not in cands]
        if missing:
            low.append({"id": t["id"], "k": t["k_star"], "domain": t["domain"],
                        "n_missing": len(missing), "n_leaves": len(leaves),
                        "missing_nameless": sum(nameless(m) for m in missing),
                        "missing_sample": missing[0][:70]})
    print(f"  low-recall targets (>=1 operand out of top-10): {len(low)}")
    for r in low:
        print(f"    {r['id']} k*={r['k']} {r['domain']}: {r['n_missing']}/{r['n_leaves']} missing, "
              f"{r['missing_nameless']} of the missing are name-less | e.g. {r['missing_sample']!r}")
    nl_missing = sum(r["missing_nameless"] for r in low)
    tot_missing = sum(r["n_missing"] for r in low)
    print(f"  => {nl_missing}/{tot_missing} of all dropped operands are name-less templates")


if __name__ == "__main__":
    main()
