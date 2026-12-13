"""Phase 10 -- CORRECTED value-sharing by TARGET (probe_value is a list; string-counts double-count
synonym sets). Unit = target; key = its probe_value SET. Reports top value-sets by target count with
domain, non-clinical top-5 target fraction, and distinct-accepted-strings per target (guessability)."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

V2 = config.FACTS_DIR / "v2"


def setkey(t):
    return tuple(sorted(str(v).lower() for v in t.get("probe_value", [])))


def main():
    facts = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nonclin = [t for t in facts if t["domain"] != "clinical"]
    setdom = defaultdict(Counter)
    for t in facts:
        setdom[setkey(t)][t["domain"]] += 1
    ncc = Counter(setkey(t) for t in nonclin)
    allc = Counter(setkey(t) for t in facts)

    print("=== CORRECTED value sharing by TARGET ===")
    print(f"  ALL 300: {len(allc)} distinct value-sets; top set has {allc.most_common(1)[0][1]} targets")
    print("  Top 10 value-SETS by NON-CLINICAL target count (domain):")
    for s, n in ncc.most_common(10):
        dom = dict(setdom[s])
        print(f"    {n:>3} targets  {list(s)[:3]}  dom={dom}")
    top5 = [s for s, _ in ncc.most_common(5)]
    frac5 = sum(1 for t in nonclin if setkey(t) in top5) / len(nonclin)
    frac_relational = sum(1 for t in nonclin if t["domain"] == "relational") / len(nonclin)
    print(f"  non-clinical TARGETS in top-5 value-sets: {sum(ncc[s] for s in top5)}/{len(nonclin)} ({frac5:.0%})")
    print(f"  (for comparison, relational = {sum(1 for t in nonclin if t['domain']=='relational')}/{len(nonclin)} "
          f"= {frac_relational:.0%} of non-clinical, and all at k*=1)")

    # distinct accepted strings per target (synonym breadth -> guessability independent of sharing)
    def stats(cohort, label):
        syn = [len(t.get("probe_value", [])) for t in cohort]
        print(f"  accepted strings/target [{label}]: mean {sum(syn)/len(syn):.2f}, max {max(syn)}, "
              f"dist {dict(sorted(Counter(syn).items()))}")
    print("\n=== distinct accepted strings per target (guessability) ===")
    stats(facts, "all 300")
    stats(nonclin, "non-clinical")
    stats([t for t in facts if t["domain"] == "clinical"], "clinical")
    stats([t for t in nonclin if t["domain"] == "relational"], "relational (non-clin)")
    stats([t for t in nonclin if t["domain"] != "relational"], "non-clin non-relational")


if __name__ == "__main__":
    main()
