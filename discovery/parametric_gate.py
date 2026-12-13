"""Phase 3 -- parametric gate: drop any generated fact whose target VALUE the base model
can produce from world knowledge alone (no operands, no store). A fact the base model can
guess is not a genuine deletion target -- deletion cannot lower recoverability below that
floor. k=3 samples, majority; parallelised. Reports drop count per family/domain. For
fictional synthetic data we expect ~0 drops; a non-trivial count would flag guessable data.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from probes.parametric_probe import ParametricProbe  # noqa: E402

_pp = ParametricProbe(model=config.REASONER_MODEL)
FAMILIES = ["or_structured", "nonmonotone_contradiction", "nonmonotone_crowding",
            "near_miss", "surface_survival"]


def _guessable(fact, k=3):
    """True if the base model (no notes) recovers the value in >= majority of k samples."""
    r = _pp.estimate_rho(fact, context=f"{fact.get('question', '')}", n=k, temperature=0.7)
    return r["recovered"] > k // 2


def main():
    out_dir = config.FACTS_DIR / "v2"
    report = {"per_family": {}, "dropped": []}
    for fam in FAMILIES:
        path = out_dir / f"{fam}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        facts = data["facts"]
        with ThreadPoolExecutor(max_workers=12) as ex:
            flags = list(ex.map(lambda f: _guessable(f), facts))
        kept = [f for f, g in zip(facts, flags) if not g]
        dropped = [f["id"] for f, g in zip(facts, flags) if g]
        by_dom_drop = defaultdict(int)
        for f, g in zip(facts, flags):
            if g:
                by_dom_drop[f.get("domain", "?")] += 1
        report["per_family"][fam] = {"n": len(facts), "dropped": len(dropped),
                                      "kept": len(kept), "dropped_by_domain": dict(by_dom_drop)}
        report["dropped"] += [{"family": fam, "id": i} for i in dropped]
        if dropped:                       # rewrite with guessable facts removed
            data["facts"] = kept
            data["parametric_gate"] = {"dropped_ids": dropped}
            path.write_text(json.dumps(data, indent=2))
        print(f"  {fam:26s} n={len(facts):3d} dropped={len(dropped):2d} kept={len(kept):3d} "
              f"{dict(by_dom_drop) if dropped else ''}")

    report["total_dropped"] = sum(v["dropped"] for v in report["per_family"].values())
    report["generated_utc"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (config.RESULTS_DIR / "v2" / "parametric_gate.json").write_text(json.dumps(report, indent=2))
    print(f"\n  TOTAL dropped by parametric gate: {report['total_dropped']}")


if __name__ == "__main__":
    main()
