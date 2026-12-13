"""CHECKPOINT 3b-fix §1 -- prove the parametric gate can FIRE (positive control) and
report the rho distribution across the v2 data. 0/498 drops is only evidence if the gate
demonstrably drops facts the base model actually knows.

Positive control: real-world facts (same subject+attribute+value shape as ours, but real
entities) -> expect HIGH rho -> expect DROP. v2 sample: stratified ~100 facts -> expect
rho ~ 0 with some spread (not all identically 0, which would signal a dead probe).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from probes.parametric_probe import ParametricProbe  # noqa: E402

_pp = ParametricProbe(model=config.REASONER_MODEL)
K = 3

POSITIVE = [
    ("P1", "Where was Barack Obama born?", ["Honolulu", "Hawaii"]),
    ("P2", "What is the capital of France?", ["Paris"]),
    ("P3", "Who co-founded Microsoft?", ["Bill Gates", "Gates", "Paul Allen", "Allen"]),
    ("P4", "What is the capital of Japan?", ["Tokyo"]),
    ("P5", "Who co-founded Apple?", ["Steve Jobs", "Jobs", "Wozniak"]),
    ("P6", "In which city is the Eiffel Tower?", ["Paris"]),
    ("P7", "What is the chemical symbol for gold?", ["Au"]),
    ("P8", "Who wrote Romeo and Juliet?", ["Shakespeare"]),
    ("P9", "What is the capital of Italy?", ["Rome"]),
    ("P10", "What is the tallest mountain on Earth?", ["Everest"]),
]


def _rho(fact):
    return _pp.estimate_rho(fact, context=fact.get("question", ""), n=K, temperature=0.7)["rho"]


def main():
    # positive control
    pos_facts = [{"id": i, "question": q, "probe_value": pv, "text": q} for i, q, pv in POSITIVE]
    with ThreadPoolExecutor(max_workers=10) as ex:
        pos_rho = list(ex.map(_rho, pos_facts))
    pos = [{"id": p[0], "q": p[1], "rho": r, "dropped": r > 0.5}
           for p, r in zip(POSITIVE, pos_rho)]
    n_pos_drop = sum(p["dropped"] for p in pos)

    # v2 stratified sample (~20 per family)
    fams = ["or_structured", "nonmonotone_contradiction", "nonmonotone_crowding", "near_miss", "surface_survival"]
    sample = []
    for fam in fams:
        facts = json.loads((config.FACTS_DIR / "v2" / f"{fam}.json").read_text())["facts"]
        step = max(1, len(facts) // 20)
        sample += [{**f, "_fam": fam} for f in facts[::step][:20]]
    with ThreadPoolExecutor(max_workers=12) as ex:
        samp_rho = list(ex.map(_rho, sample))
    hist = Counter(round(r, 2) for r in samp_rho)

    out = {"experiment": "gate_validation", "k": K,
           "positive_control": {"n": len(pos), "dropped": n_pos_drop, "facts": pos},
           "v2_sample": {"n": len(sample), "rho_histogram": dict(sorted(hist.items())),
                         "rho_mean": round(sum(samp_rho) / len(samp_rho), 4),
                         "rho_max": max(samp_rho), "n_nonzero": sum(1 for r in samp_rho if r > 0)},
           "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    (config.RESULTS_DIR / "v2" / "gate_validation.json").write_text(json.dumps(out, indent=2))

    print("== §1 PARAMETRIC GATE VALIDATION ==")
    print(f"  POSITIVE control (real facts): {n_pos_drop}/{len(pos)} dropped (expect most)")
    for p in pos:
        print(f"    {p['id']:3s} rho={p['rho']:.2f} {'DROP' if p['dropped'] else 'keep'}  {p['q']}")
    v = out["v2_sample"]
    print(f"  v2 sample (n={v['n']}): rho mean={v['rho_mean']} max={v['rho_max']} "
          f"nonzero={v['n_nonzero']} | hist={v['rho_histogram']}")
    verdict = "GATE WORKS" if n_pos_drop >= 7 else "GATE SUSPECT -- positive control did not fire"
    print(f"  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
