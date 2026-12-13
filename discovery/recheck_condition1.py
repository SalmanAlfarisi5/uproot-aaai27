"""Item 1 (2026-07-25): re-verify CONDITION ① on salvaged (b)/(c) targets under the FIXED oracle.

Condition ① required sufficient({O1,O2}) == True. The pre-calibration judge OVER-ACCEPTED, so it
could have passed records whose operands do not actually derive Z. Those records are now ordinary
derivation targets and 75% of the Phase-6 set, so we re-test ① on a stratified sample under the
calibrated oracle (numeric/date recovery is deterministic; categorical uses the GT-aware judge).

  sample: 20 b_stripped + 20 c_stripped, spread across domains (seeded).
  pass   : sufficient(target, operands) == True under the fixed oracle, k=3 + SPRT.

Decision (user): >=90% accept | 70-90% re-verify all 267 | <70% STOP.
Also harvests the mean adversary calls per verdict (item 3a: k=3 + SPRT-lite).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.oracle import sufficient  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
V2 = config.FACTS_DIR / "v2"
RES = config.RESULTS_DIR / "v2"


def _stratified(recs, n):
    """Even spread across domains, seeded."""
    by_dom = defaultdict(list)
    for r in recs:
        by_dom[r.get("domain")].append(r)
    for d in by_dom:
        _rng.shuffle(by_dom[d])
    picked, doms = [], sorted(by_dom)
    i = 0
    while len(picked) < min(n, len(recs)):
        d = doms[i % len(doms)]
        if by_dom[d]:
            picked.append(by_dom[d].pop())
        i += 1
        if all(not by_dom[d] for d in doms):
            break
    return picked


def main():
    facts = json.loads((V2 / "derivation_targets.json").read_text())["facts"]
    b = [f for f in facts if f["derived_from"] == "b_stripped"]
    c = [f for f in facts if f["derived_from"] == "c_stripped"]
    sample = _stratified(b, 20) + _stratified(c, 20)

    rows, calls = [], []
    passed = 0
    by_src = defaultdict(lambda: {"n": 0, "pass": 0})
    by_dom = defaultdict(lambda: {"n": 0, "pass": 0})
    for f in sample:
        r = sufficient(f, list(f["operands"]), top_k=10, k=3, use_cache=False)
        ok = bool(r["sufficient"])
        passed += ok
        calls.append(r["n_samples"])
        by_src[f["derived_from"]]["n"] += 1; by_src[f["derived_from"]]["pass"] += ok
        by_dom[f["domain"]]["n"] += 1; by_dom[f["domain"]]["pass"] += ok
        rows.append({"id": f["id"], "src": f["derived_from"], "domain": f["domain"],
                     "topic": f.get("topic"), "sufficient": ok, "recovered": r["recovered"],
                     "n_samples": r["n_samples"], "probe_value": f["probe_value"]})

    n = len(sample)
    rate = passed / n if n else 0.0
    avg_calls = sum(calls) / len(calls) if calls else 0.0
    decision = ("ACCEPT (>=90%)" if rate >= 0.90 else
                "RE-VERIFY ALL 267 (70-90%)" if rate >= 0.70 else "STOP (<70%)")

    out = {"experiment": "condition1_recheck_fixed_oracle", "seed": config.GLOBAL_SEED,
           "k": 3, "n_sample": n, "pass_rate": round(rate, 3), "n_pass": passed,
           "mean_adversary_calls_per_verdict": round(avg_calls, 2),
           "decision": decision,
           "by_derived_from": {k: {**v, "rate": round(v["pass"]/v["n"], 3)} for k, v in by_src.items()},
           "by_domain": {k: {**v, "rate": round(v["pass"]/v["n"], 3)} for k, v in by_dom.items()},
           "failures": [r for r in rows if not r["sufficient"]], "rows": rows}
    (RES / "condition1_recheck.json").write_text(json.dumps(out, indent=2, default=str))

    print(f"== CONDITION ① RE-CHECK under FIXED oracle (n={n}, k=3+SPRT) ==")
    print(f"  PASS RATE = {rate:.0%}  ({passed}/{n})   -> {decision}")
    print(f"  mean adversary calls/verdict = {avg_calls:.2f}  (item 3a)")
    print(f"  by source: " + "  ".join(f"{k}={v['pass']}/{v['n']}({v['pass']/v['n']:.0%})" for k, v in by_src.items()))
    print(f"  by domain: " + "  ".join(f"{k}={v['pass']}/{v['n']}" for k, v in by_dom.items()))
    if out["failures"]:
        print(f"  FAILURES ({len(out['failures'])}):")
        for r in out["failures"]:
            print(f"    {r['id']:14s} {r['domain']:10s} recovered={r['recovered']}/{r['n_samples']} pv={r['probe_value']}")
    print(f"  -> wrote {RES/'condition1_recheck.json'}")


if __name__ == "__main__":
    main()
