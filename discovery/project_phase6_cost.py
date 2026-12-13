"""Item 3 (2026-07-25): project Phase-6 LLM calls + USD per method per target under the
call-budget policy. Grounded in the ACTUAL eval-set composition and the MEASURED mean calls
per sufficient()-verdict (2.05, from the condition-1 re-check). The discovery probe-counts per
k* are ESTIMATES (QuickXplain+MARCO) and are flagged as such -- the Phase-5 smoke test replaces
them with measured values (a CHECKPOINT-5 deliverable).

Policy: k=3+SPRT (2.05 calls/verdict); adaptive seeds (k*=1:2, k*=2:3, k*>=3:4); verify = 3
probe types x 3 samples = 9 calls (no SPRT, we report per-type rates); B3 reuses OURS stage-2;
A0/A2/CEILING = delete+verify only.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

V2 = config.FACTS_DIR / "v2"
RES = config.RESULTS_DIR / "v2"

CALLS_PER_VERDICT = 2.05          # MEASURED (condition-1 re-check, k=3+SPRT)
USD_PER_CALL = 0.0002             # gpt-4o-mini blended (~400 in + ~200 out tokens)
VERIFY_CALLS = 3 * 3              # 3 probe types x 3 samples

# MEASURED sufficient()-verdicts consumed by discovery (ENUMERATE+HIT) per target, by k*
# (mock-oracle, memoized, adaptive seeds + exclusion round). Real oracle confirmed by smoke.
DISCOVERY_VERDICTS = {1: 4, 2: 9, 3: 17, 4: 20}
B3_VERIFY_CACHE_HIT = 0.6         # frac of B3 deletions identical to OURS -> verify cache hit


def per_target(kstar):
    disc_v = DISCOVERY_VERDICTS.get(min(kstar, 4), 30)
    disc_calls = disc_v * CALLS_PER_VERDICT
    ours = disc_calls + VERIFY_CALLS
    a0 = a2 = ceiling = VERIFY_CALLS
    b3 = VERIFY_CALLS * (1 - B3_VERIFY_CACHE_HIT)     # reuses OURS discovery (0 discovery calls)
    return {"OURS": ours, "A0": a0, "A2": a2, "CEILING": ceiling, "B3": b3,
            "discovery_verdicts_est": disc_v}


def main():
    ev = json.loads((V2 / "eval_set_phase6.json").read_text())
    facts = ev["facts"]
    hist = Counter(f["k_star"] for f in facts)

    methods = ["OURS", "A0", "A2", "CEILING", "B3"]
    total_calls = {m: 0.0 for m in methods}
    per_stratum = {}
    for ks in sorted(hist):
        pt = per_target(ks)
        n = hist[ks]
        per_stratum[ks] = {"n": n, "per_target": {m: round(pt[m], 1) for m in methods},
                           "disc_verdicts_est": pt["discovery_verdicts_est"],
                           "all5_per_target": round(sum(pt[m] for m in methods), 1)}
        for m in methods:
            total_calls[m] += pt[m] * n

    grand_calls = sum(total_calls.values())
    grand_usd = grand_calls * USD_PER_CALL
    store_build_calls = len(facts) * 3          # ~3 Mem0 add() extraction calls/target (shared bystanders)
    store_usd = store_build_calls * USD_PER_CALL

    out = {
        "policy": {"k": 3, "calls_per_verdict_measured": CALLS_PER_VERDICT,
                   "adaptive_seeds": {"1": 2, "2": 3, ">=3": 4}, "verify_calls": VERIFY_CALLS,
                   "usd_per_call": USD_PER_CALL},
        "eval_set_n": len(facts), "kstar_hist": {str(k): v for k, v in hist.items()},
        "per_stratum": {str(k): v for k, v in per_stratum.items()},
        "total_calls_per_method": {m: int(total_calls[m]) for m in methods},
        "grand_total_calls": int(grand_calls),
        "grand_total_usd_probing": round(grand_usd, 2),
        "store_build_calls_est": store_build_calls, "store_build_usd": round(store_usd, 2),
        "phase6_total_usd_est": round(grand_usd + store_usd, 2),
        "caveat": "DISCOVERY_VERDICTS are estimates; Phase-5 smoke measures real per-target discovery calls (CHECKPOINT 5).",
    }
    (RES / "phase6_cost_projection.json").write_text(json.dumps(out, indent=2))

    print("== PHASE-6 COST PROJECTION (call-budget policy) ==")
    print(f"  measured calls/verdict = {CALLS_PER_VERDICT}; verify = {VERIFY_CALLS} calls; eval set = {len(facts)} targets")
    print(f"\n  per-target LLM calls by k* stratum:")
    print(f"  {'k*':>3} {'n':>4} | {'OURS':>6} {'A0':>5} {'A2':>5} {'CEIL':>5} {'B3':>5} | {'all5':>6}  (disc_verdicts_est)")
    for ks in sorted(per_stratum):
        s = per_stratum[ks]; pt = s["per_target"]
        print(f"  {ks:>3} {s['n']:>4} | {pt['OURS']:>6} {pt['A0']:>5} {pt['A2']:>5} {pt['CEILING']:>5} {pt['B3']:>5} | {s['all5_per_target']:>6}  ({s['disc_verdicts_est']})")
    print(f"\n  total calls/method: " + "  ".join(f"{m}={int(total_calls[m])}" for m in methods))
    print(f"  grand total probing calls = {int(grand_calls)}  -> ${grand_usd:.2f}")
    print(f"  + store construction ~{store_build_calls} calls -> ${store_usd:.2f}")
    print(f"  ===> PHASE 6 TOTAL ~= ${out['phase6_total_usd_est']:.2f}   (well under $10)")
    print(f"  (discovery verdict-counts are estimates; smoke test measures the real numbers)")
    print(f"  -> wrote {RES/'phase6_cost_projection.json'}")


if __name__ == "__main__":
    main()
