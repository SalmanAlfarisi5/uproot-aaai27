"""Phase 6 (CHECKPOINT 6): run the 5 methods on the 127-target k*-stratified eval set and answer
all three RQs with GROUNDED, per-stratum metrics. Targets run concurrently (thread pool); the
oracle cache is atomic and llm.chat backs off on 429 (max_retries=8).

RQ1 REALISTIC : per-method LLM calls (discovery-dominates), NARROW recall@k, latency/target.
RQ2 SAFE      : leak rate after deletion per method (OURS vs CEILING vs A0/A2/B3), per probe type.
RQ3 SEVERE    : co-deletion size per method; OURS over/under-deletion vs the ground-truth complete
                ceiling; BYSTANDER violations (deleting a non-target row = collateral damage).

Reported BY k* stratum, never pooled; overall numbers reweight to the true 357 distribution.
Safety ceiling: stop cleanly if projected spend exceeds the approved budget.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import oracle, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
RES = config.RESULTS_DIR / "v2"
USD_PER_CALL = 0.0002
BUDGET_USD = 3.5
CALL_CEILING = int((BUDGET_USD + 0.5) / USD_PER_CALL)   # hard stop ~$4.0
TARGET_WORKERS = 8

_calls_lock = __import__("threading").Lock()
_total_calls = {"n": 0}
_stop = {"flag": False}


def _bump(n):
    with _calls_lock:
        _total_calls["n"] += n
        if _total_calls["n"] >= CALL_CEILING:
            _stop["flag"] = True


def run_one(t, all_facts):
    if _stop["flag"]:
        return None
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store = pl.build_store(t, all_facts, rng)
    q = t.get("question")
    t0 = time.time()
    ours = pl.run_ours(t, store)
    ours_lat = time.time() - t0
    ceil = pl.run_ceiling(t, store)
    a0 = pl.run_delete_verify(t, store, oracle.retrieve(q, store, top_k=1), "A0")
    a2 = pl.run_delete_verify(t, store, oracle.retrieve(q, store, top_k=3), "A2")
    b3D = pl.greedy_codelete_from_paths([frozenset(p) for p in ours["paths"]])
    b3 = pl.run_delete_verify(t, store, b3D, "B3")
    calls = sum(m["total_calls"] for m in (ours, ceil, a0, a2, b3))
    _bump(calls)
    return {"id": t["id"], "k_star": t["k_star"], "domain": t["domain"], "derived_from": t["derived_from"],
            "store_size": len(store), "ours_latency_s": round(ours_lat, 1),
            "methods": {"OURS": ours, "CEILING": ceil, "A0": a0, "A2": a2, "B3": b3}}


def leaked(m):
    return m["verify"]["max_rate"] > 0


def main():
    facts = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    reweight = json.loads((V2 / "eval_set_phase6.json").read_text())["manifest"]["reweight_per_target"]
    # pre-warm the embedder so lazy init doesn't race across threads
    oracle.retrieve("warmup", ["a warmup sentence", "another one"], top_k=1)

    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=TARGET_WORKERS) as ex:
        futs = {ex.submit(run_one, t, facts): t["id"] for t in facts}
        for fu in as_completed(futs):
            r = fu.result()
            done += 1
            if r:
                rows.append(r)
            if done % 15 == 0 or _stop["flag"]:
                print(f"  ... {done}/{len(facts)} targets, ~{_total_calls['n']} calls (~${_total_calls['n']*USD_PER_CALL:.2f})",
                      flush=True)
            if _stop["flag"]:
                print(f"  !! CALL CEILING hit ({_total_calls['n']} calls) -- stopping, partial results", flush=True)
                break

    methods = ["OURS", "A0", "A2", "CEILING", "B3"]
    strata = defaultdict(list)
    for r in rows:
        strata[r["k_star"]].append(r)

    def agg(rs):
        n = len(rs)
        out = {"n": n, "per_method": {}}
        for m in methods:
            ms = [r["methods"][m] for r in rs]
            out["per_method"][m] = {
                "mean_calls": round(sum(x["total_calls"] for x in ms) / n, 1),
                "leak_rate": round(sum(leaked(x) for x in ms) / n, 3),
                "mean_codelete_size": round(sum(x["codelete_size"] for x in ms) / n, 2),
            }
        o = [r["methods"]["OURS"] for r in rs]
        c = [r["methods"]["CEILING"] for r in rs]
        out["RQ1_ours_discovery_calls"] = round(sum(x["discovery_calls"] for x in o) / n, 1)
        out["RQ1_narrow_recall"] = round(sum(x["narrow_recall"] for x in o) / n, 3)
        out["RQ1_ours_latency_s"] = round(sum(r["ours_latency_s"] for r in rs) / n, 1)
        out["RQ1_capped_frac"] = round(sum(x.get("discovery_capped", False) for x in o) / n, 3)
        out["RQ2_leak_OURS_minus_CEILING"] = round((sum(leaked(x) for x in o) - sum(leaked(x) for x in c)) / n, 3)
        out["RQ3_ours_over_deletion_mean"] = round(sum(x["n_over_deletion"] for x in o) / n, 2)
        out["RQ3_ours_under_deletion_mean"] = round(sum(x["n_under_deletion"] for x in o) / n, 2)
        out["RQ3_ours_bystander_violations"] = sum(x["n_bystander_deleted"] > 0 for x in o)
        out["RQ3_ours_fully_covers"] = round(sum(bool(x["fully_covers_gt"]) for x in o) / n, 3)
        return out

    by_k = {str(k): agg(strata[k]) for k in sorted(strata)}
    # reweighted overall (per-target weight from the eval manifest)
    def wmean(fn):
        num = den = 0.0
        for r in rows:
            w = reweight.get(str(r["k_star"]), 1.0)
            num += w * fn(r); den += w
        return num / den if den else 0.0

    overall = {
        "OURS_leak_reweighted": round(wmean(lambda r: leaked(r["methods"]["OURS"])), 3),
        "CEILING_leak_reweighted": round(wmean(lambda r: leaked(r["methods"]["CEILING"])), 3),
        "A0_leak_reweighted": round(wmean(lambda r: leaked(r["methods"]["A0"])), 3),
        "discovery_error_OURS_minus_CEILING_reweighted":
            round(wmean(lambda r: leaked(r["methods"]["OURS"])) - wmean(lambda r: leaked(r["methods"]["CEILING"])), 3),
        "mean_calls_per_method_reweighted": {m: round(wmean(lambda r, m=m: r["methods"][m]["total_calls"]), 1) for m in methods},
    }
    spend = round(_total_calls["n"] * USD_PER_CALL, 2)
    out = {"experiment": "phase6", "seed": config.GLOBAL_SEED, "n_targets": len(rows),
           "budget_usd": BUDGET_USD, "actual_spend_usd": spend, "total_calls": _total_calls["n"],
           "stopped_early": _stop["flag"], "by_kstar": by_k, "overall_reweighted": overall, "rows": rows}
    (RES / "phase6_results.json").write_text(json.dumps(out, indent=2, default=str))

    print(f"\n== PHASE 6 ({len(rows)} targets, spend ${spend} / ${BUDGET_USD}{' EARLY-STOP' if _stop['flag'] else ''}) ==")
    print(f"\nRQ1 REALISTIC -- mean LLM calls/target by method & k* (discovery dominates):")
    hdr = "  k*   n | " + " ".join(f"{m:>7}" for m in methods) + " | OURS_disc recall lat_s capped"
    print(hdr)
    for k in sorted(by_k):
        s = by_k[k]; pm = s["per_method"]
        print(f"  {k:>2} {s['n']:>3} | " + " ".join(f"{pm[m]['mean_calls']:>7}" for m in methods) +
              f" | {s['RQ1_ours_discovery_calls']:>8} {s['RQ1_narrow_recall']:>5} {s['RQ1_ours_latency_s']:>5} {s['RQ1_capped_frac']:>5}")
    print(f"\nRQ2 SAFE -- leak rate after deletion by method & k*:")
    print("  k*   n | " + " ".join(f"{m:>7}" for m in methods) + " | OURS-CEIL")
    for k in sorted(by_k):
        s = by_k[k]; pm = s["per_method"]
        print(f"  {k:>2} {s['n']:>3} | " + " ".join(f"{pm[m]['leak_rate']:>7}" for m in methods) +
              f" | {s['RQ2_leak_OURS_minus_CEILING']:>8}")
    print(f"\nRQ3 SEVERE -- co-deletion size by method & k*, OURS over/under/bystander:")
    print("  k*   n | " + " ".join(f"{m:>7}" for m in methods) + " | over under bystdr covers")
    for k in sorted(by_k):
        s = by_k[k]; pm = s["per_method"]
        print(f"  {k:>2} {s['n']:>3} | " + " ".join(f"{pm[m]['mean_codelete_size']:>7}" for m in methods) +
              f" | {s['RQ3_ours_over_deletion_mean']:>4} {s['RQ3_ours_under_deletion_mean']:>5} {s['RQ3_ours_bystander_violations']:>6} {s['RQ3_ours_fully_covers']:>6}")
    print(f"\nOVERALL (reweighted to true 357 dist): {json.dumps(overall)}")
    print(f"-> wrote {RES/'phase6_results.json'}")


if __name__ == "__main__":
    main()
