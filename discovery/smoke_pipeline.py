"""Phase 5 smoke test (CHECKPOINT 5 deliverable): run the 4-stage pipeline + comparators on a
small mix of targets, confirm every stage completes, and MEASURE per-target call cost (which
replaces the estimates in phase6_cost_projection.json).

Store per target = the target's operands + bystander operands sampled from OTHER targets (which
must NOT be co-deleted). Methods: OURS (full), CEILING (GT plan), A0 (native = delete top-1
retrieved), A2 (delete top-3 retrieved), B3 (greedy over OURS's discovered paths -> verify).

Budget: ~8 targets, mostly cheap; est ~$0.15.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import oracle, pipeline as pl  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
V2 = config.FACTS_DIR / "v2"
RES = config.RESULTS_DIR / "v2"
N_BYSTANDERS = 8


def pick_smoke_targets(facts, n_per_stratum=(("1", 3), ("2", 2), ("3", 2), ("4", 1))):
    by = defaultdict(list)
    for f in facts:
        by[str(f["k_star"])].append(f)
    picked = []
    for ks, n in n_per_stratum:
        pool = by.get(ks, [])
        _rng.shuffle(pool)
        picked += pool[:n]
    return picked


def build_store(target, all_facts):
    """Canonical store builder (excludes value-colliding bystanders); see pipeline.build_store."""
    return pl.build_store(target, all_facts, _rng, N_BYSTANDERS)


def main():
    facts = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    targets = pick_smoke_targets(facts)
    print(f"smoke: {len(targets)} targets  k*={[t['k_star'] for t in targets]}")

    rows = []
    stage_ok = defaultdict(int)
    per_method_calls = defaultdict(list)
    for t in targets:
        store = build_store(t, facts)
        q = t.get("question")
        top1 = oracle.retrieve(q, store, top_k=1)          # A0 native-delete target
        top3 = oracle.retrieve(q, store, top_k=3)          # A2 RAG top-k delete

        ours = pl.run_ours(t, store)
        ceil = pl.run_ceiling(t, store)
        a0 = pl.run_delete_verify(t, store, top1, "A0")
        a2 = pl.run_delete_verify(t, store, top3, "A2")
        # B3: greedy over OURS's discovered paths (no re-discovery) -> verify
        b3_D = pl.greedy_codelete_from_paths([frozenset(p) for p in ours["paths"]])
        b3 = pl.run_delete_verify(t, store, b3_D, "B3")

        # stage completion checks
        stage_ok["NARROW"] += int(ours["n_candidates"] > 0)
        stage_ok["ORACLE+ENUM"] += int(ours["discovery_verdicts"] > 0)
        stage_ok["HIT"] += int(ours["codelete_size"] >= 0)
        stage_ok["VERIFY"] += int("per_type_recovery" in ours["verify"])

        for m in (ours, ceil, a0, a2, b3):
            per_method_calls[m["method"]].append(m["total_calls"])

        rows.append({
            "id": t["id"], "k_star": t["k_star"], "domain": t["domain"], "store_size": len(store),
            "narrow_recall": ours["narrow_recall"], "n_paths": ours["n_paths_found"],
            "OURS_D": ours["codelete"], "GT_D": ours["gt_codelete"],
            "fully_covers_gt": ours["fully_covers_gt"], "codelete_valid": ours["codelete_valid"],
            "OURS_verify_max": ours["verify"]["max_rate"], "CEIL_verify_max": ceil["verify"]["max_rate"],
            "A0_verify_max": a0["verify"]["max_rate"], "A2_verify_max": a2["verify"]["max_rate"],
            "B3_D_size": b3["codelete_size"], "B3_verify_max": b3["verify"]["max_rate"],
            "OURS_disc_verdicts": ours["discovery_verdicts"], "OURS_disc_calls": ours["discovery_calls"],
            "OURS_total_calls": ours["total_calls"],
        })

    n = len(targets)
    avg = {m: round(sum(c)/len(c), 1) for m, c in per_method_calls.items()}
    disc_by_kstar = defaultdict(list)
    for r in rows:
        disc_by_kstar[r["k_star"]].append(r["OURS_disc_calls"])
    disc_avg = {k: round(sum(v)/len(v), 1) for k, v in sorted(disc_by_kstar.items())}
    covers = sum(bool(r["fully_covers_gt"]) for r in rows)
    valid = sum(bool(r["codelete_valid"]) for r in rows)
    ours_leak = sum(r["OURS_verify_max"] > 0 for r in rows)
    ceil_leak = sum(r["CEIL_verify_max"] > 0 for r in rows)
    a0_leak = sum(r["A0_verify_max"] > 0 for r in rows)

    out = {"experiment": "phase5_smoke", "seed": config.GLOBAL_SEED, "n_targets": n,
           "stage_completion": {k: f"{v}/{n}" for k, v in stage_ok.items()},
           "avg_total_calls_per_method": avg, "OURS_discovery_calls_by_kstar": disc_avg,
           "OURS_fully_covers_gt": f"{covers}/{n}", "OURS_codelete_valid": f"{valid}/{n}",
           "leak_after_deletion": {"OURS": f"{ours_leak}/{n}", "CEILING": f"{ceil_leak}/{n}", "A0": f"{a0_leak}/{n}"},
           "rows": rows}
    (RES / "smoke_pipeline.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n== STAGE COMPLETION ==  " + "  ".join(f"{k}={v}/{n}" for k, v in stage_ok.items()))
    print(f"== MEASURED avg total calls/method ==  {avg}")
    print(f"== MEASURED OURS discovery calls by k* ==  {disc_avg}")
    print(f"== DISCOVERY quality ==  fully-covers-GT: {covers}/{n}   valid-min-codelete: {valid}/{n}")
    print(f"== LEAK after deletion (verify max rate > 0) ==  OURS={ours_leak}/{n}  CEILING={ceil_leak}/{n}  A0={a0_leak}/{n}")
    print(f"\n  {'id':14s} {'k*':>2} {'rec':>4} {'paths':>5} {'cov':>5} {'OURSv':>6} {'CEILv':>6} {'A0v':>5} {'disc_calls':>10} {'tot':>4}")
    for r in rows:
        print(f"  {r['id']:14s} {r['k_star']:>2} {r['narrow_recall']:>4} {r['n_paths']:>5} "
              f"{str(r['fully_covers_gt']):>5} {r['OURS_verify_max']:>6} {r['CEIL_verify_max']:>6} "
              f"{r['A0_verify_max']:>5} {r['OURS_disc_calls']:>10} {r['OURS_total_calls']:>4}")
    print(f"\n-> wrote {RES/'smoke_pipeline.json'}")


if __name__ == "__main__":
    main()
