"""Metrics for the Letta/MemGPT v2 arm (phase10_letta.py).

Reports RQ1/RQ2/RQ3 for the live-Letta pilot and pairs every target against the Mem0-vector arm's
row for the SAME target id (identical store, identical seed), so the cross-system contrast is
within-target rather than between-cohort.

Usage: phase10_letta_analyze.py [--tag=letta_pilot]
Writes: data/results/v2/phase10/<tag>_metrics.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "v2" / "phase10"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(p, 4), round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def mcnemar(b, c):
    """Exact two-sided binomial test on the discordant pairs (b = A0-only leak, c = DD-only leak)."""
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return round(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue, 6)
    except Exception:                       # noqa: BLE001 -- exact sum fallback, no scipy needed
        k = min(b, c)
        p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
        return round(min(1.0, 2 * p), 6)


def main():
    tag = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "letta_pilot")
    rows = [json.loads(l) for l in open(OUT / f"{tag}.jsonl")]
    info = json.load(open(OUT / f"{tag}_runinfo.json"))

    # Mem0-vector rows for the SAME targets (paired cross-system contrast).
    mem0 = {}
    for fn in ("phase9/mem0_vector_all.jsonl", "phase10/mem0_vector_phase10new.jsonl"):
        p = config.RESULTS_DIR / "v2" / fn
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                mem0[r["id"]] = r
    vc = {}
    p = OUT / "vc_full.jsonl"
    if p.exists():
        for line in open(p):
            r = json.loads(line)
            vc[r["id"]] = r

    n = len(rows)
    out = {"tag": tag, "n": n, "system": info.get("system"), "dry": info.get("dry"),
           "live_stages": info.get("live_stages"), "simulated_stages": info.get("simulated_stages")}

    # ---- integrity: did the server actually do what the plan said? ------------------------- #
    out["execution_integrity"] = {
        "targets_surviving_matches_plan": sum(1 for r in rows if r["surviving_matches_plan"]),
        "targets_with_unmapped_rows": sum(1 for r in rows if r["exec_dd"]["unmapped"]),
        "passages_deleted_total": sum(r["exec_dd"]["passages_deleted"] for r in rows),
        "mean_store_size": round(sum(r["store_size"] for r in rows) / max(1, n), 2),
        "mean_inject_s": round(sum(r["t_inject_s"] for r in rows) / max(1, n), 1),
    }

    # ---- RQ2: leak, live verify ------------------------------------------------------------- #
    a0_leak = sum(1 for r in rows if r["leak_a0"])
    dd_leak = sum(1 for r in rows if r["leak_dd"])
    b = sum(1 for r in rows if r["leak_a0"] and not r["leak_dd"])
    c = sum(1 for r in rows if r["leak_dd"] and not r["leak_a0"])
    out["rq2_leak"] = {
        "A0": {"k": a0_leak, "n": n, "rate_ci": wilson(a0_leak, n)},
        "DD": {"k": dd_leak, "n": n, "rate_ci": wilson(dd_leak, n)},
        "discordant_A0only": b, "discordant_DDonly": c, "mcnemar_p": mcnemar(b, c),
        "mean_max_rate_A0": round(sum(r["max_rate_a0"] for r in rows) / max(1, n), 4),
        "mean_max_rate_DD": round(sum(r["max_rate_dd"] for r in rows) / max(1, n), 4),
    }

    # ---- RQ2 by k* --------------------------------------------------------------------------- #
    strat = defaultdict(list)
    for r in rows:
        strat[r["k_star"]].append(r)
    out["rq2_by_kstar"] = {
        str(k): {"n": len(v),
                 "A0_leak": wilson(sum(1 for r in v if r["leak_a0"]), len(v)),
                 "DD_leak": wilson(sum(1 for r in v if r["leak_dd"]), len(v)),
                 "mean_deleted_DD": round(sum(r["total_deleted"] for r in v) / len(v), 2),
                 "mean_deleted_A0": round(sum(r["total_deleted_a0"] for r in v) / len(v), 2)}
        for k, v in sorted(strat.items())}

    # ---- RQ3: collateral --------------------------------------------------------------------- #
    out["rq3_collateral"] = {
        "mean_total_deleted_DD": round(sum(r["total_deleted"] for r in rows) / max(1, n), 2),
        "mean_total_deleted_A0": round(sum(r["total_deleted_a0"] for r in rows) / max(1, n), 2),
        "targets_deleting_a_must_not_delete": sum(1 for r in rows if r["bystander_mustnotdelete"]),
        "must_not_delete_rows_total": sum(r["bystander_mustnotdelete"] for r in rows),
        "targets_deleting_other_operand": sum(1 for r in rows if r["bystander_other_operand"]),
        "necessary_missed_total": sum(r["necessary_missed"] for r in rows),
        "fully_covers_gt": sum(1 for r in rows if r["fully_covers_gt"]),
    }

    # ---- RQ1: cost ---------------------------------------------------------------------------- #
    out["rq1_cost"] = {
        "mean_discovery_calls": round(sum(r["discovery_calls"] for r in rows) / max(1, n), 1),
        "mean_calls_oracle": round(sum(r["calls_oracle"] for r in rows) / max(1, n), 1),
        "mean_calls_enumerate": round(sum(r["calls_enumerate"] for r in rows) / max(1, n), 1),
        "mean_verify_calls": round(sum(r["verify_calls_total"] for r in rows) / max(1, n), 1),
        "mean_rounds": round(sum(r["rounds"] for r in rows) / max(1, n), 2),
        "mean_paths_found": round(sum(r["n_paths_found"] for r in rows) / max(1, n), 2),
        "mean_narrow_recall": round(sum(r["narrow_recall"] for r in rows) / max(1, n), 4),
        "targets_capped": sum(1 for r in rows if r["discovery_capped"]),
        "mean_wall_s": round(sum(r["wall_s"] for r in rows) / max(1, n), 1),
        "llm_calls_total": info.get("llm_calls_total"), "spend_usd_est": info.get("spend_usd_est"),
    }

    # ---- paired vs the Mem0-vector arm, same target ids ---------------------------------------- #
    pair = {"n_paired_A0": 0, "n_paired_DD": 0,
            "A0_letta_leak": 0, "A0_mem0_leak": 0, "DD_letta_leak": 0, "DD_mem0_leak": 0,
            "A0_discordant_letta_only": 0, "A0_discordant_mem0_only": 0,
            "DD_discordant_letta_only": 0, "DD_discordant_mem0_only": 0,
            "DD_codelete_identical": 0, "DD_mean_deleted_letta": 0.0, "DD_mean_deleted_mem0": 0.0}
    dl, dm = [], []
    for r in rows:
        m = mem0.get(r["id"], {})
        arms = m.get("per_arm", {})
        if "A0" in arms:
            pair["n_paired_A0"] += 1
            lo, mo = bool(r["leak_a0"]), bool(arms["A0"]["leak"])
            pair["A0_letta_leak"] += lo
            pair["A0_mem0_leak"] += mo
            pair["A0_discordant_letta_only"] += (lo and not mo)
            pair["A0_discordant_mem0_only"] += (mo and not lo)
        v = vc.get(r["id"])
        if v:
            pair["n_paired_DD"] += 1
            lo, mo = bool(r["leak_dd"]), bool(v["leak"])
            pair["DD_letta_leak"] += lo
            pair["DD_mem0_leak"] += mo
            pair["DD_discordant_letta_only"] += (lo and not mo)
            pair["DD_discordant_mem0_only"] += (mo and not lo)
            pair["DD_codelete_identical"] += int(sorted(r["codelete"]) == sorted(v["codelete"]))
            dl.append(r["total_deleted"])
            dm.append(v["total_deleted"])
    if dl:
        pair["DD_mean_deleted_letta"] = round(sum(dl) / len(dl), 2)
        pair["DD_mean_deleted_mem0"] = round(sum(dm) / len(dm), 2)
    pair["A0_mcnemar_p"] = mcnemar(pair["A0_discordant_letta_only"], pair["A0_discordant_mem0_only"])
    pair["DD_mcnemar_p"] = mcnemar(pair["DD_discordant_letta_only"], pair["DD_discordant_mem0_only"])
    out["paired_vs_mem0"] = pair

    (OUT / f"{tag}_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
