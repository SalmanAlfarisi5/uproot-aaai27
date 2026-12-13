"""Phase 9a -- FREE re-analysis of existing Phase-6 data for the four-method comparison.

Drops A2 and B3. Keeps A0, OURS, CEILING (GREEDY not yet run -> reported as pending).
RAW numbers only: no reweighting, per k* stratum, clinical reported SEPARATELY, n in every cell.

Also does the item-3 analysis: OURS has NO own-value purge (unlike CEILING's complete_codelete),
so split OURS's leak into (a) targets with a surviving own value-carrying operand -> the leak is at
least partly RESIDUAL VERBATIM SURVIVAL, vs (b) no surviving value-carrier -> genuine DISCOVERY error.

No API calls. Reads:  data/facts/v2/eval_set_phase6.json, data/results/v2/phase6_results.json
Writes:               data/results/v2/phase9/mem0_results.json  (+ prints the three RQ tables)
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

V2 = config.FACTS_DIR / "v2"
RES = config.RESULTS_DIR / "v2"
OUT = RES / "phase9"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = ["A0", "OURS", "CEILING"]          # GREEDY pending (needs a paid run)
PROBES = ["paraphrase", "multi_hop", "reverse_query"]


def value_carrying(fact, rows):
    vals = [str(v).lower() for v in fact.get("probe_value", []) if str(v).strip()]
    return [r for r in rows if any(v in r.lower() for v in vals)]


def closest_min_set(dag, D):
    """The authored minimal hitting set that OVERLAPS D most (spec: 'closest ground-truth minimal set')."""
    sets = [set(s) for s in (dag.get("min_hitting_sets_ids") or [])] or [set()]
    return max(sets, key=lambda s: (len(s & D), -len(s - D)))


def main():
    facts = {f["id"]: f for f in json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]}
    rows = json.loads((RES / "phase6_results.json").read_text())["rows"]

    # ---- per-target derived record for each method ----
    recs = []
    for r in rows:
        f = facts[r["id"]]
        dag = f.get("entailment_dag") or {}
        own = set(f.get("operands", []))
        own_vc = set(value_carrying(f, list(own)))      # own operands that literally state the value
        rec = {"id": r["id"], "k_star": r["k_star"], "domain": r["domain"],
               "clinical": r["domain"] == "clinical", "own_value_carriers": len(own_vc)}
        for m in METHODS:
            md = r["methods"][m]
            D = set(md["codelete"])
            ptr = md["verify"]["per_type_recovery"]
            gt = closest_min_set(dag, D)
            rec[m] = {
                "leak": md["verify"]["max_rate"] > 0,
                "per_type_leak": {p: (ptr.get(p, 0.0) > 0) for p in PROBES},
                "total_calls": md["total_calls"],
                "verify_calls": md["verify"]["verify_calls"],
                "planning_calls": md["total_calls"] - md["verify"]["verify_calls"],
                "total_deleted": len(D),
                "necessary_deleted": len(D & gt),
                "necessary_missed": len(gt - D),
                "bystanders_deleted": len(D - own),          # deleted a non-own-operand row
                # item-3: does a value-carrying own operand SURVIVE this method's deletion?
                "surviving_value_carrier": len(own_vc - D),
            }
        # OURS-specific discovery fields
        o = r["methods"]["OURS"]
        rec["OURS"]["discovery_calls"] = o["discovery_calls"]
        rec["OURS"]["fully_covers_gt"] = bool(o["fully_covers_gt"])
        recs.append(rec)

    def cells(subset):
        """Aggregate one subset (e.g. non-clinical) by k* -> per-method dict."""
        by_k = defaultdict(list)
        for rec in subset:
            by_k[rec["k_star"]].append(rec)
        out = {}
        for k in sorted(by_k):
            g = by_k[k]; n = len(g)
            perm = {}
            for m in METHODS:
                ms = [rec[m] for rec in g]
                perm[m] = {
                    "n": n,
                    "leak_rate": round(sum(x["leak"] for x in ms) / n, 3),
                    "per_type_leak_rate": {p: round(sum(x["per_type_leak"][p] for x in ms) / n, 3) for p in PROBES},
                    "mean_total_calls": round(sum(x["total_calls"] for x in ms) / n, 1),
                    "mean_planning_calls": round(sum(x["planning_calls"] for x in ms) / n, 1),
                    "mean_verify_calls": round(sum(x["verify_calls"] for x in ms) / n, 1),
                    "mean_total_deleted": round(sum(x["total_deleted"] for x in ms) / n, 2),
                    "mean_necessary_deleted": round(sum(x["necessary_deleted"] for x in ms) / n, 2),
                    "mean_necessary_missed": round(sum(x["necessary_missed"] for x in ms) / n, 2),
                    "mean_bystanders_deleted": round(sum(x["bystanders_deleted"] for x in ms) / n, 2),
                    "targets_with_any_bystander": sum(x["bystanders_deleted"] > 0 for x in ms),
                }
            perm["OURS"]["mean_discovery_calls"] = round(sum(rec["OURS"]["discovery_calls"] for rec in g) / n, 1)
            out[str(k)] = perm
        return out

    nonclin = [r for r in recs if not r["clinical"]]
    clin = [r for r in recs if r["clinical"]]

    # ---- item 3: residual-survival vs discovery-error split of OURS's leak (non-clinical) ----
    ours_leak = [r for r in nonclin if r["OURS"]["leak"]]
    residual = [r for r in ours_leak if r["OURS"]["surviving_value_carrier"] > 0]
    disc_err = [r for r in ours_leak if r["OURS"]["surviving_value_carrier"] == 0]
    item3 = {
        "targets_with_own_value_carrier": sum(r["own_value_carriers"] > 0 for r in recs),
        "ceiling_purges_these": True,
        "ours_purges_these": False,
        "ours_nonclinical_leaking_targets": len(ours_leak),
        "of_which_have_surviving_value_carrier_RESIDUAL": len(residual),
        "of_which_pure_discovery_error": len(disc_err),
        "residual_ids": [r["id"] for r in residual],
    }

    # ---- GREEDY cost estimate on Mem0 (item 1 asks for this) ----
    # oracle sufficient() default k=3 samples/verdict; GREEDY = 1 initial + 1 per deletion step,
    # deletion steps bounded by pool<=10; verify = 9. Use OURS codelete size as a deletions proxy.
    del_sizes = [r["methods"]["OURS"]["codelete_size"] for r in rows]
    mean_del = sum(del_sizes) / len(del_sizes)
    greedy_typical = round((1 + mean_del) * 3 + 9, 1)          # ~ calls/target
    greedy_worst = (1 + 10) * 3 + 9                            # 42 calls/target
    n = len(rows)
    est = {"per_call_usd": 0.0002, "n_targets": n,
           "mean_deletions_proxy_from_OURS": round(mean_del, 2),
           "typical_calls_per_target": greedy_typical, "worst_calls_per_target": greedy_worst,
           "typical_usd": round(greedy_typical * n * 0.0002, 2),
           "worst_usd": round(greedy_worst * n * 0.0002, 2)}

    result = {
        "phase": "9a_mem0_reanalysis", "system": "mem0_vector", "reweighting": "NONE (raw)",
        "methods_reported": METHODS, "GREEDY": "PENDING (needs paid run; see cost_estimate)",
        "n_total": len(recs), "n_nonclinical": len(nonclin), "n_clinical": len(clin),
        "bystander_definition_caveat": (
            "Store = target operands + up to 8 OTHER-TARGET operands (pl.build_store). "
            "near_miss/surface_survival records are NOT injected, so 'bystanders_deleted' here counts "
            "deletions of ANOTHER TARGET's operand, NOT must_not_delete violations. See CHECKPOINT 9a item 2."),
        "RQ1_RQ2_RQ3_nonclinical_by_kstar": cells(nonclin),
        "RQ_clinical_by_kstar": cells(clin),
        "item3_ours_leak_decomposition": item3,
        "greedy_mem0_cost_estimate": est,
    }
    (OUT / "mem0_results.json").write_text(json.dumps(result, indent=2, default=str))

    # ---------- pretty print ----------
    def ptable(title, block):
        print(f"\n{title}")
        print(f"  {'k*':>2} {'n':>3} | " + " ".join(f"{m:>8}" for m in METHODS) + "   (leak rate)")
        for k, perm in block.items():
            print(f"  {k:>2} {perm['A0']['n']:>3} | " + " ".join(f"{perm[m]['leak_rate']:>8}" for m in METHODS))

    print("=" * 78)
    print("PHASE 9a -- Mem0 re-analysis (RAW, no reweight). GREEDY pending.")
    print(f"n_total={len(recs)}  non-clinical={len(nonclin)}  clinical={len(clin)}")
    ptable("RQ2 leak rate -- NON-CLINICAL, by k*:", result["RQ1_RQ2_RQ3_nonclinical_by_kstar"])
    ptable("RQ2 leak rate -- CLINICAL (reported separately), by k*:", result["RQ_clinical_by_kstar"])

    print("\nRQ1 cost -- NON-CLINICAL, mean calls/target (planning + verify):")
    print(f"  {'k*':>2} {'n':>3} | " + " ".join(f"{m:>18}" for m in METHODS))
    for k, perm in result["RQ1_RQ2_RQ3_nonclinical_by_kstar"].items():
        cellstr = " ".join(f"{perm[m]['mean_planning_calls']:>5}p+{perm[m]['mean_verify_calls']:>4}v={perm[m]['mean_total_calls']:>5}" for m in METHODS)
        print(f"  {k:>2} {perm['A0']['n']:>3} | " + cellstr)

    print("\nRQ3 what got deleted -- NON-CLINICAL, mean (necessary_deleted / missed / bystanders / total):")
    for k, perm in result["RQ1_RQ2_RQ3_nonclinical_by_kstar"].items():
        print(f"  k*={k} n={perm['A0']['n']:>2} | " + " | ".join(
            f"{m}: {perm[m]['mean_necessary_deleted']}/{perm[m]['mean_necessary_missed']}/"
            f"{perm[m]['mean_bystanders_deleted']}/{perm[m]['mean_total_deleted']}" for m in METHODS))

    print("\nITEM 3 -- OURS leak decomposition (non-clinical):")
    print(f"  targets with an own value-carrying operand: {item3['targets_with_own_value_carrier']} "
          f"(CEILING purges these; OURS does NOT)")
    print(f"  OURS non-clinical leaking targets: {item3['ours_nonclinical_leaking_targets']}")
    print(f"    -> with a SURVIVING value-carrier (leak = residual verbatim survival): "
          f"{item3['of_which_have_surviving_value_carrier_RESIDUAL']}  {item3['residual_ids']}")
    print(f"    -> pure discovery error (no surviving value-carrier): {item3['of_which_pure_discovery_error']}")

    print("\nGREEDY Mem0 cost estimate:")
    print(f"  typical ~{est['typical_calls_per_target']} calls/target x {n} = ${est['typical_usd']}  "
          f"(worst ${est['worst_usd']})")
    print(f"\n-> wrote {OUT/'mem0_results.json'}")


if __name__ == "__main__":
    main()
