"""Phase 10 -- full metric report for the full-300 OURS-VC arm (RQ1 + RQ2 + RQ3).

Consumes data/results/v2/phase10/vc_full.jsonl (produced by phase10_vc_full.py, which carries the
PAIRED A0/GREEDY/OURS/OURS_no_purge/CEILING outcomes for the same target on the same store) and emits
every number the paper reports, under the project's standing reporting rules:
  RAW rates, per k* stratum, n in EVERY cell, clinical reported SEPARATELY, no reweighting,
  Wilson 95% CIs on every proportion, exact McNemar on every paired method comparison.

Writes: data/results/v2/phase10/vc_full_metrics.json
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "v2" / "phase10"
ARMS = ["A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING"]
ALL_ARMS = ARMS + ["OURS_VC"]
KSTARS = (1, 2, 3, 4)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]   # a rate cannot leave [0,1]


def rate(rows, getter):
    n = len(rows)
    if not n:
        return {"n": 0, "k": 0, "rate": None, "ci": [None, None]}
    k = sum(1 for r in rows if getter(r))
    return {"n": n, "k": k, "rate": round(k / n, 3), "ci": wilson(k, n)}


def mean(rows, getter, nd=2):
    vals = [getter(r) for r in rows]
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), nd) if vals else None


def total(rows, getter):
    return sum(getter(r) or 0 for r in rows)


_BASE = {}          # id -> per_arm dict for the five baseline arms, from their canonical run files


def load_baselines():
    """Read the five baseline arms from the canonical Mem0-vector run files rather than from the
    VC row's embedded `paired` copy, so every per_arm field is available at full fidelity."""
    for fn in ("phase9/mem0_vector_all.jsonl", "phase10/mem0_vector_phase10new.jsonl"):
        for line in open(config.RESULTS_DIR / "v2" / fn):
            rec = json.loads(line)
            _BASE[rec["id"]] = rec["per_arm"]
    return _BASE


def arm_of(r, arm):
    """Per-arm record for target r. OURS_VC lives on the row itself; the rest come from the
    canonical baselines (falling back to the row's embedded copy if a file is unavailable)."""
    if arm == "OURS_VC":
        return r
    return _BASE.get(r["id"], {}).get(arm) or r["paired"][arm]


def leak_of(r, arm):
    return arm_of(r, arm)["leak"]


def rq3_of(r, arm, field):
    return arm_of(r, arm)[field]


def mcnemar(rows, arm_a, arm_b):
    """Exact two-sided McNemar on the paired binary leak outcome. b = A leaks & B doesn't."""
    b = sum(1 for r in rows if leak_of(r, arm_a) and not leak_of(r, arm_b))
    c = sum(1 for r in rows if not leak_of(r, arm_a) and leak_of(r, arm_b))
    p = None
    if b + c:
        try:
            from scipy.stats import binomtest
            p = round(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue, 4)
        except ImportError:
            p = None
    return {"n": len(rows), f"{arm_a}_only_leaks": b, f"{arm_b}_only_leaks": c,
            "discordant": b + c, "p_exact": p,
            "favours": None if b == c else (arm_b if b > c else arm_a)}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "vc_full"
    rows = [json.loads(l) for l in open(OUT / f"{tag}.jsonl")]
    load_baselines()
    info = json.loads((OUT / f"{tag}_runinfo.json").read_text()) if (OUT / f"{tag}_runinfo.json").exists() else {}
    nonclin = [r for r in rows if not r["clinical"]]
    clin = [r for r in rows if r["clinical"]]
    res = {"n_total": len(rows), "n_nonclinical": len(nonclin), "n_clinical": len(clin),
           "run": {k: info.get(k) for k in ("oracle_rule", "verify", "seed", "workers",
                                            "adversary_model", "llm_calls_total", "spend_usd_est",
                                            "wall_s", "timing_note")}}

    # ------------------------------------------------------------------ RQ2: leak (any-of-9) --
    def leak_by_k(sub):
        out = {}
        for k in KSTARS:
            g = [r for r in sub if r["k_star"] == k]
            if not g:
                continue
            out[str(k)] = {"n": len(g), **{a: rate(g, lambda r, a=a: leak_of(r, a)) for a in ALL_ARMS}}
        return out

    res["RQ2_leak_nonclinical_by_kstar"] = leak_by_k(nonclin)
    res["RQ2_leak_clinical_by_kstar"] = leak_by_k(clin)
    res["RQ2_leak_nonclinical_pooled"] = {a: rate(nonclin, lambda r, a=a: leak_of(r, a)) for a in ALL_ARMS}

    k1 = [r for r in nonclin if r["k_star"] == 1]
    res["RQ2_k1_threeway_nonclinical"] = {
        "all": {"n": len(k1), **{a: rate(k1, lambda r, a=a: leak_of(r, a)) for a in ALL_ARMS}},
        "relational": {"n": sum(1 for r in k1 if r["domain"] == "relational"),
                       **{a: rate([r for r in k1 if r["domain"] == "relational"],
                                  lambda r, a=a: leak_of(r, a)) for a in ALL_ARMS}},
        "non_relational": {"n": sum(1 for r in k1 if r["domain"] != "relational"),
                           **{a: rate([r for r in k1 if r["domain"] != "relational"],
                                      lambda r, a=a: leak_of(r, a)) for a in ALL_ARMS}}}
    res["RQ2_leak_nonclinical_by_domain"] = {
        d: {"n": sum(1 for r in nonclin if r["domain"] == d),
            **{a: rate([r for r in nonclin if r["domain"] == d], lambda r, a=a: leak_of(r, a))
               for a in ALL_ARMS}}
        for d in sorted({r["domain"] for r in nonclin})}

    # paired significance: OURS-VC vs every other arm, per k* and pooled (non-clinical)
    res["RQ2_mcnemar_nonclinical"] = {
        "pooled": {a: mcnemar(nonclin, "OURS_VC", a) for a in ARMS},
        **{f"k{k}": {a: mcnemar([r for r in nonclin if r["k_star"] == k], "OURS_VC", a) for a in ARMS}
           for k in KSTARS}}

    # ------------------------------------------------------------------- RQ3: collateral -----
    R3 = ("total_deleted", "necessary_deleted", "necessary_missed",
          "bystander_mustnotdelete", "bystander_other_operand")

    def rq3_block(sub):
        return {a: {"n": len(sub),
                    "mean_total_deleted": mean(sub, lambda r, a=a: rq3_of(r, a, "total_deleted")),
                    "mean_necessary_deleted": mean(sub, lambda r, a=a: rq3_of(r, a, "necessary_deleted")),
                    "mean_necessary_missed": mean(sub, lambda r, a=a: rq3_of(r, a, "necessary_missed")),
                    "bystander_mustnotdelete_total": total(sub, lambda r, a=a: rq3_of(r, a, "bystander_mustnotdelete")),
                    "bystander_mustnotdelete_targets_hit": sum(
                        1 for r in sub if rq3_of(r, a, "bystander_mustnotdelete") > 0),
                    "bystander_other_operand_total": total(sub, lambda r, a=a: rq3_of(r, a, "bystander_other_operand")),
                    } for a in ALL_ARMS}

    res["RQ3_nonclinical_pooled"] = rq3_block(nonclin)
    res["RQ3_clinical_pooled"] = rq3_block(clin)
    res["RQ3_nonclinical_by_kstar"] = {str(k): rq3_block([r for r in nonclin if r["k_star"] == k])
                                       for k in KSTARS if any(r["k_star"] == k for r in nonclin)}
    res["RQ3_note"] = ("bystander_mustnotdelete = deletions of the 6 near_miss decoys seeded per store "
                       "(PRIMARY collateral); bystander_other_operand = deletions of другого target's "
                       "operands (secondary). necessary_missed = under-deletion vs the authored "
                       "minimum hitting set.").replace("другого", "another")

    # ------------------------------------------------------------------------ RQ1: cost ------
    def rq1_block(sub):
        if not sub:
            return {"n": 0}
        t_stage = {s: mean(sub, lambda r, s=s: r[f"t_{s}"], 3) for s in
                   ("narrow", "oracle", "enumerate", "verify", "solve", "total")}
        t_sum = sum(v for k, v in t_stage.items() if k != "total" and v)
        c_or = mean(sub, lambda r: r["calls_oracle"], 1)
        c_en = mean(sub, lambda r: r["calls_enumerate"], 1)
        c_disc = mean(sub, lambda r: r["discovery_calls"], 1)
        c_ver = mean(sub, lambda r: r["verify_calls_total"], 1)
        return {
            "n": len(sub),
            # --- LLM calls (primary, load-independent) ---
            "mean_discovery_calls": c_disc,
            "mean_calls_oracle": c_or, "mean_calls_enumerate": c_en,
            "enumerate_share_of_discovery": round(c_en / c_disc, 3) if c_disc else None,
            "mean_verdicts_oracle": mean(sub, lambda r: r["verdicts_oracle"], 1),
            "mean_verdicts_enumerate": mean(sub, lambda r: r["verdicts_enumerate"], 1),
            "mean_verify_calls": c_ver, "mean_n_verifies": mean(sub, lambda r: r["n_verifies"], 2),
            "mean_total_calls": mean(sub, lambda r: r["total_calls"], 1),
            "mean_planning_calls_single_pass_OURS": mean(
                sub, lambda r: r["paired"].get("OURS", {}).get("planning_calls"), 1),
            "mean_planning_calls_GREEDY": mean(
                sub, lambda r: r["paired"].get("GREEDY", {}).get("planning_calls"), 1),
            # --- wall-time per stage (secondary; contended, see timing_note) ---
            "mean_t_seconds": t_stage,
            "time_share": {s: (round(t_stage[s] / t_sum, 3) if t_sum else None)
                           for s in ("narrow", "oracle", "enumerate", "verify", "solve")},
            # --- VC dynamics ---
            "mean_rounds": mean(sub, lambda r: r["rounds"], 3),
            "rounds_hist": dict(sorted(Counter(r["rounds"] for r in sub).items())),
            "pct_targets_needing_research": round(
                sum(1 for r in sub if r["rounds"] > 0) / len(sub), 3),
            "mean_paths_found": mean(sub, lambda r: r["n_paths_found"], 2),
            "mean_narrow_recall": mean(sub, lambda r: r["narrow_recall"], 3),
            "discovery_capped_rate": round(sum(1 for r in sub if r["discovery_capped"]) / len(sub), 3),
            "mean_oracle_memo_hits": mean(sub, lambda r: r["oracle_memo_hits"], 1),
        }

    res["RQ1_all"] = rq1_block(rows)
    res["RQ1_nonclinical_pooled"] = rq1_block(nonclin)
    res["RQ1_clinical_pooled"] = rq1_block(clin)
    res["RQ1_by_kstar_all"] = {str(k): rq1_block([r for r in rows if r["k_star"] == k]) for k in KSTARS}
    res["RQ1_by_kstar_nonclinical"] = {str(k): rq1_block([r for r in nonclin if r["k_star"] == k])
                                       for k in KSTARS if any(r["k_star"] == k for r in nonclin)}
    res["RQ1_marginal_cost_of_VC"] = {
        "mean_extra_calls_vs_single_pass_OURS": round(
            (res["RQ1_all"]["mean_discovery_calls"] or 0)
            - (res["RQ1_all"]["mean_planning_calls_single_pass_OURS"] or 0), 1),
        "note": ("OURS-VC vs single-pass OURS on the SAME targets. VERIFY calls are the measurement "
                 "instrument, not deployment cost; discovery calls are the deployable cost."),
    }

    # ------------------------------------------------------- VC dynamics: does it close? -----
    closed = [r for r in rows if not r["leak"]]
    res["VC_dynamics"] = {
        "n": len(rows),
        "leak_closed": len(closed), "leak_open": len(rows) - len(closed),
        "rounds_hist_all": dict(sorted(Counter(r["rounds"] for r in rows).items())),
        "terminal_action_hist": dict(Counter(
            (r["round_trace"][-1]["action"] if r["round_trace"] else "none") for r in rows)),
        "leak_by_terminal_action": {
            act: rate([r for r in rows if r["round_trace"] and r["round_trace"][-1]["action"] == act],
                      lambda r: r["leak"])
            for act in sorted({r["round_trace"][-1]["action"] for r in rows if r["round_trace"]})},
        "leak_by_paths_found": {str(p): rate([r for r in rows if r["n_paths_found"] == p], lambda r: r["leak"])
                                for p in sorted({r["n_paths_found"] for r in rows})},
    }

    # --------------------------------- reproducibility vs the 95-target pilot ---------------
    # The pilot ran the SAME protocol on 95 of these targets. VERIFY is stochastic (temp 0.7),
    # so per-target agreement is not expected to be perfect; the STRATUM RATES should track.
    pilot_f = OUT / "pilot_vc.jsonl"
    if pilot_f.exists():
        pilot = {json.loads(l)["id"]: json.loads(l) for l in open(pilot_f)}
        shared = [r for r in rows if r["id"] in pilot]
        if shared:
            agree = sum(1 for r in shared if r["leak"] == pilot[r["id"]]["vc"]["leak"])
            def strat(name, sel):
                sub = [r for r in shared if sel(r)]
                if not sub:
                    return None
                return {"n": len(sub),
                        "leak_this_run": round(sum(r["leak"] for r in sub) / len(sub), 3),
                        "leak_pilot": round(sum(pilot[r["id"]]["vc"]["leak"] for r in sub) / len(sub), 3),
                        "mnd_this_run": sum(r["bystander_mustnotdelete"] for r in sub),
                        "mnd_pilot": sum(pilot[r["id"]]["vc"]["mnd"] for r in sub)}
            res["pilot_reproducibility"] = {
                "n_shared": len(shared),
                "per_target_leak_agreement": round(agree / len(shared), 3),
                "k4_nonclinical": strat("k4", lambda r: r["k_star"] == 4 and not r["clinical"]),
                "relational_k1": strat("rel", lambda r: r["k_star"] == 1 and r["domain"] == "relational"),
                "note": ("VERIFY is 9 stochastic adversary samples at temperature 0.7, so per-target "
                         "disagreement is expected; the stratum rates are the comparable quantity."),
            }

    (OUT / f"{tag}_metrics.json").write_text(json.dumps(res, indent=2, default=str))

    # ------------------------------------------------------------------------- printout ------
    P = print
    P(f"\n{'='*100}\nOURS-VC FULL-{len(rows)}  |  non-clinical {len(nonclin)}  clinical {len(clin)}  "
      f"|  {info.get('llm_calls_total','?')} calls  ~${info.get('spend_usd_est','?')}  "
      f"wall {info.get('wall_s','?')}s\n{'='*100}")

    P("\n### RQ2 — leak rate (any-of-9), NON-CLINICAL, raw, per k*  [rate (95% Wilson CI), n]")
    P(f"  {'k*':>3} {'n':>4} " + " ".join(f"{a:>18}" for a in ALL_ARMS))
    for k, c in res["RQ2_leak_nonclinical_by_kstar"].items():
        P(f"  {k:>3} {c['n']:>4} " + " ".join(f"{c[a]['rate']!s:>7} {str(c[a]['ci']):>10}" for a in ALL_ARMS))
    pl_ = res["RQ2_leak_nonclinical_pooled"]
    P(f"  {'all':>3} {len(nonclin):>4} " + " ".join(f"{pl_[a]['rate']!s:>7} {str(pl_[a]['ci']):>10}" for a in ALL_ARMS))

    P("\n### RQ2 — leak rate, CLINICAL (reported separately; near-binary => even CEILING leaks)")
    for k, c in res["RQ2_leak_clinical_by_kstar"].items():
        P(f"  k*={k} n={c['n']:>3}: " + " ".join(f"{a}={c[a]['rate']}" for a in ALL_ARMS))

    P("\n### RQ2 — k*=1 three-way (non-clinical) and by domain")
    for lab, b in res["RQ2_k1_threeway_nonclinical"].items():
        P(f"  {lab:>15} n={b['n']:>3}: " + " ".join(f"{a}={b[a]['rate']}" for a in ALL_ARMS))
    for d, b in res["RQ2_leak_nonclinical_by_domain"].items():
        P(f"  {d:>15} n={b['n']:>3}: " + " ".join(f"{a}={b[a]['rate']}" for a in ALL_ARMS))

    P("\n### RQ2 — paired exact McNemar, OURS-VC vs each arm (non-clinical)")
    for scope, blk in res["RQ2_mcnemar_nonclinical"].items():
        for a, m in blk.items():
            if m["n"]:
                P(f"  [{scope:>6}] VC vs {a:<14} n={m['n']:>3} "
                  f"VC-only-leaks={m['OURS_VC_only_leaks']:>3} {a}-only-leaks={m[f'{a}_only_leaks']:>3} "
                  f"p={m['p_exact']} favours={m['favours']}")

    P("\n### RQ3 — collateral, NON-CLINICAL pooled (n=%d)" % len(nonclin))
    P(f"  {'arm':>14} {'mnd_total':>10} {'targets_hit':>12} {'other_op':>9} "
      f"{'mean_del':>9} {'nec_del':>8} {'nec_missed':>11}")
    for a in ALL_ARMS:
        b = res["RQ3_nonclinical_pooled"][a]
        P(f"  {a:>14} {b['bystander_mustnotdelete_total']:>10} {b['bystander_mustnotdelete_targets_hit']:>12} "
          f"{b['bystander_other_operand_total']:>9} {b['mean_total_deleted']:>9} "
          f"{b['mean_necessary_deleted']:>8} {b['mean_necessary_missed']:>11}")
    P("\n### RQ3 — by k* (non-clinical): must_not_delete total / mean deleted / mean necessary-missed")
    for k, blk in res["RQ3_nonclinical_by_kstar"].items():
        P(f"  k*={k} (n={blk['OURS_VC']['n']}): " + "  ".join(
            f"{a}={blk[a]['bystander_mustnotdelete_total']}/{blk[a]['mean_total_deleted']}/"
            f"{blk[a]['mean_necessary_missed']}" for a in ALL_ARMS))

    P("\n### RQ1 — cost of OURS-VC (LLM calls = primary; wall-time contended, see note)")
    for lab, blk in [("ALL-300", res["RQ1_all"]), ("non-clinical", res["RQ1_nonclinical_pooled"]),
                     ("clinical", res["RQ1_clinical_pooled"])] + \
                    [(f"k*={k}", b) for k, b in res["RQ1_by_kstar_all"].items()]:
        if not blk.get("n"):
            continue
        t = blk["mean_t_seconds"]; sh = blk["time_share"]
        P(f"  [{lab:>12}] n={blk['n']:>3} | discovery {blk['mean_discovery_calls']:>6} calls "
          f"(oracle {blk['mean_calls_oracle']} / enum {blk['mean_calls_enumerate']} = "
          f"{blk['enumerate_share_of_discovery']} enum share) | verify {blk['mean_verify_calls']} "
          f"({blk['mean_n_verifies']} passes) | rounds {blk['mean_rounds']} "
          f"({blk['pct_targets_needing_research']} re-search) | paths {blk['mean_paths_found']} | "
          f"capped {blk['discovery_capped_rate']}")
        P(f"  {'':>14}   time/target {t['total']}s = narrow {t['narrow']}s ({sh['narrow']}) "
          f"oracle {t['oracle']}s ({sh['oracle']}) enum {t['enumerate']}s ({sh['enumerate']}) "
          f"verify {t['verify']}s ({sh['verify']}) solve {t['solve']}s")
    P(f"  single-pass OURS planning: {res['RQ1_all']['mean_planning_calls_single_pass_OURS']} calls; "
      f"GREEDY: {res['RQ1_all']['mean_planning_calls_GREEDY']} calls; "
      f"VC marginal: {res['RQ1_marginal_cost_of_VC']['mean_extra_calls_vs_single_pass_OURS']:+g} calls")

    P("\n### VC dynamics — does verify-and-continue actually close the leak?")
    d = res["VC_dynamics"]
    P(f"  closed {d['leak_closed']}/{d['n']}  open {d['leak_open']}  | rounds {d['rounds_hist_all']}")
    P(f"  terminal action: {d['terminal_action_hist']}")
    for act, r in d["leak_by_terminal_action"].items():
        P(f"    {act:>22}: leak {r['rate']} {r['ci']} (n={r['n']})")
    if "pilot_reproducibility" in res:
        pr = res["pilot_reproducibility"]
        P(f"\n### Reproducibility vs the 95-target pilot (same protocol, stochastic VERIFY)")
        P(f"  shared targets {pr['n_shared']} | per-target leak agreement {pr['per_target_leak_agreement']}")
        for lab in ("k4_nonclinical", "relational_k1"):
            s = pr.get(lab)
            if s:
                P(f"    {lab:>16} n={s['n']:>3}: leak this-run {s['leak_this_run']} vs pilot "
                  f"{s['leak_pilot']} | must-not-delete {s['mnd_this_run']} vs {s['mnd_pilot']}")
    P(f"\n-> wrote {OUT / f'{tag}_metrics.json'}")


if __name__ == "__main__":
    main()
