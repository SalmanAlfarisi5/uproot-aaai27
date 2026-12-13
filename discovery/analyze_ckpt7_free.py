"""CHECKPOINT 7 -- four FREE analyses (no API calls), from existing Phase-6 / item-3 data + the
ground-truth MOCK oracle.
  1. mock vs real x low vs high budget -> is high-k* failure SEARCH DIFFICULTY or ORACLE NOISE?
  2. measurement bias: leak vs post-deletion store size (methods that delete less look better)
  3. simulate an ESCALATE (A2->OURS) two-tier policy on the Pareto frontier
  4. fix the entropy criterion (report computation; adversary-accessible candidate set is the decider)
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402
from planner.entailment_dag import evaluate  # noqa: E402

RES = config.RESULTS_DIR / "v2"
ev = {f["id"]: f for f in json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]}
rw = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["manifest"]["reweight_per_target"]
p6 = json.loads((RES / "phase6_results.json").read_text())["rows"]


def leak(m):
    return m["verify"]["max_rate"] > 0


def store_for(t):
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    return pl.build_store(t, list(ev.values()), rng)


class MockSuff:
    def __init__(self, target):
        dag = target["entailment_dag"]; self.t2l = {x: l for l, x in dag["leaves"].items()}; self.f = dag["formula"]
        self.verdicts = 0; self.calls = 0; self.capped = False; self._m = {}

    def __call__(self, subset):
        k = tuple(sorted(subset))
        if k in self._m:
            return self._m[k]
        self.verdicts += 1
        v = bool(evaluate(self.f, {self.t2l[x] for x in subset if x in self.t2l}))
        self._m[k] = v
        return v


def mock_coverage(t, seeds, cap):
    store = store_for(t)
    cands, _ = pl.narrow(t, store)
    suff = MockSuff(t)
    rng = random.Random(1)
    paths = pl.enumerate_paths(cands, suff, seeds, rng, exclusion=(t.get("n_paths", 1) >= 2), max_verdicts=cap)
    D = set(pl.min_codelete_from_paths(paths))
    dag = t["entailment_dag"]; t2l = {x: l for l, x in dag["leaves"].items()}
    surv = {t2l[x] for x in dag["leaves"].values() if x not in D}
    return not evaluate(dag["formula"], surv)   # fully covers


def item1():
    it3 = json.loads((RES / "item3_generous_budget.json").read_text())
    ids = [r["id"] for r in it3["rows"]]
    tgts = [ev[i] for i in ids]
    mock_low = sum(mock_coverage(t, pl.seeds_for(t["k_star"]), 45) for t in tgts) / len(tgts)
    mock_high = sum(mock_coverage(t, 8, 10**9) for t in tgts) / len(tgts)
    real_low = it3["adaptive"]["coverage"]     # already measured
    real_high = it3["generous"]["coverage"]
    if mock_low >= 0.9:
        verdict = "ORACLE-NOISE-LIMITED (search is easy under a perfect oracle; fix = better oracle, not seeds)"
    elif mock_low <= 0.6:
        verdict = "GENUINE SEARCH DIFFICULTY (budget curve stands)"
    else:
        verdict = "BOTH (search hard AND noise; split quantified below)"
    return {"n": len(tgts), "coverage": {"mock_low": round(mock_low, 2), "mock_high": round(mock_high, 2),
            "real_low": real_low, "real_high": real_high},
            "noise_gap_low_budget": round(mock_low - real_low, 2),
            "search_gap_mock": round(1 - mock_low, 2), "verdict": verdict}


def item2():
    # leak vs post-deletion store size; mean remaining store per method per stratum
    by = defaultdict(lambda: defaultdict(list))
    pairs = defaultdict(list)   # method -> (remaining, leak)
    for r in p6:
        if r["domain"] == "clinical":
            continue
        for m in ["OURS", "A2", "A0", "CEILING"]:
            rem = r["store_size"] - r["methods"][m]["codelete_size"]
            by[m][r["k_star"]].append(rem)
            pairs[m].append((rem, int(leak(r["methods"][m]))))
    # point-biserial-ish: mean remaining for leak vs no-leak
    corr = {}
    for m, ps in pairs.items():
        leak_rem = [rem for rem, lk in ps if lk]; noleak_rem = [rem for rem, lk in ps if not lk]
        corr[m] = {"mean_remaining_when_leak": round(sum(leak_rem) / len(leak_rem), 1) if leak_rem else None,
                   "mean_remaining_when_no_leak": round(sum(noleak_rem) / len(noleak_rem), 1) if noleak_rem else None}
    mean_rem = {m: {str(k): round(sum(v) / len(v), 1) for k, v in sorted(by[m].items())} for m in by}
    return {"mean_post_deletion_store_by_method_kstar": mean_rem, "leak_vs_remaining": corr,
            "bias_direction": "more remaining facts -> more distraction -> LOWER measured leak; OURS (deletes least) gets the largest optimistic bias, so the 0.235-vs-0.109 gap to A2 is a LOWER bound on OURS's disadvantage"}


def _bystander(m, t):
    ops = set(t["operands"])
    return len(set(m["codelete"]) - ops)


def item3_escalate():
    rows = [r for r in p6 if r["domain"] != "clinical"]
    strat = defaultdict(list)
    esc = []
    for r in rows:
        t = ev[r["id"]]; a2 = r["methods"]["A2"]; ours = r["methods"]["OURS"]
        if not leak(a2):     # A2 sufficed -> keep it (cheap)
            e = {"leak": False, "calls": a2["total_calls"], "deleted": a2["codelete_size"],
                 "collateral": _bystander(a2, t), "used": "A2"}
        else:                # escalate to OURS
            e = {"leak": leak(ours), "calls": a2["total_calls"] + ours["total_calls"],
                 "deleted": ours["codelete_size"], "collateral": _bystander(ours, t), "used": "OURS"}
        e["k_star"] = r["k_star"]; esc.append(e); strat[r["k_star"]].append(e)
    def wm(fn):
        num = den = 0.0
        for e in esc:
            w = rw.get(str(e["k_star"]), 1.0); num += w * fn(e); den += w
        return round(num / den, 3)
    per_k = {str(k): {"n": len(v), "leak": round(sum(e["leak"] for e in v) / len(v), 3),
                      "mean_calls": round(sum(e["calls"] for e in v) / len(v), 1),
                      "mean_deleted": round(sum(e["deleted"] for e in v) / len(v), 2),
                      "collateral_per_target": round(sum(e["collateral"] for e in v) / len(v), 2),
                      "escalated_frac": round(sum(e["used"] == "OURS" for e in v) / len(v), 2)}
             for k, v in sorted(strat.items())}
    return {"by_kstar": per_k,
            "reweighted": {"leak": wm(lambda e: e["leak"]), "mean_calls": wm(lambda e: e["calls"]),
                           "mean_deleted": wm(lambda e: e["deleted"]), "collateral": wm(lambda e: e["collateral"])},
            "vs_OURS_reweighted_leak": 0.235, "vs_A2_reweighted_leak": 0.109,
            "caveat": "ESCALATE inherits A2's bystander collateral on targets where A2 succeeds (mostly k*=1)"}


def item4_entropy():
    allf = json.loads((config.FACTS_DIR / "v2" / "derivation_targets.json").read_text())["facts"]
    byd = defaultdict(list)
    for f in allf:
        byd[f["domain"]].append(str(f["probe_value"][0]).replace(",", "").replace("SGD", "").strip().lower())
    ent = {}
    for dom, vals in byd.items():
        n = len(vals); c = Counter(vals); H = -sum((v / n) * math.log2(v / n) for v in c.values())
        ent[dom] = {"n": n, "distinct": len(c), "entropy_bits": round(H, 2), "top5": c.most_common(5)}
    return {"computation": "Shannon entropy over the FIRST probe_value surface form (canonicalized: strip commas/SGD/space, lowercase), per domain, over all 357 derivation targets",
            "per_domain": ent,
            "relational_sanity": f"relational distinct={ent['relational']['distinct']} dist={ent['relational']['top5']} -> heavily skewed to one kinship value, hence H<1 bit; a narrow-but-real statistic, not an artifact",
            "corrected_criterion": "DROP dataset entropy as the principled exclusion criterion (relational H=0.91 < clinical 1.51 yet relational is KEPT). DECIDER = empirical CEILING floor. QUALITATIVE explanation = adversary-accessible candidate set: clinical eligibility is KNOWABLY binary (eligible/not) -> ~50% chance guess; relational values are names from an unbounded space the adversary cannot enumerate, so low dataset entropy does not help. Report entropy only as a descriptive statistic."}


def main():
    out = {"checkpoint": "7_free", "item1_search_vs_noise": item1(), "item2_measurement_bias": item2(),
           "item3_escalate_policy": item3_escalate(), "item4_entropy_criterion": item4_entropy()}
    (RES / "checkpoint7_free.json").write_text(json.dumps(out, indent=2, default=str))
    i1 = out["item1_search_vs_noise"]; i3 = out["item3_escalate_policy"]
    print("== ITEM 1: search difficulty vs oracle noise ==")
    print(f"  coverage: {i1['coverage']}  -> {i1['verdict']}")
    print(f"  (mock-low {i1['coverage']['mock_low']} vs real-low {i1['coverage']['real_low']}: noise gap {i1['noise_gap_low_budget']}; search gap {i1['search_gap_mock']})")
    print("\n== ITEM 2: measurement bias (mean remaining store when leak vs no-leak) ==")
    for m, c in out["item2_measurement_bias"]["leak_vs_remaining"].items():
        print(f"  {m:8s}: remaining|leak={c['mean_remaining_when_leak']}  remaining|no-leak={c['mean_remaining_when_no_leak']}")
    print(f"  mean post-deletion store by method/k*: {out['item2_measurement_bias']['mean_post_deletion_store_by_method_kstar']}")
    print("\n== ITEM 3: ESCALATE (A2->OURS) ==")
    print(f"  reweighted: {i3['reweighted']}  (OURS leak 0.235, A2 leak 0.109)")
    for k, s in i3["by_kstar"].items():
        print(f"    k*={k}: leak={s['leak']} calls={s['mean_calls']} deleted={s['mean_deleted']} coll={s['collateral_per_target']} escalated={s['escalated_frac']}")
    print("\n== ITEM 4: entropy criterion ==")
    print(f"  {out['item4_entropy_criterion']['corrected_criterion'][:160]}...")
    print(f"  relational: {out['item4_entropy_criterion']['per_domain']['relational']}")
    print(f"  -> wrote {RES/'checkpoint7_free.json'}")


if __name__ == "__main__":
    main()
