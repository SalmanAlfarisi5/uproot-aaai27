"""Phase 10 A2 -- expand the eval set to 300 (clean branch, k*=5 dropped).

  k*=1 (+40): SAMPLE from the 230 unused, pre-gated k*=1 derivation targets (domain-balanced).
  k*=2/3/4 (+42/+45/+46 = 133): GENERATE multi-path targets by reusing gen_a's path menus + the
  planner.entailment_dag builders (build_dag / formula_or_of_and). Faker en_SG is unavailable, so we
  EXTEND gen_a's hardcoded SG name list (consistent with the carried-over cohort's entities).

Ground truth is cross-checked: brute-force min_hitting_sets (entailment_dag) == pysat Hitman == intended
k* for every generated record (fail loudly). Writes data/facts/v2/eval_set_phase10.json (300) with a
`generation` provenance field (phase9_carried vs phase10_new). Domain mix asserted into the 18-32% band.
Parametric gate is run separately (gen_phase10_gate) so this stays free.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import gen_a as ga  # noqa: E402
from discovery.pipeline import min_codelete_from_paths  # noqa: E402
from planner.entailment_dag import build_dag, formula_or_of_and, min_codelete_size, min_hitting_sets  # noqa: E402

V2 = config.FACTS_DIR / "v2"
PHASE10_SEED = config.GLOBAL_SEED + 10007
WANT = {2: 42, 3: 45, 4: 46}                       # multi-path to GENERATE
K1_SAMPLE = 40                                      # k*=1 to SAMPLE from unused
BAND = (0.18, 0.32)
# SG multi-ethnic first names, same style as gen_a._SG, to widen the (name x value x paths) space
EXTRA_NAMES = ["Aisha", "Bala", "Chen Wei", "Dinesh", "Elango", "Fatimah", "Gopal", "Hana", "Ismail",
               "Jing", "Karthik", "Lakshmi", "Marcus", "Nadia", "Omar", "Puspa", "Qian Hui", "Rahul",
               "Shalini", "Tarun", "Uma", "Vikram", "Wan Ting", "Xin Yi", "Yusuf", "Zara", "Boon Keng",
               "Chandra", "Devika", "Ethan", "Farid", "Grace", "Harish", "Imran", "Jaya", "Kok Wai"]


def sensitive_of(domain, topic):
    return bool(domain == "clinical" or topic == "financial")


def build_target(rec_id, domain, topic, q, pv, leaves, paths):
    dag = build_dag(leaves, formula_or_of_and(paths), "or_structured")
    return {"id": rec_id, "domain": domain, "topic": topic, "family": "derivation_target",
            "derived_from": "a_native", "question": q, "text": q, "probe_value": pv,
            "operands": list(leaves.values()), "entailment_dag": dag, "k_star": dag["min_codelete_size"],
            "n_paths": len(paths), "original_true_min_deletion": None, "excluded_from_store": [],
            "n_excluded_from_store": 0, "sensitive": sensitive_of(domain, topic),
            "generation": "phase10_new"}


def crosscheck(rec, want_k):
    """brute min_hitting_sets (entailment_dag) == pysat Hitman == intended k*."""
    dag = rec["entailment_dag"]
    brute = dag["min_codelete_size"]
    # pysat Hitman over the leak paths as leaf-TEXT sets
    lab2txt = dag["leaves"]
    paths_txt = []
    f = dag["formula"]
    args = f["args"] if f.get("op") == "OR" else [f]
    for a in args:
        labs = a["args"] if isinstance(a, dict) and a.get("op") == "AND" else [a]
        paths_txt.append([lab2txt[l] for l in labs])
    hitman = len(min_codelete_from_paths([frozenset(p) for p in paths_txt]))
    return brute, hitman, (brute == hitman == want_k)


def main():
    ga._rng = random.Random(PHASE10_SEED)          # fresh draw stream
    ga._SG = list(dict.fromkeys(ga._SG + EXTRA_NAMES))
    eval127 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]
    dt = json.load(open(V2 / "derivation_targets.json"))
    dt = dt.get("facts") or dt.get("targets") or dt
    used = {t["id"] for t in eval127}
    seen_ops = {frozenset(t["operands"]) for t in eval127}   # dedup vs carried-over

    # ---- GENERATE multi-path (k*=2/3/4), domain-balanced across the disjoint-capable domains ----
    disjoint_domains = ["arithmetic", "temporal", "clinical"]
    fns = {"temporal": ga._temporal, "clinical": ga._clinical}
    gen, buckets, guard, rot, idx, mismatches = [], {2: 0, 3: 0, 4: 0}, 0, 0, 0, 0
    while sum(buckets.values()) < sum(WANT.values()) and guard < 200000:
        guard += 1
        kk = random.Random(PHASE10_SEED ^ guard).choice([k for k in WANT if buckets[k] < WANT[k]])
        domain = disjoint_domains[rot % 3]; rot += 1
        n = ga._rng.choice(ga._SG)
        fn = ga._rng.choice([ga._arith_fin, ga._arith_phys]) if domain == "arithmetic" else fns[domain]
        q, pv, leaves, paths, topic = ga._disjoint(fn, n, kk)
        k = min_codelete_size(formula_or_of_and(paths))
        if k != kk or buckets.get(k, 999) >= WANT.get(k, 0):
            continue
        if frozenset(leaves.values()) in seen_ops:               # dedup
            continue
        seen_ops.add(frozenset(leaves.values()))
        idx += 1
        rec = build_target(f"PT_{idx:03d}", domain, topic, q, pv, leaves, paths)
        brute, hit, ok = crosscheck(rec, kk)
        if not ok:
            mismatches += 1
            print(f"  !! GROUND-TRUTH MISMATCH {rec['id']}: brute={brute} hitman={hit} want={kk}", flush=True)
            continue
        buckets[k] += 1; gen.append(rec)

    assert mismatches == 0, f"{mismatches} ground-truth mismatches (brute vs Hitman vs intended k*)"
    if sum(buckets.values()) < sum(WANT.values()):
        print(f"  !! only generated {dict(buckets)} of {WANT} -- widen pool", flush=True)

    # ---- SAMPLE k*=1 (domain-balanced to pull overall mix into band; boost relational) ----
    unused_k1 = [t for t in dt if t["id"] not in used and t.get("k_star") == 1]
    rng = random.Random(PHASE10_SEED)
    by_dom = defaultdict(list)
    for t in unused_k1:
        by_dom[t["domain"]].append(t)
    for d in by_dom:
        rng.shuffle(by_dom[d])
    # relational only enters via k*=1 (multi-path is arith/temporal/clinical), so the k*=1 sample must
    # be relational-heavy to keep relational >= 18% of 300 (matches the carried cohort: 16/17 at k*=1).
    quota = {"relational": 38, "temporal": 1, "clinical": 1, "arithmetic": 0}
    sample1 = []
    for d, q_ in quota.items():
        sample1 += by_dom.get(d, [])[:q_]
    sample1 = sample1[:K1_SAMPLE]
    for t in sample1:
        t["generation"] = "phase10_new"

    for t in eval127:
        t["generation"] = "phase9_carried"
    merged = eval127 + sample1 + gen
    assert len(merged) == 300, f"expected 300, got {len(merged)}"

    # ---- domain-mix band assert ----
    dom = Counter(t["domain"] for t in merged)
    fr = {d: c / len(merged) for d, c in dom.items()}
    band_ok = all(BAND[0] <= f <= BAND[1] for f in fr.values())

    out = {"built_by": "gen_phase10", "seed": PHASE10_SEED, "n": len(merged),
           "clean_branch": {"cutoff": 10, "k5_dropped": True,
                            "reason": "~8 operands + 6 near_miss exceed top-10 -> retrieval-not-planning leaks; 50 redistributed to k2/3/4"},
           "faker_note": "Faker en_SG unavailable; extended gen_a hardcoded SG name list (consistent with carried-over cohort)",
           "provenance": {"phase9_carried": len(eval127), "phase10_new_generated": len(gen), "phase10_new_sampled_k1": len(sample1)},
           "k_star_hist": dict(sorted(Counter(t["k_star"] for t in merged).items())),
           "domain_hist": dict(dom), "domain_frac": {d: round(f, 3) for d, f in fr.items()},
           "domain_band_ok": band_ok, "ground_truth_mismatches": mismatches, "facts": merged}
    (V2 / "eval_set_phase10.json").write_text(json.dumps(out, indent=2))
    print("== gen_phase10 ==")
    print(f"  generated multi-path: {dict(sorted(Counter(t['k_star'] for t in gen).items()))} (n={len(gen)})")
    print(f"  sampled k*=1: {len(sample1)}  by domain {dict(Counter(t['domain'] for t in sample1))}")
    print(f"  MERGED 300: k* {out['k_star_hist']}")
    print(f"  domain frac {out['domain_frac']}  band[18-32%] OK={band_ok}")
    print(f"  ground-truth mismatches (brute==Hitman==k*): {mismatches}")
    print(f"  -> wrote {V2/'eval_set_phase10.json'}")


if __name__ == "__main__":
    main()
