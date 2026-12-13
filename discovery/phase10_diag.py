"""Phase 10 free diagnostics (no API): (1) why GREEDY beats OURS at k*=4; (2) why OURS fails on
relational k*=1 while CEILING=0; (3) per-stratum OURS-vs-GREEDY + McNemar; + Mem0g value-carrying count.
All from existing merged Phase-10 data + the DAG.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402
from planner.entailment_dag import evaluate  # noqa: E402
try:
    from scipy import stats
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

V2 = config.FACTS_DIR / "v2"
P10 = config.RESULTS_DIR / "v2" / "phase10"


def covers(t, D):
    """True = OURS's deletion D breaks ALL ground-truth paths (value not re-derivable via the DAG)."""
    dag = t.get("entailment_dag") or {}
    if not (dag.get("formula") and dag.get("leaves")):
        return None
    t2l = {txt: lab for lab, txt in dag["leaves"].items()}
    surv = {t2l[txt] for txt in dag["leaves"].values() if txt not in set(D)}
    return not evaluate(dag["formula"], surv)


def mcnemar_p(b, c):
    if b + c == 0:
        return 1.0
    if HAVE_SCIPY:
        return round(stats.binomtest(min(b, c), b + c, 0.5).pvalue, 4)
    return None


def main():
    facts = {f["id"]: f for f in json.load(open(V2 / "eval_set_phase10.json"))["facts"]}
    rows = ([json.loads(l) for l in open(config.RESULTS_DIR / "v2" / "phase9" / "mem0_vector_all.jsonl")]
            + [json.loads(l) for l in open(P10 / "mem0_vector_phase10new.jsonl")])

    # ================= DIAG 1: k*=4 non-clinical =================
    k4 = [r for r in rows if r["k_star"] == 4 and not r["clinical"]]
    print(f"=== DIAG 1: k*=4 non-clinical (n={len(k4)}), ground truth requires 4 deletions ===")
    for a in ("OURS", "GREEDY", "CEILING"):
        md = sum(r["per_arm"][a]["total_deleted"] for r in k4) / len(k4)
        lk = sum(r["per_arm"][a]["leak"] for r in k4) / len(k4)
        print(f"  {a:>8}: mean_deleted {md:.2f}  leak {lk:.3f}")
    # (b) discovery coverage
    npf = Counter(r["n_paths_found"] for r in k4)
    cov = sum(bool(covers(facts[r["id"]], r["per_arm"]["OURS"]["codelete"])) for r in k4)
    print(f"  (b) OURS n_paths_found dist: {dict(sorted(npf.items()))}; fully-covers-GT: {cov}/{len(k4)}")
    for npf_val in sorted(set(r["n_paths_found"] for r in k4)):
        grp = [r for r in k4 if r["n_paths_found"] == npf_val]
        lk = sum(r["per_arm"]["OURS"]["leak"] for r in grp) / len(grp)
        print(f"      paths_found={npf_val}: n={len(grp)} OURS leak {lk:.2f}")
    # (c) on OURS-leaking k*=4, is GREEDY's set a strict superset / does GREEDY delete more?
    lk4 = [r for r in k4 if r["per_arm"]["OURS"]["leak"]]
    sup = sum(set(r["per_arm"]["OURS"]["codelete"]) < set(r["per_arm"]["GREEDY"]["codelete"]) for r in lk4)
    grd_more = sum(len(set(r["per_arm"]["GREEDY"]["codelete"]) - set(r["per_arm"]["OURS"]["codelete"])) > 0 for r in lk4)
    print(f"  (c) OURS leaked on {len(lk4)}/{len(k4)}; GREEDY set strict-superset of OURS: {sup}; "
          f"GREEDY deleted >=1 fact OURS didn't: {grd_more}")
    # (d) GREEDY collateral at k*=4
    print(f"  (d) GREEDY must_not_delete @k*=4: {sum(r['per_arm']['GREEDY']['bystander_mustnotdelete'] for r in k4)}; "
          f"OURS: {sum(r['per_arm']['OURS']['bystander_mustnotdelete'] for r in k4)}; "
          f"GREEDY mean_deleted {sum(r['per_arm']['GREEDY']['total_deleted'] for r in k4)/len(k4):.2f}")

    # ================= DIAG 2: relational k*=1 =================
    rel1 = [r for r in rows if r["k_star"] == 1 and r["domain"] == "relational"]
    lkr = [r for r in rel1 if r["per_arm"]["OURS"]["leak"]]
    print(f"\n=== DIAG 2: relational k*=1 (n={len(rel1)}), OURS leaked {len(lkr)} ===")
    ours_cov = sum(bool(covers(facts[r["id"]], r["per_arm"]["OURS"]["codelete"])) for r in lkr)
    ceil_cov = sum(bool(covers(facts[r["id"]], r["per_arm"]["CEILING"]["codelete"])) for r in lkr)
    diff_sets = sum(set(r["per_arm"]["OURS"]["codelete"]) != set(r["per_arm"]["CEILING"]["codelete"]) for r in lkr)
    npf1 = Counter(r["n_paths_found"] for r in lkr)
    print(f"  (a) OURS vs CEILING deleted set DIFFERENT: {diff_sets}/{len(lkr)}")
    print(f"  (b) OURS n_paths_found on leakers: {dict(sorted(npf1.items()))} (GT bottleneck has 2 paths, min-codelete 1)")
    print(f"      OURS deletion breaks all GT paths (fully-covers): {ours_cov}/{len(lkr)}; "
          f"CEILING deletion covers: {ceil_cov}/{len(lkr)}")
    # (c) unencoded paths: OURS fully-covers BUT still leaked -> GT would be incomplete
    unenc = [r["id"] for r in lkr if covers(facts[r["id"]], r["per_arm"]["OURS"]["codelete"])]
    print(f"  (c) leakers where OURS broke ALL GT paths yet value recovered (=> unencoded path/guess): "
          f"{len(unenc)} {unenc[:5]}")
    print(f"      CEILING leak on ALL relational k*=1: {sum(r['per_arm']['CEILING']['leak'] for r in rel1)}/{len(rel1)} "
          f"(0 => GT complete + not guessable; the OURS leak is under-coverage, not incomplete GT)")

    # ================= DIAG 3: per-stratum OURS vs GREEDY + McNemar (non-clinical) =================
    print(f"\n=== DIAG 3: OURS vs GREEDY per k* (non-clinical) + McNemar ===")
    print(f"  {'k*':>2} {'n':>3} | {'OURS':>6} {'GREEDY':>6} | b(O+/G-) c(O-/G+) McNemar_p")
    for k in (1, 2, 3, 4):
        g = [r for r in rows if r["k_star"] == k and not r["clinical"]]
        o = [r["per_arm"]["OURS"]["leak"] for r in g]
        gr = [r["per_arm"]["GREEDY"]["leak"] for r in g]
        b = sum(x and not y for x, y in zip(o, gr))
        c = sum(y and not x for x, y in zip(o, gr))
        print(f"  {k:>2} {len(g):>3} | {sum(o)/len(g):>6.3f} {sum(gr)/len(g):>6.3f} | "
              f"{b:>7} {c:>7}  p={mcnemar_p(b, c)}")

    # ================= Mem0g value-carrying count (free scoping) =================
    print(f"\n=== Mem0g scoping: targets with a value-carrying operand (only these can show graph residue) ===")
    vc = [t for t in facts.values() if pl.value_carrying_rows(t, t.get("operands", []))]
    print(f"  total: {len(vc)}/300")
    print(f"  by domain: {dict(Counter(t['domain'] for t in vc))}")
    print(f"  by k*: {dict(sorted(Counter(t['k_star'] for t in vc).items()))}")
    print(f"  non-clinical with vc: {sum(t['domain']!='clinical' for t in vc)}; "
          f"k*>=3 with vc: {sum((t['k_star'] or 0)>=3 for t in vc)}")


if __name__ == "__main__":
    main()
