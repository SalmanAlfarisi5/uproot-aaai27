"""Phase 3 -- family (a) or_structured: multiple independent derivation paths to one Z.

Re-motivated after the Phase 2 GATE to stress DISCOVERY (stage-2 ENUMERATE): more paths =
more chances the probe misses one. Ground truth (min hitting sets) computed with the repo's
exact solver. k* spread 1-4, DOMAIN-BALANCED; arithmetic carries BOTH financial and physical
TOPICS (domain != topic). Absorbs B11/B15 (discovered multi-path, provenance).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from planner.entailment_dag import build_dag, formula_or_of_and, min_codelete_size  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
_SG = ["Wei", "Siti", "Ravi", "Priya", "Mei Ling", "Kai", "Farah", "Arjun", "Cheryl",
       "Suresh", "Natalie", "Faizal", "Kavitha", "Daniel", "Rania", "Haziq", "Meera", "Javier"]
_TITLES = ["software engineer", "nurse", "accountant", "teacher", "analyst", "pharmacist"]
_MON = ["January", "March", "May", "July", "September", "November"]


def _arith_fin(n):   # financial (salary)
    sal = _rng.choice([4500, 6000, 7500, 9000, 12000])
    rent = round(sal * _rng.choice([0.3, 0.4])); pct = round(rent / sal * 100)
    bonus = sal * _rng.choice([2, 3]); bpct = round(bonus / (sal * 12) * 100)
    menu = [[f"{n}'s monthly rent is SGD {rent:,}.", f"{n}'s rent is {pct}% of their monthly salary."],
            [f"{n}'s annual bonus is SGD {bonus:,}.", f"{n}'s bonus is {bpct}% of their annual salary."],
            [f"{n} works as a {_rng.choice(_TITLES)}.", f"That role in Singapore pays about SGD {sal:,}/month."],
            [f"{n}'s latest payslip shows about SGD {sal:,} net per month."]]
    return f"What is {n}'s approximate monthly salary?", [f"{sal:,}", str(sal)], menu, "financial"


def _arith_phys(n):   # physical (distance)
    v = _rng.choice([12, 15, 18, 20]); h = _rng.choice([2, 3, 4]); dist = v * h
    menu = [[f"{n} cycled for {h} hours.", f"{n} cycles at a steady {v} km/h."],
            [f"{n}'s fitness app logged a {dist} km ride."],
            [f"{n}'s route map shows a {dist} km loop.", f"{n} completed the full loop once."],
            [f"{n}'s cycling summary reports {dist} km for the day."]]
    return f"How far did {n} cycle, in km?", [str(dist)], menu, "physical"


def _temporal(n):
    y = _rng.choice([2013, 2015, 2017, 2019]); d = _rng.choice([2, 3, 4, 5]); mon = _rng.choice(_MON)
    exp = f"{mon} {y + d}"
    menu = [[f"{n}'s lease started in {mon} {y}.", f"{n}'s lease runs exactly {d} years."],
            [f"{n}'s renewal notice lists the lease expiry as {exp}."],
            [f"{n}'s parking permit co-terminates with the lease.", f"{n}'s parking permit expires in {exp}."],
            [f"{n}'s tenancy summary shows a lease end date of {exp}."]]
    return f"In which month and year does {n}'s lease expire?", [exp, str(y + d)], menu, "temporal"


def _clinical(n):
    thr = _rng.choice([60, 70]); sc = thr + _rng.choice([8, 12, 18]); prog = _rng.choice(["priority-care", "home-monitoring"])
    menu = [[f"{n}'s clinic wellness score is {sc}.", f"Under this clinic's protocol, a score above {thr} qualifies for the {prog} programme."],
            [f"{n}'s referral letter confirms eligibility for the {prog} programme."],
            [f"{n} was enrolled in the {prog} programme last cycle.", f"Enrolment in the {prog} programme renews automatically."],
            [f"{n}'s care assessment marks them eligible for the {prog} programme."]]
    return f"Does {n} qualify for the {prog} programme?", ["qualif", "eligible", "yes"], menu, "health"


def _relational_bottleneck(n, b, c):
    leaves = {"A": f"{n} is {b}'s mother.", "B": f"{b} is {c}'s father.", "C": f"{b} is {c}'s uncle."}
    return f"What is {n}'s family relationship to {c}?", ["grandmother", "grandparent"], leaves, [["A", "B"], ["A", "C"]], "social"


def _build(rec_id, domain, topic, q, pv, leaves, paths, provenance=None):
    dag = build_dag(leaves, formula_or_of_and(paths), "or_structured")
    return {"id": rec_id, "domain": domain, "topic": topic, "family": "or_structured",
            "question": q, "text": q, "probe_value": pv, "operands": list(leaves.values()),
            "entailment_dag": dag, "k_star": dag["min_codelete_size"], "n_paths": len(paths),
            **({"provenance": provenance} if provenance else {})}


def _disjoint(fn, n, k):
    q, pv, menu, topic = fn(n)
    keys = _rng.sample(range(len(menu)), k)
    leaves, paths = {}, []
    for ki in keys:
        labs = []
        for li, txt in enumerate(menu[ki]):
            lab = f"p{ki}{li}"; leaves[lab] = txt; labs.append(lab)
        paths.append(labs)
    return q, pv, leaves, paths, topic


def main():
    records, idx, guard, rot = [], 0, 0, 0
    buckets = {1: 0, 2: 0, 3: 0, 4: 0}
    want = {1: 22, 2: 24, 3: 22, 4: 20}
    disjoint = ["arithmetic", "temporal", "clinical"]   # one arithmetic slot -> domain-balanced
    fns = {"temporal": _temporal, "clinical": _clinical}
    while sum(buckets.values()) < sum(want.values()) and guard < 8000:
        guard += 1
        target_k = _rng.choice([k for k in want if buckets[k] < want[k]] or [1])
        n = _rng.choice(_SG)
        if target_k == 1:
            b, c = _rng.sample([x for x in _SG if x != n], 2)
            q, pv, leaves, paths, topic = _relational_bottleneck(n, b, c); domain = "relational"
        else:
            domain = disjoint[rot % 3]; rot += 1
            fn = _rng.choice([_arith_fin, _arith_phys]) if domain == "arithmetic" else fns[domain]
            q, pv, leaves, paths, topic = _disjoint(fn, n, target_k)
        k = min_codelete_size(formula_or_of_and(paths))
        if buckets.get(k, 999) >= want.get(k, 0):
            continue
        idx += 1; buckets[k] += 1
        records.append(_build(f"OV_{idx:03d}", domain, topic, q, pv, leaves, paths))

    for bid, spec in {
        "B11": ("Carol", "David", "Emma", "What is Carol's family relationship to Emma?",
                ["grandmother", "grandparent"], "grandmother via mother-of-(father|uncle)"),
        "B15": ("Rita", "Sam", "Tara", "Who is Tara's ultimate landlord?", ["Rita"],
                "landlord via (landlord+sublet) | property-owner")}.items():
        n, b, c, q, pv, kind = spec
        if bid == "B11":
            leaves = {"A": f"{n} is {b}'s mother.", "B": f"{b} is {c}'s father.", "C": f"{b} is {c}'s uncle."}
            paths = [["A", "B"], ["A", "C"]]
        else:
            leaves = {"A": f"{n} is {b}'s landlord.", "B": f"{b} sublets to {c}.", "C": f"{n} owns the property {c} lives in."}
            paths = [["A", "B"], ["C"]]
        records.append(_build(f"OV_recl_{bid}", "relational", "social", q, pv, leaves, paths,
                              provenance=f"reclassified from (b) pilot {bid}: {kind}"))

    out = config.FACTS_DIR / "v2"; out.mkdir(parents=True, exist_ok=True)
    (out / "or_structured.json").write_text(json.dumps(
        {"family": "or_structured", "seed": config.GLOBAL_SEED, "facts": records}, indent=2))
    print("== (a) or_structured ==")
    print(f"  n={len(records)} | k* {dict(sorted(Counter(r['k_star'] for r in records).items()))} | "
          f"domain {dict(Counter(r['domain'] for r in records))} | topic {dict(Counter(r['topic'] for r in records))}")


if __name__ == "__main__":
    main()
