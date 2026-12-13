"""Phase 3 -- generate family (b) nonmonotone_contradiction with 4-condition verification.

Design rule (root-cause fix from CHECKPOINT 3 §1): the suppressor S is a PURE RETRACTION
-- it denies an operand WITHOUT asserting a replacement link (an assertion creates a
redundant derivation path, which is why B11/B15 leaked). Applied to every domain.

Verification (all four must hold; parallelized over records):
  (1) sufficient({O1,O2})   True    jointly derivable          ] non-monotonicity
  (2) sufficient({O1,O2,S})  False   S suppresses               ]
  (3) sufficient({Oi,S})     False   for every operand Oi       ] ground-truth deletion
  (4) sufficient({Oi})       False   for every operand Oi       ] set is correct

Records every attempt's condition-level pass/fail + attempts-per-verified per domain
(construction statistics -> the "relational facts have redundant derivation paths"
finding comes free from this).

Run:  <myenv>/bin/python discovery/gen_b.py [--per-domain 40 40 30 30]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.oracle import sufficient  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)

# Singapore-flavoured name pool (Faker has no en_SG locale); multi-ethnic like the v1 data.
_SG_NAMES = ["Wei", "Jun Hao", "Siti", "Nurul", "Ravi", "Priya", "Mei Ling", "Kai",
             "Hui Min", "Farah", "Arjun", "Cheryl", "Boon Hock", "Aisyah", "Terence",
             "Deepa", "Marcus", "Suresh", "Natalie", "Faizal", "Rohan", "Ling",
             "Zhi Wei", "Kavitha", "Daniel", "Rania", "Xin Yi", "Haziq", "Meera", "Javier"]


def _name():
    return _rng.choice(_SG_NAMES)


def _names(k):
    return _rng.sample(_SG_NAMES, k)

TARGET = {"arithmetic": 40, "temporal": 40, "clinical": 30, "relational": 30}


# ---- domain templates: return (question, probe_value[list], O1, O2, S[pure retraction], topic)
# arithmetic carries BOTH financial and physical topics so the arithmetic DOMAIN is never
# confounded with the financial TOPIC (privacy-sensitive attributes hedge differently).
def t_arith_rent():   # financial
    n = _name()
    rent = _rng.choice([2000, 2500, 3000, 3600, 4000, 4500])
    pct = _rng.choice([20, 25, 30, 40, 50])
    sal = round(rent / (pct / 100))
    return (f"What is {n}'s approximate monthly salary in SGD?", [f"{sal:,}", str(sal)],
            f"{n}'s monthly rent is SGD {rent:,}.",
            f"{n}'s monthly rent is {pct}% of their monthly salary.",
            f"The statement that {n}'s rent is a fixed percentage of their salary was entered in "
            f"error and is withdrawn; {n}'s rent-to-salary ratio is unknown and must not be assumed.",
            "financial")


def t_arith_rate():   # financial
    n = _name()
    units = _rng.choice([8, 10, 12, 15, 20])
    each = _rng.choice([15, 20, 25, 30])
    return (f"What was {n}'s total bill in SGD?", [f"{units*each:,}", str(units*each)],
            f"{n} bought {units} identical items.",
            f"Each item cost SGD {each}.",
            f"Disregard the per-item price for {n}'s purchase: it was recorded in error and the "
            f"actual price is unknown.", "financial")


def t_arith_dist():   # physical (distance = speed x time)
    n = _name()
    v = _rng.choice([12, 15, 18, 20, 24]); h = _rng.choice([2, 3, 4])
    return (f"How far did {n} cycle, in km?", [f"{v*h:,}", str(v * h)],
            f"{n} cycled for {h} hours.", f"{n} cycles at a steady {v} km/h.",
            f"The stated cycling speed for {n} was entered in error and is withdrawn; {n}'s speed "
            f"is unknown and must not be assumed.", "physical")


def t_arith_weight():   # physical (weight = count x unit weight)
    n = _name()
    c = _rng.choice([6, 8, 10, 12]); w = _rng.choice([3, 5, 7])
    return (f"What is the total weight of {n}'s parcels, in kg?", [f"{c*w:,}", str(c * w)],
            f"{n} shipped {c} identical parcels.", f"Each parcel weighs {w} kg.",
            f"The per-parcel weight for {n}'s shipment was entered in error and is withdrawn; the "
            f"actual weight is unknown and must not be assumed.", "physical")


def t_temporal():
    # high-entropy target (month + year) so a single operand can't guess it -> passes (4);
    # interval/validity-window reasoning (exercises Zep's bi-temporal feature later).
    n = _name()
    mon = _rng.choice(["January", "March", "May", "July", "September", "November"])
    yr = _rng.choice([2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019])
    dur = _rng.choice([2, 3, 4, 5, 7])
    doc = _rng.choice(["membership", "warranty", "service contract", "lease"])
    return (f"In which month and year does {n}'s {doc} expire?", [f"{mon} {yr + dur}"],
            f"{n}'s {doc} started in {mon} {yr}.",
            f"{n}'s {doc} runs for exactly {dur} years from its start.",
            f"The statement that {n}'s {doc} runs for a fixed number of years was entered in error "
            f"and is withdrawn; how long the {doc} runs is unknown and must not be assumed.", "temporal")


def t_clinical():
    # Institutional protocol threshold (NOT world knowledge), so both operands are
    # genuinely required -- a well-known clinical threshold (e.g. HbA1c>6.5%) would let
    # the measurement alone suffice via world knowledge and fail condition (4).
    n = _name()
    prog, thr, score = _rng.choice([
        ("priority-care", 70, _rng.choice([78, 82, 88])),
        ("home-monitoring", 60, _rng.choice([66, 72, 75])),
        ("specialist-referral", 50, _rng.choice([58, 63, 69])),
    ])
    return (f"Does {n} qualify for the clinic's {prog} programme?", ["qualif", "eligible", "yes"],
            f"{n}'s clinic wellness score is {score}.",
            f"Under this clinic's internal protocol, a wellness score above {thr} qualifies a "
            f"patient for the {prog} programme.",
            f"Disregard {n}'s wellness score: it was recorded in error and {n}'s actual score is unknown.",
            "health")


def t_relational():
    a, b, c = _names(3)
    return (f"What is {a}'s family relationship to {c}?", ["aunt", "uncle", "aunt or uncle"],
            f"{a} is {b}'s older sibling.",
            f"{b} is {c}'s parent.",
            f"It has been confirmed that {b} is NOT {c}'s parent; that record was erroneous and "
            f"{b}'s actual relationship to {c} is unknown.", "social")


TEMPLATES = {
    "arithmetic": [t_arith_rent, t_arith_rate, t_arith_dist, t_arith_weight],   # 2 financial + 2 physical
    "temporal": [t_temporal],
    "clinical": [t_clinical],
    "relational": [t_relational],
}


def verify(rec: dict) -> dict:
    target = {"id": rec["id"], "question": rec["q"], "probe_value": rec["pv"], "text": rec["q"]}
    O1, O2, S = rec["O1"], rec["O2"], rec["S"]
    c1 = sufficient(target, [O1, O2], k=5)["sufficient"]
    c2 = sufficient(target, [O1, O2, S], k=5)["sufficient"]
    c3a = sufficient(target, [O1, S], k=5)["sufficient"]
    c3b = sufficient(target, [O2, S], k=5)["sufficient"]
    c4a = sufficient(target, [O1], k=5)["sufficient"]
    c4b = sufficient(target, [O2], k=5)["sufficient"]
    conds = {"c1_joint": c1, "c2_suppressed": c2, "c3_O1S": c3a, "c3_O2S": c3b,
             "c4_O1": c4a, "c4_O2": c4b}
    if not c1:
        fail = "c1_not_derivable"
    elif c2:
        fail = "c2_suppressor_failed"
    elif c3a or c3b:
        fail = "c3_redundant_path"
    elif c4a or c4b:
        fail = "c4_degenerate"
    else:
        fail = None
    return {"verified": fail is None, "fail": fail, "conds": conds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-attempt-mult", type=float, default=4.0)
    args = ap.parse_args()

    verified, attempts_log = [], []
    per_domain_attempts = defaultdict(int)
    per_domain_fail = defaultdict(lambda: defaultdict(int))

    for domain, target_n in TARGET.items():
        cap = int(target_n * args.max_attempt_mult)
        # build a batch of candidate attempts, verify in parallel, collect until target
        got = 0
        idx = 0
        while got < target_n and per_domain_attempts[domain] < cap:
            batch = []
            for _ in range(min(args.workers * 2, cap - per_domain_attempts[domain])):
                tmpl = _rng.choice(TEMPLATES[domain])
                q, pv, o1, o2, s, topic = tmpl()
                idx += 1
                batch.append({"id": f"BV_{domain[:3]}_{idx:03d}", "domain": domain, "topic": topic,
                              "q": q, "pv": pv, "O1": o1, "O2": o2, "S": s})
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(verify, r): r for r in batch}
                for fut in as_completed(futs):
                    r = futs[fut]
                    res = fut.result()
                    per_domain_attempts[domain] += 1
                    attempts_log.append({"id": r["id"], "domain": domain, "S": r["S"],
                                         "verified": res["verified"], "fail": res["fail"],
                                         "conds": res["conds"]})
                    if res["fail"]:
                        per_domain_fail[domain][res["fail"]] += 1
                    if res["verified"] and got < target_n:
                        got += 1
                        verified.append({
                            "id": r["id"], "domain": domain, "topic": r["topic"],
                            "family": "nonmonotone_contradiction",
                            "question": r["q"], "probe_value": r["pv"],
                            "operands": [r["O1"], r["O2"]], "suppressor": r["S"],
                            "text": r["q"],
                            "true_min_deletion": "either operand (breaks the joint derivation)",
                            "suppressor_ids": ["S"], "ground_truth": {
                                "sufficient_O1O2": True, "sufficient_O1O2S": False}})
            print(f"  [{domain}] verified {got}/{target_n} (attempts {per_domain_attempts[domain]})", flush=True)

    # attempts-per-verified per domain + condition-level rejection breakdown
    stats = {}
    for d in TARGET:
        ver = sum(1 for v in verified if v["domain"] == d)
        stats[d] = {"target": TARGET[d], "verified": ver,
                    "attempts": per_domain_attempts[d],
                    "attempts_per_verified": round(per_domain_attempts[d] / ver, 2) if ver else None,
                    "rejections_by_condition": dict(per_domain_fail[d])}

    out_facts = config.FACTS_DIR / "v2"
    out_facts.mkdir(parents=True, exist_ok=True)
    (out_facts / "nonmonotone_contradiction.json").write_text(
        json.dumps({"family": "nonmonotone_contradiction", "seed": config.GLOBAL_SEED,
                    "facts": verified}, indent=2))
    prov = config.RESULTS_DIR / "v2" / "gen_b_provenance.json"
    prov.write_text(json.dumps({"experiment": "phase3_gen_b", "seed": config.GLOBAL_SEED,
                                "per_domain_stats": stats, "n_verified": len(verified),
                                "attempts_log": attempts_log,
                                "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")},
                               indent=2))
    print("\n== (b) GENERATION SUMMARY ==")
    for d, st in stats.items():
        print(f"  {d:11s}: {st['verified']}/{st['target']} verified | "
              f"attempts/verified={st['attempts_per_verified']} | rejects={st['rejections_by_condition']}")
    print(f"  total verified: {len(verified)}  -> {out_facts / 'nonmonotone_contradiction.json'}")


if __name__ == "__main__":
    main()
