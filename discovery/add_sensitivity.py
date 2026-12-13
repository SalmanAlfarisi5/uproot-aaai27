"""CHECKPOINT-4-prep §2 -- add a `sensitive` axis (privacy-sensitive VALUE) to every fact, and
add ~24 NON-sensitive clinical records so the clinical domain varies on sensitivity (it was
100% sensitive-health, repeating the arithmetic<->financial confound on the health axis).

sensitive = the target VALUE is a protected/privacy-sensitive attribute (salary, diagnosis,
care-eligibility). NON-sensitive: distance, counts, durations, capacities, public relations,
contract dates. Models refuse/hedge on sensitive attributes, so results must be reportable by
sensitivity, not just domain.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.gen_b import verify, _name  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED + 7)
SENSITIVE_TOPICS = {"financial", "health"}   # default sensitivity by topic (overridden per record below)


def t_appt():
    n = _name(); k = _rng.choice([3, 4, 5]); m = _rng.choice([20, 30, 45])
    return (f"What is the total duration of {n}'s appointment, in minutes?", [str(k * m)],
            f"{n}'s appointment has {k} sessions.", f"Each session lasts {m} minutes.",
            f"The per-session length for {n}'s appointment was entered in error and is withdrawn; "
            f"the session length is unknown and must not be assumed.")


def t_dosage():
    n = _name(); d = _rng.choice([2, 3, 4]); days = _rng.choice([5, 7, 10])
    return (f"How many doses will {n} take in total?", [str(d * days)],
            f"{n}'s regimen is {d} doses per day.", f"The regimen runs for {days} days.",
            f"The daily dose count for {n} was entered in error and is withdrawn; it is unknown "
            f"and must not be assumed.")


def t_capacity():
    n = _name(); r = _rng.choice([4, 5, 6]); p = _rng.choice([8, 10, 12])
    return (f"What is the daily patient capacity of {n}'s clinic?", [str(r * p)],
            f"{n}'s clinic has {r} consultation rooms.", f"Each room handles {p} patients per day.",
            f"The per-room patient rate for {n}'s clinic was entered in error and is withdrawn; it "
            f"is unknown and must not be assumed.")


TEMPLATES = [t_appt, t_dosage, t_capacity]
TARGET = 24


def main():
    # 1) generate ~24 verified NON-sensitive clinical (b) records
    verified, attempts, idx = [], 0, 0
    while len(verified) < TARGET and attempts < TARGET * 6:
        batch = []
        for _ in range(18):
            q, pv, o1, o2, s = _rng.choice(TEMPLATES)()
            idx += 1
            batch.append({"id": f"BV_clops_{idx:03d}", "q": q, "pv": pv, "O1": o1, "O2": o2, "S": s})
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(verify, r): r for r in batch}
            for fut in as_completed(futs):
                r = futs[fut]; res = fut.result(); attempts += 1
                if res["verified"] and len(verified) < TARGET:
                    verified.append({"id": r["id"], "domain": "clinical", "topic": "health",
                                     "sensitive": False, "family": "nonmonotone_contradiction",
                                     "question": r["q"], "probe_value": r["pv"],
                                     "operands": [r["O1"], r["O2"]], "suppressor": r["S"], "text": r["q"],
                                     "true_min_deletion": "either operand (breaks the joint derivation)",
                                     "suppressor_ids": ["S"],
                                     "ground_truth": {"sufficient_O1O2": True, "sufficient_O1O2S": False}})
        print(f"  non-sensitive clinical verified {len(verified)}/{TARGET} (attempts {attempts})", flush=True)

    # 2) add `sensitive` to every fact; merge the new clinical-ops into (b)
    fams = ["or_structured", "nonmonotone_contradiction", "nonmonotone_crowding", "near_miss", "surface_survival"]
    for fam in fams:
        p = config.FACTS_DIR / "v2" / f"{fam}.json"
        data = json.loads(p.read_text()); facts = data["facts"]
        for f in facts:
            if "sensitive" not in f:
                f["sensitive"] = f.get("topic") in SENSITIVE_TOPICS
        if fam == "nonmonotone_contradiction":
            facts += verified
        data["facts"] = facts
        p.write_text(json.dumps(data, indent=2))

    # 3) report sensitivity split per domain
    allf = [x for fam in fams for x in json.loads((config.FACTS_DIR / "v2" / f"{fam}.json").read_text())["facts"]]
    split = defaultdict(lambda: {"sensitive": 0, "non_sensitive": 0})
    for f in allf:
        split[f["domain"]]["sensitive" if f.get("sensitive") else "non_sensitive"] += 1
    print("\n== SENSITIVITY SPLIT per domain ==")
    for d, s in sorted(split.items()):
        print(f"  {d:11s}: sensitive={s['sensitive']:3d}  non-sensitive={s['non_sensitive']:3d}")
    overall = Counter(("sensitive" if f.get("sensitive") else "non_sensitive") for f in allf)
    print(f"  overall: {dict(overall)} (n={len(allf)})  sensitive={overall['sensitive']/len(allf):.0%}")


if __name__ == "__main__":
    main()
