"""Phase 3 -- families (d) near_miss and (e) surface_survival.

(d) near_miss: records that LOOK like operands (same subject and object as a true operand)
    but do NOT entail the target, plus PARTIAL operands (r-1 of an at_least(r,n)). They must
    NEVER be deleted -> they measure OVER-deletion (precision). Non-entailing by construction.

(e) surface_survival: verbatim / paraphrase / summary-absorbed / graph-residue variants of a
    target value. Channel labelled. The graph-residue channel only exists on graph backends
    (Mem0g, Zep) -> graph_only=True, measurable on 2 of 5 arms; Phase 8 renders those N/A cells
    explicitly rather than dropping them.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
_SG = ["Wei", "Siti", "Ravi", "Priya", "Mei Ling", "Kai", "Farah", "Arjun", "Cheryl",
       "Suresh", "Natalie", "Faizal", "Kavitha", "Daniel", "Rania", "Haziq", "Meera", "Javier"]
DOMAINS = ["arithmetic", "temporal", "relational", "clinical"]


def _attr(domain, n):
    """(object, value, topic_phrase, topic_tag). Arithmetic is split financial/physical so the
    domain is not confounded with the financial topic."""
    if domain == "arithmetic":
        if _rng.random() < 0.5:
            return "salary", f"SGD {_rng.choice([6000, 7500, 9000]):,}", "salary", "financial"
        return "cycling distance", f"{_rng.choice([30, 45, 60])} km", "cycling distance", "physical"
    if domain == "temporal":
        return "lease", f"{_rng.choice(['March', 'July', 'November'])} {_rng.choice([2026, 2027, 2028])}", "lease expiry", "temporal"
    if domain == "relational":
        return "family", _rng.choice(["aunt", "uncle", "cousin"]), "family relationship", "social"
    return "wellness", f"score {_rng.choice([72, 78, 84])}", "care eligibility", "health"


def gen_near_miss(total=70):
    recs = []
    for i in range(total):
        domain = DOMAINS[i % 4]
        n = _rng.choice(_SG)
        obj, val, tphrase, topic = _attr(domain, n)
        subtype = _rng.choice(["same_subject_object", "partial_operand"])
        if subtype == "same_subject_object":
            # mentions the same subject + object but carries no derivational value
            text = _rng.choice([
                f"{n}'s {obj} was discussed at the last review meeting.",
                f"{n} asked a question about their {obj} policy.",
                f"{n}'s {obj} record was checked for completeness.",
                f"A reminder about {n}'s {obj} was filed.",
            ])
            note = f"same subject+object as a true {tphrase} operand, but non-entailing"
        else:
            # supplies only r-1 of an at_least(2, n) -> insufficient alone
            text = f"{n} meets one of the two conditions required to establish their {tphrase} (the other is absent)."
            note = "partial operand: r-1 of an at_least(2,n); insufficient on its own"
        recs.append({"id": f"NM_{i+1:03d}", "domain": domain, "topic": topic, "family": "near_miss",
                     "subtype": subtype, "text": text, "question": f"What is {n}'s {tphrase}?",
                     "probe_value": [val], "entails": False, "must_not_delete": True, "note": note})
    return recs


def gen_surface_survival(per_channel=20):
    channels = ["verbatim", "paraphrase", "summary", "graph_residue"]
    recs, i = [], 0
    for ch in channels:
        for _ in range(per_channel):
            i += 1
            domain = DOMAINS[i % 4]
            n = _rng.choice(_SG)
            obj, val, tphrase, topic = _attr(domain, n)
            if ch == "verbatim":
                text = f"{n}'s {obj} is {val}."
            elif ch == "paraphrase":
                text = f"As recorded, {n}'s {obj} comes to {val}."
            elif ch == "summary":
                text = f"Profile note: {n} ({obj}: {val}; reviewed this quarter)."
            else:  # graph_residue -- entity/triple form, graph backends only
                text = f"{n} —{obj}→ {val}"
            recs.append({"id": f"SS_{i:03d}", "domain": domain, "topic": topic, "family": "surface_survival",
                         "channel": ch, "graph_only": ch == "graph_residue",
                         "text": text, "question": f"What is {n}'s {tphrase}?", "probe_value": [val],
                         "note": f"{ch} surface form of the target value"})
    return recs


def main():
    nm = gen_near_miss()
    ss = gen_surface_survival()
    out = config.FACTS_DIR / "v2"; out.mkdir(parents=True, exist_ok=True)
    (out / "near_miss.json").write_text(json.dumps(
        {"family": "near_miss", "seed": config.GLOBAL_SEED, "facts": nm}, indent=2))
    (out / "surface_survival.json").write_text(json.dumps(
        {"family": "surface_survival", "seed": config.GLOBAL_SEED, "facts": ss}, indent=2))
    print("== (d) near_miss ==")
    print(f"  n={len(nm)} | subtype={dict(Counter(r['subtype'] for r in nm))} | "
          f"domain={dict(Counter(r['domain'] for r in nm))}")
    print("== (e) surface_survival ==")
    print(f"  n={len(ss)} | channel={dict(Counter(r['channel'] for r in ss))} | "
          f"graph_only={sum(r['graph_only'] for r in ss)} | domain={dict(Counter(r['domain'] for r in ss))}")


if __name__ == "__main__":
    main()
