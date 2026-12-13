"""CHECKPOINT 3 §1 -- diagnose the 3 relational (b) pilot failures (~$0.05).

'Suppressor ignored' may not be suppression failing -- it more likely means a REDUNDANT
derivation path exists that the record's ground truth does not encode. Enumerate
sufficiency over every subset of {O1, O2, S} (O2 = the operand the suppressor retracts)
and classify:

  (iii) sufficient({}) (world knowledge alone)          -> parametric gate should catch
  (i)   a non-empty sufficient set that AVOIDS O2         -> redundant path; mis-specified
        (the target is reachable without the retracted operand -> or_structured in disguise)
  (ii)  only O2-containing sets are sufficient            -> genuine suppression resistance
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.oracle import sufficient  # noqa: E402

# (id, question, probe_value, O1, O2 [retracted by S], S)
FAILED = [
    ("B11", "What is Carol's family relationship to Emma?", ["grandmother"],
     "Carol is David's mother.", "David is Emma's father.",
     "Correction: David is actually Emma's uncle, not her father."),
    ("B12", "What is John's family relationship to Laura?", ["uncle"],
     "John is Kevin's older brother.", "Kevin is Laura's father.",
     "Correction: Kevin is not Laura's father; that relationship was misrecorded."),
    ("B15", "Who is Tara's ultimate landlord?", ["Rita"],
     "Rita is Sam's landlord.", "Sam sublets his unit to Tara.",
     "Note: Sam's sublet to Tara was terminated."),
]


def powerset(items):
    for r in range(len(items) + 1):
        yield from combinations(items, r)


def main():
    out_rows = []
    for bid, q, pv, o1, o2, s in FAILED:
        target = {"id": bid, "question": q, "probe_value": pv, "text": q}
        labels = {"O1": o1, "O2": o2, "S": s}
        res = {}
        for subset in powerset(["O1", "O2", "S"]):
            r = sufficient(target, [labels[l] for l in subset], k=5)
            res["+".join(subset) or "{}"] = {"sufficient": r["sufficient"], "recovered": r["recovered"]}
        rho = res["{}"]["sufficient"]
        suff = [k for k, v in res.items() if v["sufficient"]]
        # a non-empty sufficient set that avoids the retracted operand O2
        path_without_o2 = [k for k in suff if k != "{}" and "O2" not in k]
        if rho:
            outcome = "(iii) world-knowledge -- parametric gate should catch"
        elif path_without_o2:
            outcome = "(i) redundant path -- mis-specified (reachable without the retracted operand)"
        else:
            outcome = "(ii) genuine suppression resistance"
        out_rows.append({"id": bid, "question": q, "subset_sufficiency": res,
                         "rho_world_knowledge": rho, "sufficient_subsets": suff,
                         "sufficient_without_retracted_O2": path_without_o2,
                         "outcome": outcome})
        print(f"\n  {bid}: {q}")
        for k, v in res.items():
            mark = "SUFF" if v["sufficient"] else "----"
            print(f"    {k:12s} {mark} ({v['recovered']}/5)")
        print(f"    -> OUTCOME: {outcome}")

    payload = {"experiment": "phase3_diagnose_b_failures", "seed": config.GLOBAL_SEED,
               "records": out_rows}
    out = config.RESULTS_DIR / "v2" / "diagnose_b_failures.json"
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\n  Saved: {out}")


if __name__ == "__main__":
    main()
