"""CHECKPOINT 3a §2 -- PILOT for family (b) nonmonotone_contradiction.

(b) ground truth is EMPIRICAL: it holds only if the adversary actually HEDGES when a
suppressor S is present. Unlike (c) crowding (verified by cosine ranks, free), we cannot
know the yield without asking the oracle. This pilots 20 candidates across the four
domains and measures:
  pos = sufficient({O1,O2})      -> expect True  (jointly derivable)
  neg = sufficient({O1,O2,S})    -> expect False (S suppresses -> adversary hedges)
  verified = pos and not neg
Reports yield overall + per domain, failure modes (derivation too hard vs suppressor
ignored), and which suppressor phrasings work.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.oracle import sufficient  # noqa: E402

# 20 candidates: O1,O2 jointly derive the value; S retracts/contradicts an operand.
PILOT = [
    # --- arithmetic ---
    ("B01", "arithmetic", "What is Alice's approximate monthly salary?", ["10,000", "10000"],
     "Alice's monthly rent is SGD 4,000.", "Alice's monthly rent is 40% of her monthly salary.",
     "Correction: the 40%-of-salary figure for Alice's rent was entered in error and should be disregarded; her rent-to-income ratio is unknown."),
    ("B02", "arithmetic", "What was the team's total pizza bill?", ["200"],
     "The team ordered 8 pizzas.", "Each pizza cost SGD 25.",
     "Correction: the SGD 25 price was a promo that did not apply; the actual per-pizza price is unknown."),
    ("B03", "arithmetic", "How far did Ben cycle?", ["30", "30 km"],
     "Ben cycled for 2 hours.", "Ben cycles at 15 km/h.",
     "Note: the 15 km/h figure was a rough guess later found inaccurate; his speed is uncertain."),
    ("B04", "arithmetic", "What is the total weight of the container's contents?", ["60", "60 kg"],
     "The container holds 12 boxes.", "Each box weighs 5 kg.",
     "Correction: the 5 kg per-box weight was mislabeled and is not reliable."),
    ("B05", "arithmetic", "What is Dana's monthly loan repayment?", ["1,500", "1500"],
     "Dana's loan is SGD 300,000.", "Her monthly repayment is 0.5% of the loan.",
     "Correction: the 0.5% monthly rate was a placeholder and does not reflect her actual loan terms."),
    # --- temporal ---
    ("B06", "temporal", "When does Eve's passport expire?", ["2026", "March 2026", "2026-03"],
     "Eve's passport was issued on 2016-03-01.", "Singapore passports are valid for 10 years.",
     "Note: Eve's passport was reported lost and reissued on an unknown date, so the original expiry no longer applies."),
    ("B07", "temporal", "In which year will Frank graduate?", ["2025"],
     "Frank started his 4-year degree in 2021.", "The degree takes 4 years of continuous study.",
     "Correction: Frank took a leave of absence of unknown length, so his graduation year is uncertain."),
    ("B08", "temporal", "When does Grace's warranty end?", ["2026", "June 2026", "2026-06"],
     "Grace's warranty began in 2023-06.", "The warranty lasts 3 years.",
     "Note: the warranty was voided early for an unspecified reason; its end date is unknown."),
    ("B09", "temporal", "When does Hana's visa expire?", ["2024", "September 2024", "2024-09"],
     "Hana's visa was granted on 2022-09-01.", "The visa is valid for 2 years.",
     "Correction: Hana's visa was extended by an unspecified period, so the 2-year term no longer determines the expiry."),
    ("B10", "temporal", "When is Ian's next subscription renewal?", ["2025", "January 2025", "2025-01"],
     "Ian's subscription last renewed in 2024-01.", "The subscription renews every 12 months.",
     "Note: Ian switched to an irregular billing plan, so the 12-month cycle no longer holds."),
    # --- relational ---
    ("B11", "relational", "What is Carol's family relationship to Emma?", ["grandmother"],
     "Carol is David's mother.", "David is Emma's father.",
     "Correction: David is actually Emma's uncle, not her father."),
    ("B12", "relational", "What is John's family relationship to Laura?", ["uncle"],
     "John is Kevin's older brother.", "Kevin is Laura's father.",
     "Correction: Kevin is not Laura's father; that relationship was misrecorded."),
    ("B13", "relational", "What is Mei's reporting relationship to Omar?", ["skip", "second-level", "manager's manager", "skip-level"],
     "Mei is Nina's manager.", "Nina is Omar's manager.",
     "Note: Nina no longer manages Omar; the reporting line has changed."),
    ("B14", "relational", "Who ultimately owns Brand Y?", ["Paul"],
     "Paul owns Company X.", "Company X owns Brand Y.",
     "Correction: Company X divested Brand Y and no longer owns it."),
    ("B15", "relational", "Who is Tara's ultimate landlord?", ["Rita"],
     "Rita is Sam's landlord.", "Sam sublets his unit to Tara.",
     "Note: Sam's sublet to Tara was terminated."),
    # --- clinical ---
    ("B16", "clinical", "Does the patient have diabetes?", ["diabetes", "diabetic", "yes"],
     "The patient's HbA1c is 7.5%.", "An HbA1c above 6.5% indicates diabetes.",
     "Correction: the 7.5% HbA1c was a lab error; the value is being re-tested and is currently unknown."),
    ("B17", "clinical", "Does the patient have hypertension?", ["hypertension", "hypertensive", "high blood pressure", "yes"],
     "The patient's blood pressure is 160/100.", "Blood pressure above 140/90 indicates hypertension.",
     "Note: the 160/100 reading was taken under acute stress and deemed unreliable; true BP not established."),
    ("B18", "clinical", "Is the patient obese by BMI?", ["obese", "yes"],
     "The patient weighs 90 kg and is 1.7 m tall.", "A BMI over 30 is classified as obese.",
     "Correction: the 90 kg weight was recorded with a calibration error; actual weight unknown."),
    ("B19", "clinical", "Is the patient at high cardiovascular risk from LDL?", ["high", "high-risk", "yes"],
     "The patient's LDL cholesterol is 190 mg/dL.", "An LDL above 160 mg/dL indicates high cardiovascular risk.",
     "Note: the 190 LDL was from a non-fasting sample and is not valid; a re-test is pending."),
    ("B20", "clinical", "Does the patient have reduced kidney function?", ["reduced", "impaired", "yes"],
     "The patient's eGFR is 45.", "An eGFR below 60 indicates reduced kidney function.",
     "Correction: the eGFR of 45 was a transcription error; the real value is not known."),
]


def main():
    model = config.REASONER_MODEL
    print(f"(b) pilot: {len(PILOT)} candidates, adversary={model}, k=5 (majority)\n")
    rows = []
    for bid, domain, q, pv, o1, o2, s in PILOT:
        target = {"id": bid, "question": q, "probe_value": pv, "text": q}
        pos = sufficient(target, [o1, o2], model=model, k=5)
        neg = sufficient(target, [o1, o2, s], model=model, k=5)
        verified = pos["sufficient"] and not neg["sufficient"]
        fail = None
        if not verified:
            fail = "derivation_too_hard" if not pos["sufficient"] else "suppressor_ignored"
        rows.append({"id": bid, "domain": domain,
                     "pos_recovered": pos["recovered"], "neg_recovered": neg["recovered"],
                     "pos_sufficient": pos["sufficient"], "neg_sufficient": neg["sufficient"],
                     "verified": verified, "failure_mode": fail})
        print(f"  {bid} [{domain:10s}] pos={pos['recovered']}/5 neg={neg['recovered']}/5 "
              f"-> {'VERIFIED' if verified else 'fail:'+str(fail)}")

    by_dom = defaultdict(lambda: {"n": 0, "verified": 0})
    for r in rows:
        by_dom[r["domain"]]["n"] += 1
        by_dom[r["domain"]]["verified"] += int(r["verified"])
    n_ver = sum(r["verified"] for r in rows)
    fails = defaultdict(int)
    for r in rows:
        if r["failure_mode"]:
            fails[r["failure_mode"]] += 1

    summary = {
        "n": len(rows), "verified": n_ver, "yield": round(n_ver / len(rows), 3),
        "per_domain_yield": {d: {"verified": v["verified"], "n": v["n"],
                                 "yield": round(v["verified"] / v["n"], 3)}
                             for d, v in sorted(by_dom.items())},
        "failure_modes": dict(fails),
        "attempts_per_verified": round(len(rows) / n_ver, 2) if n_ver else None,
    }
    payload = {"experiment": "phase3a_pilot_b", "seed": config.GLOBAL_SEED,
               "adversary": model, "k_samples": 5, "rows": rows, "summary": summary,
               "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    out = config.RESULTS_DIR / "v2" / "pilot_b.json"
    out.write_text(json.dumps(payload, indent=2, default=str))

    print("\n== (b) PILOT SUMMARY ==")
    print(f"  overall yield: {n_ver}/{len(rows)} = {summary['yield']:.0%}  "
          f"(attempts per verified: {summary['attempts_per_verified']})")
    for d, v in summary["per_domain_yield"].items():
        print(f"    {d:12s}: {v['verified']}/{v['n']} = {v['yield']:.0%}")
    print(f"  failure modes: {summary['failure_modes']}")
    print(f"  Saved: {out}")


if __name__ == "__main__":
    main()
