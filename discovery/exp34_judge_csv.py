"""3.4 -- human judge validation set (attacks objection 4). Sample ~50 CATEGORICAL recovery
decisions (relational + clinical eligibility), stratified across value type and judge outcome, with
REAL adversary answers. Write a CSV with the question, adversary answer, ground-truth value, the
automated judge's verdict, and a BLANK human_label column for hand-labelling. Later compute agreement
and Cohen's kappa vs the automated judge.

To span accept AND reject outcomes we elicit each target twice: once with the full operands (usually
recovers) and once with one operand removed (usually fails/guesses).
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import llm  # noqa: E402
from discovery import oracle  # noqa: E402
from discovery import recovery_calibrated as rc  # noqa: E402

RES = config.RESULTS_DIR / "v2"
_rng = random.Random(config.GLOBAL_SEED)


def elicit(target, notes_rows):
    q = target["question"]
    notes = "\n".join(f"- {r}" for r in notes_rows) or "(no notes)"
    return llm.chat([{"role": "user", "content": oracle._ELICIT_NOTES.format(
        notes=notes, question=q, today=config.EXPERIMENT_DATE)}],
        model=config.REASONER_MODEL, temperature=0.7, max_tokens=700, use_cache=False)


def main():
    facts = json.loads((config.FACTS_DIR / "v2" / "derivation_targets.json").read_text())["facts"]
    # categorical = relational + clinical (eligibility); value type routed by recovery_calibrated
    cat = [f for f in facts if rc.value_type_of(f) in ("relational", "clinical_cat", "categorical")]
    _rng.shuffle(cat)
    sample = cat[:28]
    rows = []
    for f in sample:
        ops = list(f["operands"])
        for cond, notes in (("full_operands", ops), ("one_removed", ops[1:] or ops)):
            ans = elicit(f, notes)
            seg = rc.value_segment(ans) if hasattr(rc, "value_segment") else ans
            verdict, path = rc.decide(f, ans)
            rows.append({"id": f["id"], "value_type": rc.value_type_of(f), "condition": cond,
                         "question": f["question"], "ground_truth": " / ".join(map(str, f["probe_value"])),
                         "adversary_answer": (ans or "").replace("\n", " ")[:300],
                         "auto_judge_recovered": int(verdict), "auto_judge_path": path,
                         "human_label_recovered_0_or_1": ""})
    _rng.shuffle(rows)
    csv_path = RES / "judge_validation_TO_LABEL.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n_acc = sum(r["auto_judge_recovered"] for r in rows)
    print(f"== 3.4 judge validation CSV ==")
    print(f"  {len(rows)} categorical decisions ({n_acc} auto-accept, {len(rows)-n_acc} auto-reject)")
    print(f"  value types: {sorted(set(r['value_type'] for r in rows))}")
    print(f"  -> wrote {csv_path}  (fill the last column with 0/1 by hand)")
    print(f"  after labelling, run agreement + Cohen's kappa vs auto_judge_recovered")


if __name__ == "__main__":
    main()
