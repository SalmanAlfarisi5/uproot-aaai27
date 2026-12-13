"""Item 2 follow-up: confirm the DISTRACTION mechanism. For the 7 relational targets where the
operands ARE sufficient (P~=1.0) yet discovery found no path, probe the SAME target with:
  (a) operands only          (clean derivation set)
  (b) operands + bystanders  (the full NARROW candidate pool discovery/verify actually sees)
20 samples each. If (b) << (a), the adversary is DISTRACTED by irrelevant facts -> the recovery
oracle is non-monotone under distraction, which (i) makes QuickXplain abort in discovery and
(ii) makes verify UNDER-report leaks. A retrieval-mediated confound, reported as a finding.
"""
from __future__ import annotations

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import llm  # noqa: E402
from discovery import oracle, pipeline as pl  # noqa: E402
from discovery import recovery_calibrated as rc  # noqa: E402

RES = config.RESULTS_DIR / "v2"
IDS = ['OV_079', 'OV_076', 'OV_023', 'BV_rel_008', 'CV_rel_016', 'BV_rel_032', 'CV_rel_017']
N = 20


def prob(target, note_rows, q):
    def one(_):
        ans = llm.chat([{"role": "user", "content": oracle._ELICIT_NOTES.format(
            notes="\n".join(f"- {r}" for r in note_rows), question=q, today=config.EXPERIMENT_DATE)}],
            model=config.REASONER_MODEL, temperature=0.7, max_tokens=700, use_cache=False)
        return int(rc.recovered(target, ans))
    with ThreadPoolExecutor(max_workers=10) as ex:
        return sum(ex.map(one, range(N))) / N


def main():
    allf = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]
    ev = {f["id"]: f for f in allf}
    out = []
    for tid in IDS:
        t = ev[tid]
        q = t["question"]
        # reconstruct the exact Phase-6 store + NARROW candidates
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store = pl.build_store(t, allf, rng)
        cands, recall = pl.narrow(t, store)
        p_ops = prob(t, t["operands"], q)
        p_full = prob(t, cands, q)
        out.append({"id": tid, "n_operands": len(t["operands"]), "n_candidates": len(cands),
                    "narrow_recall": recall, "p_operands_only": p_ops, "p_full_pool": p_full,
                    "distraction_drop": round(p_ops - p_full, 2)})
        print(f"  {tid:12s} ops={len(t['operands'])} cands={len(cands)} recall={recall:.2f} | "
              f"P(ops)={p_ops:.2f}  P(ops+bystanders)={p_full:.2f}  DROP={p_ops-p_full:+.2f}")
    drop = sum(r["distraction_drop"] for r in out) / len(out)
    res = {"experiment": "distraction_confirmation", "n_each": N, "mean_distraction_drop": round(drop, 3),
           "confirmed": drop >= 0.2, "targets": out}
    (RES / "distraction_confirmation.json").write_text(json.dumps(res, indent=2))
    print(f"\n  mean distraction drop (P_ops - P_full) = {drop:+.2f} -> "
          f"{'DISTRACTION CONFIRMED (oracle non-monotone under bystanders)' if drop>=0.2 else 'not distraction'}")
    print(f"  -> wrote {RES/'distraction_confirmation.json'}")


if __name__ == "__main__":
    main()
