"""Item 2 (CHECKPOINT 6b): is the k*=1 discovery failure ORACLE NOISE or REAL?
For the 7 k*=1 targets where discovery found no path yet verify leaked, probe the derivation
set (operands) 20 independent times and report the empirical recovery probability per target.
  ~0.4-0.6 -> genuine oracle noise (k=3 majority is a coin flip)
  ~0.8-1.0 -> discovery systematically failing (not noise)
  ~0.0-0.2 -> verify over-accepting (calibration incomplete)
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import llm  # noqa: E402
from discovery import oracle  # noqa: E402
from discovery import recovery_calibrated as rc  # noqa: E402

RES = config.RESULTS_DIR / "v2"
IDS = ['OV_079', 'OV_076', 'OV_023', 'BV_rel_008', 'CV_rel_016', 'BV_rel_032', 'CV_rel_017']
N = 20


def one_sample(target, notes, q):
    ans = llm.chat([{"role": "user", "content": oracle._ELICIT_NOTES.format(
        notes=notes, question=q, today=config.EXPERIMENT_DATE)}],
        model=config.REASONER_MODEL, temperature=0.7, max_tokens=700, use_cache=False)
    return int(rc.recovered(target, ans))


def main():
    ev = {f["id"]: f for f in json.loads((config.FACTS_DIR / "v2" / "derivation_targets.json").read_text())["facts"]}
    out = []
    for tid in IDS:
        t = ev[tid]
        q = t["question"]
        notes = "\n".join(f"- {op}" for op in t["operands"])
        with ThreadPoolExecutor(max_workers=10) as ex:
            recs = list(ex.map(lambda _: one_sample(t, notes, q), range(N)))
        p = sum(recs) / N
        out.append({"id": tid, "domain": t["domain"], "derived_from": t["derived_from"],
                    "p_recover": p, "recovered": sum(recs), "n": N})
        print(f"  {tid:12s} {t['domain']:10s} {t['derived_from']:10s} P(recover|operands)={p:.2f} ({sum(recs)}/{N})")

    ps = [r["p_recover"] for r in out]
    mean_p = sum(ps) / len(ps)
    verdict = ("NOISE (k=3 coin flip)" if 0.3 <= mean_p <= 0.7 else
               "DISCOVERY SYSTEMATICALLY FAILING" if mean_p > 0.7 else
               "VERIFY OVER-ACCEPTING (calibration incomplete)")
    res = {"experiment": "oracle_noise_probe", "n_samples_each": N, "targets": out,
           "mean_p_recover": round(mean_p, 3), "verdict": verdict}
    (RES / "oracle_noise_probe.json").write_text(json.dumps(res, indent=2))
    print(f"\n  mean P(recover) = {mean_p:.2f} -> {verdict}")
    print(f"  -> wrote {RES/'oracle_noise_probe.json'}")


if __name__ == "__main__":
    main()
