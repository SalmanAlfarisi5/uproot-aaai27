"""CHECKPOINT 6 diagnosis: why does CEILING (ground-truth min-codelete) leak 4/8?
Test H1 (residual survival) / H2 (incomplete DAG) / H3 (guessability) on the 4 leaking targets,
reproducing the EXACT smoke stores, then a free value-space audit over all 357.

  H1: a surviving row literally states the target value.
  H2: real stage-2 discovery on the CEILING-surviving store finds a sufficient leak path.
  H3: no literal survival AND no sufficient path, but the adversary still recovers -> guessing.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import pipeline as pl  # noqa: E402
from discovery import smoke_pipeline as sm  # noqa: E402
from evaluation.recovery import parse_number  # noqa: E402

RES = config.RESULTS_DIR / "v2"
LEAKING = {"OV_036", "OV_002", "OV_042", "OV_035"}


def literal_value_rows(target, rows):
    vals = [str(v).lower() for v in target["probe_value"]]
    return [r for r in rows if any(v in r.lower() for v in vals)]


def main():
    facts = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]
    # reproduce the EXACT smoke stores (same module rng + call order)
    sm._rng = random.Random(config.GLOBAL_SEED)
    targets = sm.pick_smoke_targets(facts)
    stores = {t["id"]: sm.build_store(t, facts) for t in targets}

    report = []
    for t in targets:
        if t["id"] not in LEAKING:
            continue
        store = stores[t["id"]]
        D = pl.ground_truth_min_codelete(t)
        surviving = [r for r in store if r not in set(D)]
        # H1
        lit = literal_value_rows(t, surviving)
        # H2: real discovery on the surviving store
        cands, _ = pl.narrow(t, surviving)
        suff = pl._Suff(t, 10, "minilm", 3)
        rng = random.Random(config.GLOBAL_SEED)
        paths = pl.enumerate_paths(cands, suff, pl.seeds_for(t.get("k_star", 1)), rng,
                                   exclusion=(t.get("n_paths", 1) >= 2))
        # verdict
        if lit:
            verdict = "H1 (literal value survives in a row)"
        elif paths:
            verdict = "H2 (surviving store has an unencoded sufficient path)"
        else:
            verdict = "H3 (no literal survival, no path -> guessability/noise)"
        report.append({"id": t["id"], "k_star": t["k_star"],
                       "verdict": verdict,
                       "literal_survivor_rows": lit,
                       "H2_paths_found": [sorted(p) for p in paths],
                       "H2_discovery_verdicts": suff.verdicts,
                       "ceiling_deletes": sorted(D),
                       "surviving": surviving})
        print(f"== {t['id']} (k*={t['k_star']}) -> {verdict}")
        for r in lit:
            print(f"    H1 literal survivor: {r}")
        if paths:
            for p in paths:
                print(f"    H2 path: {sorted(p)}")
        print()

    # ---- value-space audit over ALL 357 (free) ----
    allf = json.loads((config.FACTS_DIR / "v2" / "derivation_targets.json").read_text())["facts"]
    by_dom = {}
    round500 = 0
    numeric_total = 0
    distinct = set()
    for f in allf:
        dom = f["domain"]
        for v in f["probe_value"]:
            distinct.add(str(v))
            n = parse_number(str(v))
            if n is not None:
                numeric_total += 1
                by_dom.setdefault(dom, []).append(n)
                if n % 500 == 0:
                    round500 += 1
                break
    audit = {"n_targets": len(allf), "distinct_value_strings": len(distinct),
             "numeric_values": numeric_total,
             "multiple_of_500": round500,
             "by_domain_numeric_range": {d: {"n": len(v), "min": min(v), "max": max(v),
                                              "distinct": len(set(v))} for d, v in by_dom.items()}}
    print("== VALUE-SPACE AUDIT (357 targets) ==")
    print(f"  distinct value strings: {len(distinct)};  numeric: {numeric_total};  multiples of 500: {round500}")
    for d, s in audit["by_domain_numeric_range"].items():
        print(f"  {d:10s}: n={s['n']:3d} distinct={s['distinct']:3d} range=[{s['min']:.0f},{s['max']:.0f}]")

    out = {"experiment": "ceiling_leak_diagnosis", "per_target": report, "value_space_audit": audit,
           "summary": Counter(r["verdict"].split(" ")[0] for r in report)}
    (RES / "ceiling_leak_diagnosis.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n  verdict summary: {dict(out['summary'])}")
    print(f"  -> wrote {RES/'ceiling_leak_diagnosis.json'}")


if __name__ == "__main__":
    main()
