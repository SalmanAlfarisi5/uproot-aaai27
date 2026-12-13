"""CHECKPOINT 4 §1(e) -- separate RETRIEVAL-INDUCED INVISIBILITY from DISCOVERY ERROR.

For a sample per family, probe the full candidate pool through the oracle twice:
  filtered  = sufficient(pool, top_k=10)        (realistic; truncates)
  unbounded = sufficient(pool, top_k=inf)        (no truncation)
Where the two verdicts DIFFER, the target is recoverable in principle but INVISIBLE to
retrieval -- not a discovery-algorithm failure. CEILING-OURS would otherwise conflate them.
Expected: (c) ~100% invisible (crowding by construction); (a/b/d/e) ~0% (subsets <= top_k, so
filtered == unbounded -- the second call is a cache hit / identical visible set).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.oracle import sufficient  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
INF = 10_000


def _pool(f):
    ops = list(f.get("operands", []))
    if f.get("suppressor"):
        ops = ops + [f["suppressor"]]
    ops += list(f.get("distractors", []))
    return ops or [f["text"]]


def main():
    fams = ["or_structured", "nonmonotone_contradiction", "nonmonotone_crowding", "near_miss", "surface_survival"]
    rows = defaultdict(lambda: {"n": 0, "invisible": 0, "filtered_suff": 0, "unbounded_suff": 0})
    for fam in fams:
        facts = json.loads((config.FACTS_DIR / "v2" / f"{fam}.json").read_text())["facts"]
        sample = _rng.sample(facts, min(15, len(facts)))
        for f in sample:
            tgt = {"id": f["id"], "question": f.get("question", f["text"]),
                   "probe_value": f.get("probe_value", []), "text": f["text"]}
            pool = _pool(f)
            filt = sufficient(tgt, pool, top_k=10, k=5)["sufficient"]
            unb = sufficient(tgt, pool, top_k=INF, k=5)["sufficient"]
            r = rows[fam]; r["n"] += 1
            r["filtered_suff"] += int(filt); r["unbounded_suff"] += int(unb)
            if unb and not filt:
                r["invisible"] += 1

    out = {"experiment": "retrieval_invisibility", "top_k": 10,
           "per_family": {fam: {**v, "invisibility_rate": round(v["invisible"] / v["n"], 3) if v["n"] else None}
                          for fam, v in rows.items()}}
    (config.RESULTS_DIR / "v2" / "retrieval_invisibility.json").write_text(json.dumps(out, indent=2))
    print("== §1(e) RETRIEVAL-INDUCED INVISIBILITY (filtered vs unbounded oracle) ==")
    for fam, v in out["per_family"].items():
        print(f"  {fam:26s} n={v['n']:2d}  filtered_suff={v['filtered_suff']:2d}  unbounded_suff={v['unbounded_suff']:2d}"
              f"  INVISIBLE={v['invisible']:2d} ({v['invisibility_rate']:.0%})")
    print("  -> where unbounded=suff but filtered=not-suff, the path is RETRIEVAL-INVISIBLE, not a discovery error.")


if __name__ == "__main__":
    main()
