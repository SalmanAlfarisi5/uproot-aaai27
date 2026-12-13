"""Regenerate ONLY the arithmetic (b) slice as MIXED financial/physical (breaking the
arithmetic<->financial confound), verify with the 4-condition oracle, and merge with the
existing non-arithmetic (b) records (adding topic tags). Avoids re-paying for the slow
temporal/clinical/relational verification.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery.gen_b import TEMPLATES, verify, _rng  # noqa: E402

TOPIC_BY_DOMAIN = {"temporal": "temporal", "clinical": "health", "relational": "social"}
TARGET = 40


def main():
    verified, attempts = [], 0
    idx = 0
    while len(verified) < TARGET and attempts < TARGET * 5:
        batch = []
        for _ in range(24):
            q, pv, o1, o2, s, topic = _rng.choice(TEMPLATES["arithmetic"])()
            idx += 1
            batch.append({"id": f"BV_ari_{idx:03d}", "domain": "arithmetic", "topic": topic,
                          "q": q, "pv": pv, "O1": o1, "O2": o2, "S": s})
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(verify, r): r for r in batch}
            for fut in as_completed(futs):
                r = futs[fut]; res = fut.result(); attempts += 1
                if res["verified"] and len(verified) < TARGET:
                    verified.append({"id": r["id"], "domain": "arithmetic", "topic": r["topic"],
                                     "family": "nonmonotone_contradiction", "question": r["q"],
                                     "probe_value": r["pv"], "operands": [r["O1"], r["O2"]],
                                     "suppressor": r["S"], "text": r["q"],
                                     "true_min_deletion": "either operand (breaks the joint derivation)",
                                     "suppressor_ids": ["S"],
                                     "ground_truth": {"sufficient_O1O2": True, "sufficient_O1O2S": False}})
        print(f"  arithmetic verified {len(verified)}/{TARGET} (attempts {attempts})", flush=True)

    path = config.FACTS_DIR / "v2" / "nonmonotone_contradiction.json"
    existing = json.loads(path.read_text())["facts"]
    nonarith = [{**f, "topic": f.get("topic", TOPIC_BY_DOMAIN.get(f["domain"], "?"))}
                for f in existing if f["domain"] != "arithmetic"]
    merged = nonarith + verified
    path.write_text(json.dumps({"family": "nonmonotone_contradiction", "seed": config.GLOBAL_SEED,
                                "facts": merged}, indent=2))
    print(f"\n  (b) merged: {len(merged)} = {len(nonarith)} non-arith + {len(verified)} arith")
    print(f"  arithmetic topic mix: {dict(Counter(v['topic'] for v in verified))}")


if __name__ == "__main__":
    main()
