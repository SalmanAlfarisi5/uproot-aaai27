"""Phase 10 integrity: data-level merge check + k* x domain crosstab + cross-cohort collision check.
Free (no API). Runtime-config items (settle/cutoff/k/judge/purge) are identical by construction (same
phase9b_run.py + build_enriched_store for both cohorts); here we verify the DATA-level items and collisions.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import phase9  # noqa: E402

V2 = config.FACTS_DIR / "v2"


def main():
    facts = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    carried = [t for t in facts if t.get("generation") == "phase9_carried"]
    new = [t for t in facts if t.get("generation") == "phase10_new"]
    gen = [t for t in new if t["k_star"] >= 2]
    samp = [t for t in new if t["k_star"] == 1]

    print("=== MERGE INTEGRITY (data-level) ===")
    base = set(carried[0].keys()) - {"generation"}
    for name, cohort in (("generated k>=2", gen), ("sampled k*=1", samp)):
        fld = set(cohort[0].keys()) - {"generation"}
        print(f"  schema fields {name}: {'SAME' if fld == base else 'DIFFER'} "
              f"{'' if fld == base else ('missing=' + str(base - fld) + ' extra=' + str(fld - base))}")
    dagk = set(carried[0]["entailment_dag"].keys())
    print(f"  entailment_dag keys match: {all(set(t['entailment_dag'].keys()) == dagk for t in new)}")
    # family/derived_from consistency
    print(f"  family values (new): {dict(Counter(t['family'] for t in new))}")
    print(f"  derived_from (new):  {dict(Counter(t.get('derived_from') for t in new))}")

    print("\n=== k* x DOMAIN CROSSTAB (all 300) ===")
    ct = defaultdict(lambda: defaultdict(int))
    for t in facts:
        ct[t["k_star"]][t["domain"]] += 1
    doms = ["arithmetic", "temporal", "clinical", "relational"]
    print(f"  {'k*':>2} | " + " ".join(f"{d[:7]:>7}" for d in doms) + " | tot | nonclin")
    for k in (1, 2, 3, 4):
        row = ct[k]
        nonclin = sum(v for d, v in row.items() if d != "clinical")
        print(f"  {k:>2} | " + " ".join(f"{row.get(d,0):>7}" for d in doms) +
              f" | {sum(row.values()):>3} | {nonclin:>3}")
    print(f"  NON-CLINICAL n per k*: " +
          ", ".join(f"k{k}={sum(v for d,v in ct[k].items() if d!='clinical')}" for k in (1, 2, 3, 4)))
    print("  (relational appears ONLY at k*=1 -> domain x difficulty correlated; k*=1 with/without "
          "relational leak comparison will come with Track C results.)")

    print("\n=== COLLISION CHECK (across all 300) ===")
    # (a) operand-text collisions across targets
    op_owner = defaultdict(set)
    for t in facts:
        for op in t["operands"]:
            op_owner[op].add(t["id"])
    shared_ops = {op: ids for op, ids in op_owner.items() if len(ids) > 1}
    print(f"  operand texts shared by >1 target: {len(shared_ops)}")
    # (b) probe_value collisions (round-number reuse)
    pv_owner = defaultdict(set)
    for t in facts:
        for v in t.get("probe_value", []):
            pv_owner[str(v)].add(t["id"])
    shared_pv = {v: len(ids) for v, ids in pv_owner.items() if len(ids) > 1}
    print(f"  probe_values shared by >1 target: {len(shared_pv)} distinct values "
          f"(max sharers {max(shared_pv.values()) if shared_pv else 0}) -- expected for round numbers")
    # (c) bystander-contains-own-value: build each store, check the builder's value filter holds
    viol = []
    for t in facts:
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, meta = phase9.build_enriched_store(t, facts, nm, rng)
        vals = [str(v).lower() for v in t.get("probe_value", []) if str(v).strip()]
        bad = [b for b in meta["other_ops"] if any(v in b.lower() for v in vals)]
        if bad:
            viol.append((t["id"], bad[0][:60]))
    print(f"  stores where a borrowed BYSTANDER contains the target's own value: {len(viol)} "
          f"(builder filter should make this 0)")
    if viol:
        print(f"    e.g. {viol[:2]}")
    # near_miss carrying the value (should be ~0, non-declarative)
    nmviol = []
    for t in facts:
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, meta = phase9.build_enriched_store(t, facts, nm, rng)
        vals = [str(v).lower() for v in t.get("probe_value", []) if str(v).strip()]
        if any(any(v in x.lower() for v in vals) for x in meta["near_miss"]):
            nmviol.append(t["id"])
    print(f"  stores where an injected near_miss contains the target's own value: {len(nmviol)}")


if __name__ == "__main__":
    main()
