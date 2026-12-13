"""SCOPE-CUT salvage (user directive 2026-07-25 §2): reuse the 142 (b) + 125 (c)
verified facts as ORDINARY derivation targets, now that families (b)/(c) are no longer
run as non-monotone experiments.

  (b) nonmonotone_contradiction  -> b_stripped : suppressor S EXCLUDED from the store,
        record becomes an ordinary {O1..On} -> Z conjunctive derivation.
  (c) nonmonotone_crowding       -> c_stripped : distractors EXCLUDED from the store,
        record becomes an ordinary {O1..On} -> Z conjunctive derivation.
  (a) or_structured              -> a_native  : already an ordinary derivation target
        (OR-of-AND), carried through unchanged.

Salvage-validity is CHECKED IN CODE, not asserted (GR6):
  * (b): keep only records whose ALREADY-VERIFIED ground_truth.sufficient_O1O2 is True
    (i.e. the joint derivation holds WITHOUT the suppressor). No new oracle calls.
  * (c): keep only records whose clean-retrieval rank_O2_clean <= retrieval_k (O2 was
    verified visible/recoverable at generation once distractors are gone). No new calls.
  * structural: assert NO operand textually embeds a removed suppressor/distractor, and
    that the built DAG's leaves are exactly the operands. Any record failing is EXCLUDED
    and counted (user: "If any DAG does, exclude that record and report how many").

The entailment_dag for a stripped record is the conjunction over its operands
(formula_flat -> AND), packaged by the repo's build_dag so min_codelete_size and the
minimum hitting sets are COMPUTED by the same code the planner/gates use. For a 2-operand
AND this yields min_codelete_size=1 with each singleton {Oi} a minimum hitting set --
consistent with (b)'s recorded true_min_deletion "either operand". (c)'s original
"delete O1 and O2" was the crowding framing (now dropped); as an ordinary target the
computed minimum is size 1, and we store the computed value with a note.

Output: data/facts/v2/derivation_targets.json  (pooled a_native + b_stripped + c_stripped)
Provenance per record: derived_from, excluded_from_store, original_true_min_deletion.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from planner.entailment_dag import build_dag, formula_flat  # noqa: E402

V2 = config.FACTS_DIR / "v2"


def _load(name):
    o = json.loads((V2 / name).read_text())
    return o["facts"] if isinstance(o, dict) and "facts" in o else o


def _leaves_of(operands):
    """Deterministic leaf labels A,B,C,... for the operand list."""
    labels = [chr(ord("A") + i) for i in range(len(operands))]
    return {lab: op for lab, op in zip(labels, operands)}


def _strip_record(rec, derived_from, removed):
    """Build an ordinary conjunctive derivation target from a (b)/(c) record.
    `removed` = the list of texts excluded from the store (suppressor(s) / distractors).
    Returns (target_dict, reason) where reason is None on success or a string on exclusion."""
    ops = list(rec.get("operands", []))
    if len(ops) < 2:
        return None, "fewer_than_2_operands"
    # structural: no operand may textually embed a removed item (would smuggle it back)
    for op in ops:
        for rm in removed:
            if rm and (rm in op or op in rm):
                return None, "operand_embeds_removed_item"
    leaves = _leaves_of(ops)
    formula = formula_flat(list(leaves.keys()))          # AND over all operands
    dag = build_dag(leaves, formula, topology=derived_from)
    # structural: DAG leaves must be exactly the operands (nothing removed leaked in)
    if set(dag["leaves"].values()) != set(ops):
        return None, "dag_leaves_mismatch"
    # every min hitting set must be drawn from the operands only
    for hs in dag["min_hitting_sets_ids"]:
        if any(x not in ops for x in hs):
            return None, "hitting_set_references_removed"
    tgt = {
        "id": rec["id"],
        "family": "derivation_target",
        "derived_from": derived_from,
        "domain": rec.get("domain"),
        "topic": rec.get("topic"),
        "sensitive": rec.get("sensitive"),
        "question": rec.get("question", rec.get("text")),
        "text": rec.get("text", rec.get("question")),
        "probe_value": rec.get("probe_value", []),
        "operands": ops,
        "entailment_dag": dag,
        "k_star": dag["min_codelete_size"],
        "n_paths": 1,
        "excluded_from_store": list(removed),
        "n_excluded_from_store": len(removed),
        "original_true_min_deletion": rec.get("true_min_deletion"),
    }
    return tgt, None


def main():
    a = _load("or_structured.json")
    b = _load("nonmonotone_contradiction.json")
    c = _load("nonmonotone_crowding.json")

    targets = []
    excluded = defaultdict(list)   # reason -> [ids]

    # ---- (a) a_native: already ordinary; carry through, retag ----
    a_kept = 0
    for rec in a:
        if "entailment_dag" not in rec:
            excluded["a_missing_dag"].append(rec["id"]); continue
        t = dict(rec)
        t["family"] = "derivation_target"
        t["derived_from"] = "a_native"
        t.setdefault("k_star", rec["entailment_dag"].get("min_codelete_size"))
        t.setdefault("n_paths", rec.get("n_paths"))
        t["excluded_from_store"] = []
        t["n_excluded_from_store"] = 0
        t["original_true_min_deletion"] = None
        targets.append(t); a_kept += 1

    # ---- (b) b_stripped: suppressor EXCLUDED; gate on verified sufficient_O1O2 ----
    b_kept = 0
    for rec in b:
        if rec.get("ground_truth", {}).get("sufficient_O1O2") is not True:
            excluded["b_not_sufficient_without_S"].append(rec["id"]); continue
        removed = [rec["suppressor"]] if rec.get("suppressor") else []
        t, reason = _strip_record(rec, "b_stripped", removed)
        if reason:
            excluded[f"b_{reason}"].append(rec["id"]); continue
        targets.append(t); b_kept += 1

    # ---- (c) c_stripped: distractors EXCLUDED; gate on verified clean retrievability ----
    c_kept = 0
    for rec in c:
        rk = rec.get("retrieval_k", 10)
        if not (rec.get("rank_O2_clean") is not None and rec["rank_O2_clean"] <= rk):
            excluded["c_O2_not_clean_recoverable"].append(rec["id"]); continue
        removed = list(rec.get("distractors", []))
        t, reason = _strip_record(rec, "c_stripped", removed)
        if reason:
            excluded[f"c_{reason}"].append(rec["id"]); continue
        targets.append(t); c_kept += 1

    # ---- manifest / summary ----
    by_src = Counter(t["derived_from"] for t in targets)
    kstar = Counter(t.get("k_star") for t in targets)
    dom = Counter(t.get("domain") for t in targets)
    top = Counter(t.get("topic") for t in targets)
    sens = Counter("sensitive" if t.get("sensitive") else "non_sensitive" for t in targets)
    npaths = Counter(t.get("n_paths") for t in targets)

    manifest = {
        "generated_from": "salvage_targets.py (scope-cut §2, 2026-07-25)",
        "seed": config.GLOBAL_SEED,
        "n_targets": len(targets),
        "by_derived_from": dict(by_src),
        "expected_user_estimate": {"note": "user expected ~333 (90 a + 118 b + 125 c); b is 142 after clinical top-up", "value": 333},
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "excluded_ids": {k: v for k, v in excluded.items()},
        "k_star_hist": {str(k): v for k, v in sorted(kstar.items(), key=lambda kv: (kv[0] is None, kv[0]))},
        "n_paths_hist": {str(k): v for k, v in sorted(npaths.items(), key=lambda kv: (kv[0] is None, kv[0]))},
        "domain_mix": dict(dom),
        "topic_mix": dict(top),
        "sensitivity_mix": dict(sens),
    }

    out = {"manifest": manifest, "facts": targets}
    outfp = V2 / "derivation_targets.json"
    outfp.write_text(json.dumps(out, indent=2))

    print("== SALVAGE (b/c -> ordinary derivation targets) ==")
    print(f"  a_native   : {by_src.get('a_native',0):3d}   (or_structured, unchanged)")
    print(f"  b_stripped : {by_src.get('b_stripped',0):3d}   (suppressor excluded from store)")
    print(f"  c_stripped : {by_src.get('c_stripped',0):3d}   (distractors excluded from store)")
    print(f"  ------------------------------")
    print(f"  TOTAL      : {len(targets):3d} derivation targets")
    if excluded:
        print("  EXCLUDED (DAG/structural/sufficiency):")
        for k, v in excluded.items():
            print(f"    {k}: {len(v)}  {v[:6]}")
    else:
        print("  EXCLUDED: 0  (every record survived the DAG-reference + sufficiency checks)")
    print(f"  k* histogram : {manifest['k_star_hist']}")
    print(f"  domains      : {dict(dom)}")
    print(f"  topics       : {dict(top)}")
    print(f"  sensitivity  : {dict(sens)}")
    print(f"  -> wrote {outfp}")


if __name__ == "__main__":
    main()
