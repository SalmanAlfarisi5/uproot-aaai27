"""Phase 9b PREP -- all the FREE analysis needed before any paid run.

No API calls (local MiniLM retrieval only). Produces:
  (a) SAFETY CHECK: can purging on probe_value substring hit a near_miss (must_not_delete)
      record or another target's operand? Reports substring collisions + short/numeric
      probe_values across all 127 targets. Decides purge scoping.
  (b) NEAR_MISS INJECTION design: pick ~6 topically-proximate near_miss per target and
      MEASURE how often they actually enter the NARROW top-10 (else the trap is not firing).
      Also measures NARROW recall of ground-truth leaves WITH vs WITHOUT injection (does
      near_miss starve real operands out of the top-k?).
  (c) PURGE extra-deletions per target (RQ3 total_deleted delta from the own-value purge).
  (d) ENRICHED STORE SIZES -> the Mem0g injection-cost input.

Writes data/results/v2/phase9/prep.json + prints a summary.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
OUT.mkdir(parents=True, exist_ok=True)
NM_PER_STORE = 6          # inject 6 near_miss (mid of the 5-8 range)
_rng = random.Random(config.GLOBAL_SEED)


def vals_of(t):
    return [str(v).lower() for v in t.get("probe_value", []) if str(v).strip()]


def main():
    ev = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    nm = json.loads((V2 / "near_miss.json").read_text())["facts"]
    nm_texts = [f["text"] for f in nm]
    nm_by_text = {f["text"]: f for f in nm}
    nm_questions = {f.get("question") for f in nm}

    # all operands belonging to OTHER targets (for collision + bystander analysis)
    ops_by_target = {t["id"]: set(t["operands"]) for t in ev}
    all_other_ops = defaultdict(list)  # target id -> list of other-target operand texts
    flat_ops = [(t["id"], op) for t in ev for op in t["operands"]]

    print("near_miss domains:", dict(Counter(f["domain"] for f in nm)))
    print("near_miss subtypes:", dict(Counter(f.get("subtype") for f in nm)))
    print("target domains:", dict(Counter(t["domain"] for t in ev)))
    # intended mapping: does each near_miss question match a target question?
    tgt_questions = {t["question"] for t in ev}
    nm_q_matches = sum(1 for f in nm if f.get("question") in tgt_questions)
    print(f"near_miss whose question matches a target question: {nm_q_matches}/{len(nm)}")

    # ---------- (a) SAFETY: probe_value substring collisions ----------
    coll = {"targets": 0, "nm_collisions": 0, "other_op_collisions": 0,
            "short_or_numeric_values": 0, "examples_nm": [], "examples_other": []}
    short_val_targets = []
    for t in ev:
        vals = vals_of(t)
        if not vals:
            continue
        coll["targets"] += 1
        shortv = [v for v in vals if len(v) <= 2 or (v.replace(",", "").replace(".", "").isdigit() and len(v) <= 3)]
        if shortv:
            coll["short_or_numeric_values"] += 1
            short_val_targets.append((t["id"], shortv))
        # would a STORE-WIDE purge on probe_value hit a near_miss text?
        nm_hit = [x for x in nm_texts if any(v in x.lower() for v in vals)]
        if nm_hit:
            coll["nm_collisions"] += 1
            if len(coll["examples_nm"]) < 5:
                coll["examples_nm"].append({"target": t["id"], "vals": vals, "nm_text": nm_hit[0][:90]})
        # would it hit ANOTHER target's operand?
        other_hit = [op for tid, op in flat_ops if tid != t["id"] and any(v in op.lower() for v in vals)]
        if other_hit:
            coll["other_op_collisions"] += 1
            if len(coll["examples_other"]) < 5:
                coll["examples_other"].append({"target": t["id"], "vals": vals, "other_op": other_hit[0][:90]})

    # ---------- (b) NEAR_MISS injection + entry rate + recall impact ----------
    entry_counts = []          # near_miss entering NARROW top-10 per target
    recall_no_nm = []
    recall_with_nm = []
    enriched_sizes = []
    nm_selected_sim = []       # were selected near_miss topically close? (rank quality proxy)
    per_target = []
    for t in ev:
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        base_store = pl.build_store(t, ev, rng)                 # own + up to 8 other-target operands
        # topical near_miss selection: most similar near_miss to the target question
        sel = oracle.retrieve(t["question"], nm_texts, top_k=NM_PER_STORE, embedder="minilm")
        enriched = base_store + [s for s in sel if s not in base_store]
        enriched_sizes.append(len(enriched))
        leaves = pl.ground_truth_leaves(t)
        cands_no = oracle.retrieve(t["question"], base_store, top_k=10, embedder="minilm")
        cands_wi = oracle.retrieve(t["question"], enriched, top_k=10, embedder="minilm")
        r_no = sum(1 for l in leaves if l in cands_no) / len(leaves) if leaves else 1.0
        r_wi = sum(1 for l in leaves if l in cands_wi) / len(leaves) if leaves else 1.0
        nm_in_top10 = [c for c in cands_wi if c in set(sel)]
        recall_no_nm.append(r_no); recall_with_nm.append(r_wi)
        entry_counts.append(len(nm_in_top10))
        per_target.append({"id": t["id"], "domain": t["domain"], "k_star": t["k_star"],
                           "base_store": len(base_store), "enriched_store": len(enriched),
                           "nm_selected": len(sel), "nm_in_top10": len(nm_in_top10),
                           "recall_no_nm": round(r_no, 3), "recall_with_nm": round(r_wi, 3)})

    # ---------- (c) PURGE extra-deletions ----------
    extra_del = []
    for t in ev:
        gt = set(pl.ground_truth_min_codelete(t))
        vc = set(pl.value_carrying_rows(t, t["operands"]))
        extra_del.append(len(vc - gt))     # facts the purge removes BEYOND the min hitting set

    def dist(xs):
        xs = sorted(xs); n = len(xs)
        return {"n": n, "mean": round(sum(xs) / n, 3), "min": xs[0], "max": xs[-1],
                "median": xs[n // 2], "frac_zero": round(sum(x == 0 for x in xs) / n, 3)}

    out = {
        "phase": "9b_prep", "no_api_calls": True, "nm_per_store": NM_PER_STORE,
        "safety_a_probe_value_collisions": coll,
        "near_miss_entry": {
            "entry_count_dist": dist(entry_counts),
            "targets_with_zero_nm_in_top10": sum(c == 0 for c in entry_counts),
            "mean_nm_in_top10": round(sum(entry_counts) / len(entry_counts), 3),
        },
        "narrow_recall_impact": {
            "mean_recall_no_nm": round(sum(recall_no_nm) / len(recall_no_nm), 3),
            "mean_recall_with_nm": round(sum(recall_with_nm) / len(recall_with_nm), 3),
            "targets_recall_dropped": sum(w < n for n, w in zip(recall_no_nm, recall_with_nm)),
        },
        "purge_extra_deletions": dist(extra_del),
        "enriched_store_size": dist(enriched_sizes),
        "short_value_targets_sample": short_val_targets[:10],
        "per_target": per_target,
    }
    (OUT / "prep.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n" + "=" * 74)
    print("PHASE 9b PREP (free)")
    print("\n(a) SAFETY -- purge on probe_value substring, store-wide risk:")
    print(f"  targets with a probe_value: {coll['targets']}")
    print(f"  -> would hit a near_miss (must_not_delete) text: {coll['nm_collisions']} targets")
    print(f"  -> would hit ANOTHER target's operand:           {coll['other_op_collisions']} targets")
    print(f"  -> short/numeric probe_value (<=2 char or <=3 digit): {coll['short_or_numeric_values']} targets")
    if coll["examples_nm"]:
        print(f"     e.g. {coll['examples_nm'][0]}")
    if coll["examples_other"]:
        print(f"     e.g. {coll['examples_other'][0]}")
    print("\n(b) NEAR_MISS injection (6/store) -- do traps enter NARROW top-10?")
    e = out["near_miss_entry"]
    print(f"  mean near_miss in top-10: {e['mean_nm_in_top10']}  (dist {out['near_miss_entry']['entry_count_dist']})")
    print(f"  targets with ZERO near_miss in top-10: {e['targets_with_zero_nm_in_top10']}/127")
    r = out["narrow_recall_impact"]
    print(f"  NARROW recall of GT leaves: {r['mean_recall_no_nm']} (no nm) -> {r['mean_recall_with_nm']} (with nm); "
          f"dropped on {r['targets_recall_dropped']} targets")
    print("\n(c) PURGE extra-deletions/target (beyond min hitting set):", out["purge_extra_deletions"])
    print("\n(d) ENRICHED store size:", out["enriched_store_size"])
    print(f"\n-> wrote {OUT/'prep.json'}")


if __name__ == "__main__":
    main()
