"""CHECKPOINT 8 free analyses (no LLM):
  A. NARROW cutoff sweep {10,20,40,80} at store=2000: dense vs BM25 vs fused recall@k -- is
     "retrieval-bound" real or a cutoff-of-10 artifact? Which component fails?
  B. Wilson CIs on the 6b leak numbers + Zep n=8; the provenance counterfactual (cost if ENUMERATE
     collapses to a lineage lookup).
  C. ESCALATE circularity: how many targets kept at A2, and with what verify margin (bare 0/9 vs
     borderline) -> bound the false-negative-adjusted leak.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import config  # noqa: E402
from discovery import oracle, pipeline as pl  # noqa: E402
from discovery import run_phase6b as p6b  # noqa: E402

RES = config.RESULTS_DIR / "v2"
ev = {f["id"]: f for f in json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]}


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


# ---------- A. NARROW cutoff sweep ----------
def recall_sweep():
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(config.EMBED_MODEL)
    pool = p6b.filler_pool()
    rng = random.Random(config.GLOBAL_SEED)
    tg = [f for f in ev.values() if f["k_star"] >= 2]
    rng.shuffle(tg); tg = tg[:20]
    Ks = [10, 20, 40, 80]
    acc = {m: {k: [] for k in Ks} for m in ("dense", "bm25", "fused")}
    for t in tg:
        store = p6b.build_sized_store(t, 2000, pool)
        ops = set(t["operands"])
        q = t["question"]
        E = emb.encode([q] + store, convert_to_numpy=True)
        qv = E[0] / (np.linalg.norm(E[0]) + 1e-9)
        cv = E[1:] / (np.linalg.norm(E[1:], axis=1, keepdims=True) + 1e-9)
        dense_order = list(np.argsort(-(cv @ qv)))
        bm = BM25Okapi([s.lower().split() for s in store])
        bm_order = list(np.argsort(-bm.get_scores(q.lower().split())))
        # RRF fuse
        rrf = defaultdict(float)
        for rank, i in enumerate(dense_order):
            rrf[i] += 1 / (60 + rank)
        for rank, i in enumerate(bm_order):
            rrf[i] += 1 / (60 + rank)
        fused_order = [i for i, _ in sorted(rrf.items(), key=lambda kv: -kv[1])]
        for k in Ks:
            for name, order in (("dense", dense_order), ("bm25", bm_order), ("fused", fused_order)):
                topk = {store[i] for i in order[:k]}
                acc[name][k].append(len(ops & topk) / len(ops))
    return {m: {str(k): round(sum(v) / len(v), 3) for k, v in acc[m].items()} for m in acc}


# ---------- B. CIs + provenance counterfactual ----------
def cis_and_provenance():
    d6b = json.loads((RES / "phase6b_scale.json").read_text())["by_size"]
    leak_ci = {}
    for size, a in d6b.items():
        n = a["n"]; k = round(a["leak_rate"] * n)
        leak_ci[size] = {"leak": a["leak_rate"], "n": n, "wilson95": wilson(k, n), "recall@k": a["narrow_recall"]}
    zep = {"rate": 0.75, "n": 8, "wilson95": wilson(6, 8)}
    # provenance counterfactual from Phase 6 per-method calls
    p6 = json.loads((RES / "phase6_results.json").read_text())["rows"]
    nc = [r for r in p6 if r["domain"] != "clinical"]
    disc = sum(r["methods"]["OURS"]["discovery_calls"] for r in nc) / len(nc)
    verify = sum(r["methods"]["OURS"]["verify"]["verify_calls"] for r in nc) / len(nc)
    return {"leak_6b_wilson": leak_ci, "zep_n8_wilson": zep,
            "provenance_counterfactual": {
                "mean_OURS_total": round(disc + verify, 1), "mean_ENUMERATE_stage2": round(disc, 1),
                "mean_VERIFY": round(verify, 1),
                "OURS_cost_if_ENUMERATE_is_lineage_lookup": round(verify, 1),
                "reduction": f"{round(100*disc/(disc+verify))}% of OURS cost is the ENUMERATE stage; with write-time derivation provenance it collapses to a lookup -> OURS ~= verify only",
                "recommendation": "black-box discovery is retrieval-bound at scale (recall@k 1.0->0.49); therefore memory systems should maintain derivation provenance at write time, which also removes ENUMERATE's dominant cost"}}


# ---------- C. ESCALATE circularity ----------
def escalate_bound():
    p6 = json.loads((RES / "phase6_results.json").read_text())["rows"]
    nc = [r for r in p6 if r["domain"] != "clinical"]
    kept = []   # targets ESCALATE keeps at A2 (A2 did not leak)
    for r in nc:
        a2 = r["methods"]["A2"]
        if not (a2["verify"]["max_rate"] > 0):
            # margin: total recoveries across the 3 probe types x n_samples
            per = a2["verify"]["per_type_recovery"]
            kept.append({"id": r["id"], "k_star": r["k_star"], "max_rate": a2["verify"]["max_rate"],
                         "sum_recoveries": round(sum(per.values()) * 3)})   # rates x 3 samples
    n_kept = len(kept)
    # A2 no-leak verdict = 0 recoveries across all 9 samples (max_rate=0). Borderline = any type at 1/3.
    borderline = [k for k in kept if k["sum_recoveries"] > 0]
    # false-negative bound: a 0/9 no-leak, if the value is derivable at the DISTRACTED rate p~0.6,
    # has P(all 9 miss) = (1-0.6)^~ per independent sample; with 3 types x3 = up to 9 draws
    p_distract = 0.6
    fn_per_target = (1 - p_distract) ** 3   # conservative: 3 effective independent probe types
    est_fn = round(n_kept * fn_per_target)
    from json import loads as _l
    esc = _l((RES / "checkpoint7_free.json").read_text())["item3_escalate_policy"]["reweighted"]["leak"]
    return {"n_escalate_kept_at_A2": n_kept, "kept_all_zero_of_9": n_kept - len(borderline),
            "borderline_nonzero": len(borderline),
            "escalate_raw_leak": esc,
            "fn_model": {"assumed_distracted_p_recover": p_distract, "fn_prob_per_0of9_target": round(fn_per_target, 3),
                         "est_false_negatives_among_kept": est_fn,
                         "adjusted_leak_upper": round(esc + est_fn / len(nc), 3)},
            "note": "verify's leak verdict is max_rate>0 (ANY of 9 samples), NOT a 2-of-3 majority, so A2 no-leaks are 0/9 (strong), not coin-flips; the FN bound is a worst-case at the distracted rate. A ~$1 k=5 validation on the kept targets would tighten it."}


def main():
    out = {"checkpoint": "8_free"}
    print("== A. NARROW cutoff recall sweep (store=2000, 20 targets k*>=2) ==", flush=True)
    out["A_recall_sweep"] = recall_sweep()
    for m, d in out["A_recall_sweep"].items():
        print(f"  {m:6s}: " + " ".join(f"@{k}={v}" for k, v in d.items()))
    out["B_cis_provenance"] = cis_and_provenance()
    print("\n== B. Wilson CIs + provenance ==")
    for s, c in out["B_cis_provenance"]["leak_6b_wilson"].items():
        print(f"  size={s}: leak={c['leak']} 95%{c['wilson95']} (n={c['n']}) recall@k={c['recall@k']}")
    print(f"  zep n=8: 0.75 95%{out['B_cis_provenance']['zep_n8_wilson']['wilson95']}")
    print(f"  provenance: {out['B_cis_provenance']['provenance_counterfactual']['reduction']}")
    out["C_escalate_bound"] = escalate_bound()
    c = out["C_escalate_bound"]
    print("\n== C. ESCALATE circularity ==")
    print(f"  kept at A2: {c['n_escalate_kept_at_A2']} (all-0/9: {c['kept_all_zero_of_9']}, borderline: {c['borderline_nonzero']})")
    print(f"  raw leak {c['escalate_raw_leak']} -> FN-adjusted upper {c['fn_model']['adjusted_leak_upper']} (worst-case distracted p={c['fn_model']['assumed_distracted_p_recover']})")
    (RES / "checkpoint8_free.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n  -> wrote {RES/'checkpoint8_free.json'}")


if __name__ == "__main__":
    main()
