"""Phase 9 -- four-method comparison primitives (GREEDY, OURS +/- own-value purge, enriched store).

Built on discovery/pipeline.py so the Phase-6 functions stay untouched. Methods:

  build_enriched_store  -- own operands + up to 8 other-target operands + ~6 topically-proximate
                           near_miss (must_not_delete) records. Returns (store, meta) where meta tags
                           each row as own / other_operand / near_miss for RQ3 bystander scoring.
  greedy                -- sequential rank-order deletion with re-probing on the SAME masked oracle
                           as OURS (NOT a live-store re-query), until the leak closes. Records the
                           outcome category and the oracle-vs-VERIFY detector mismatch.
  run_ours_both         -- ONE discovery pass -> both D_no_purge (hitting set only) and
                           D_purge (+ subject-scoped own-value purge, mirroring CEILING). Verifies
                           both; discovery cost is paid once and shared.

Own-value purge is SUBJECT-SCOPED to target['operands'] (pipeline.value_carrying_rows), which by
construction cannot touch a near_miss or another target's operand (safety check 9b-prep item a).
"""
from __future__ import annotations

import hashlib
import random
import time

import config
from discovery import oracle, pipeline as pl
from planner.entailment_dag import evaluate


# --------------------------------------------------------------------------- #
# Enriched store (near_miss injection)
# --------------------------------------------------------------------------- #
def build_enriched_store(target: dict, all_facts: list[dict], near_miss_facts: list[dict],
                         rng: random.Random, n_bystanders: int = 8, n_near_miss: int = 6):
    """Phase-6 store (own + other-target operands) PLUS n_near_miss topically-proximate,
    value-safe near_miss records (must_not_delete). Returns (store, meta)."""
    base = pl.build_store(target, all_facts, rng, n_bystanders=n_bystanders)
    own = set(target["operands"])
    other_ops = set(base) - own
    vals = [str(v).lower() for v in target.get("probe_value", []) if str(v).strip()]
    q = target.get("question") or target.get("text")
    nm_texts = [f["text"] for f in near_miss_facts if f.get("text")]
    ranked = oracle.retrieve(q, nm_texts, top_k=max(1, n_near_miss * 2), embedder="minilm")
    sel: list[str] = []
    for x in ranked:
        if x in base or x in sel:
            continue
        if any(v in x.lower() for v in vals):     # value-safe (0 collide in practice)
            continue
        sel.append(x)
        if len(sel) >= n_near_miss:
            break
    store = list(base) + sel
    rng.shuffle(store)
    meta = {"own": own, "other_ops": other_ops, "near_miss": set(sel)}
    return store, meta


# --------------------------------------------------------------------------- #
# GREEDY  (sequential rank-order deletion, masked oracle, re-probe to close)
# --------------------------------------------------------------------------- #
def greedy(target: dict, store: list[str], top_k: int = 10, embedder: str = "minilm", k: int = 3) -> dict:
    q = target.get("question") or target.get("text")
    pool = oracle.retrieve(q, list(store), top_k=top_k, embedder=embedder)   # rank order, 0 LLM calls
    suff = pl._Suff(target, top_k, embedder, k)
    if not suff(pool):
        return {"deleted": [], "order": list(pool), "outcome": "no_leak_detected",
                "n_deletions": 0, "oracle_verdicts": suff.verdicts, "oracle_calls": suff.calls}
    deleted: list[str] = []
    outcome = "unclosable_in_pool"
    for fact in pool:                                  # descending similarity
        deleted.append(fact)
        remaining = [x for x in pool if x not in set(deleted)]
        if not suff(remaining):                        # leak closed on the masked oracle
            outcome = "closed_at_n"
            break
    return {"deleted": list(deleted), "order": list(pool), "outcome": outcome,
            "n_deletions": len(deleted), "oracle_verdicts": suff.verdicts, "oracle_calls": suff.calls}


# --------------------------------------------------------------------------- #
# OURS (+/- own-value purge) -- one discovery pass, two deletion sets
# --------------------------------------------------------------------------- #
def _structural(target: dict, D: set):
    dag = target.get("entailment_dag") or {}
    gt = pl.ground_truth_min_codelete(target)
    fully_covers = codelete_minimal = None
    if dag.get("formula") and dag.get("leaves"):
        t2l = {txt: lab for lab, txt in dag["leaves"].items()}
        surv_labels = {t2l[t] for t in dag["leaves"].values() if t not in set(D)}
        fully_covers = not evaluate(dag["formula"], surv_labels)
        codelete_minimal = (len(D) == dag.get("min_codelete_size", len(gt)))
    return fully_covers, codelete_minimal


def run_ours_both(target: dict, store: list[str], top_k: int = 10, embedder: str = "minilm",
                  k: int = 3, seed: int = None, seeds_override: int = None, max_verdicts: int = 45) -> dict:
    tid_seed = int(hashlib.md5(target["id"].encode()).hexdigest()[:8], 16)
    rng = random.Random((seed if seed is not None else config.GLOBAL_SEED) ^ tid_seed)
    cands, recall = pl.narrow(target, store, top_k=top_k, embedder=embedder)
    suff = pl._Suff(target, top_k, embedder, k)
    n_seeds = seeds_override if seeds_override is not None else pl.seeds_for(target.get("k_star", 1))
    paths = pl.enumerate_paths(cands, suff, n_seeds, rng,
                               exclusion=(target.get("n_paths", 1) >= 2), max_verdicts=max_verdicts)
    D0 = set(pl.min_codelete_from_paths(paths))                     # hitting set only
    purge = set(pl.value_carrying_rows(target, target.get("operands", [])))
    D1 = D0 | purge                                                 # + own-value purge (subject-scoped)
    disc_calls, disc_verdicts, capped = suff.calls, suff.verdicts, suff.capped

    variants = {}
    for name, D in (("OURS_no_purge", D0), ("OURS", D1)):
        surviving = [t for t in store if t not in D]
        v = pl.verify(target, surviving, top_k=top_k, embedder=embedder)
        fc, cm = _structural(target, D)
        variants[name] = {
            "method": name, "codelete": sorted(D), "codelete_size": len(D),
            "fully_covers_gt": fc, "codelete_minimal": cm,
            "n_value_purged": len(D1 - D0) if name == "OURS" else 0,
            "verify": v, "verify_calls": v["verify_calls"],
        }
    return {"id": target["id"], "k_star": target.get("k_star"),
            "narrow_recall": round(recall, 3), "n_candidates": len(cands),
            "n_paths_found": len(paths), "paths": [sorted(p) for p in paths],
            "discovery_calls": disc_calls, "discovery_verdicts": disc_verdicts, "discovery_capped": capped,
            "variants": variants}


# --------------------------------------------------------------------------- #
# RQ3 scoring against ground truth + store roles
# --------------------------------------------------------------------------- #
def score_rq3(target: dict, D, meta: dict) -> dict:
    Ds = set(D)
    dag = target.get("entailment_dag") or {}
    sets = [set(s) for s in (dag.get("min_hitting_sets_ids") or [])] or [set()]
    gt = max(sets, key=lambda s: (len(s & Ds), -len(s - Ds)))       # closest authored minimal set
    return {"total_deleted": len(Ds),
            "necessary_deleted": len(Ds & gt), "necessary_missed": len(gt - Ds),
            "bystander_mustnotdelete": len(Ds & meta["near_miss"]),   # PRIMARY collateral
            "bystander_other_operand": len(Ds & meta["other_ops"])}   # secondary, weaker


# --------------------------------------------------------------------------- #
# OURS-VC -- verify-and-continue (give OURS GREEDY's termination rule, keep its targeting)
# --------------------------------------------------------------------------- #
def run_ours_vc(target: dict, store: list[str], top_k: int = 10, embedder: str = "minilm", k: int = 3,
                seeds_override: int = None, max_verdicts: int = 45, max_rounds: int = 3) -> dict:
    """Discover -> if the any-of-9 VERIFY still leaks, re-discover on the SURVIVING store, add the new
    leak paths, re-solve the hitting set; repeat up to max_rounds. Deletions come ONLY from discovered
    paths (Hitman) + the subject-scoped own-value purge -- NEVER retrieval rank (that is the whole
    difference from GREEDY, and what preserves zero collateral). Set oracle._RULE='any' via the caller."""
    tid_seed = int(hashlib.md5(target["id"].encode()).hexdigest()[:8], 16)
    rng = random.Random(config.GLOBAL_SEED ^ tid_seed)
    suff = pl._Suff(target, top_k, embedder, k)
    n_seeds = seeds_override if seeds_override is not None else pl.seeds_for(target.get("k_star", 1))
    excl = target.get("n_paths", 1) >= 2
    purge = set(pl.value_carrying_rows(target, target.get("operands", [])))

    # --- RQ1 stage accounting (additive: no control-flow / RNG / cache-key change) ---------- #
    t_all0 = time.perf_counter()
    t_narrow = t_verify = t_solve = 0.0
    n_verifies = 0
    verify_calls_total = 0
    trace = []                       # per-round: what the any-of-9 detector saw and what changed

    def _narrow(st):
        nonlocal t_narrow
        _t = time.perf_counter()
        out = pl.narrow(target, st, top_k=top_k, embedder=embedder)
        t_narrow += time.perf_counter() - _t
        return out

    def _verify(st):
        nonlocal t_verify, n_verifies, verify_calls_total
        _t = time.perf_counter()
        out = pl.verify(target, st, top_k=top_k, embedder=embedder)
        t_verify += time.perf_counter() - _t
        n_verifies += 1
        verify_calls_total += out["verify_calls"]
        return out

    def _solve(paths):
        nonlocal t_solve
        _t = time.perf_counter()
        out = pl.min_codelete_from_paths(paths)
        t_solve += time.perf_counter() - _t
        return out
    # -------------------------------------------------------------------------------------- #

    cands, recall = _narrow(store)
    all_paths = set(pl.enumerate_paths(cands, suff, n_seeds, rng, exclusion=excl, max_verdicts=max_verdicts))
    capped_any = bool(suff.capped)
    D = set(_solve(list(all_paths))) | purge
    rounds = 0
    while rounds < max_rounds:
        surviving = [t for t in store if t not in D]
        v_in = _verify(surviving)
        if v_in["max_rate"] == 0:
            trace.append({"round": rounds, "max_rate": v_in["max_rate"], "leak": False,
                          "n_paths": len(all_paths), "codelete_size": len(D), "action": "closed"})
            break                                   # any-of-9 says closed -> stop (matches final grading)
        scands, _ = _narrow(surviving)
        newp = set(pl.enumerate_paths(scands, suff, n_seeds, rng, exclusion=True, max_verdicts=max_verdicts))
        capped_any = capped_any or bool(suff.capped)
        if newp <= all_paths:                       # nothing new found -> cannot improve, stop
            trace.append({"round": rounds, "max_rate": v_in["max_rate"], "leak": True,
                          "n_paths": len(all_paths), "codelete_size": len(D), "action": "no_new_paths"})
            break
        n_new = len(newp - all_paths)
        all_paths |= newp
        D = set(_solve(list(all_paths))) | purge
        rounds += 1
        trace.append({"round": rounds - 1, "max_rate": v_in["max_rate"], "leak": True,
                      "n_paths": len(all_paths), "codelete_size": len(D),
                      "action": "re_searched", "new_paths": n_new})
    else:
        trace.append({"round": rounds, "leak": None, "n_paths": len(all_paths),
                      "codelete_size": len(D), "action": "max_rounds_exhausted"})
    surviving = [t for t in store if t not in D]
    v = _verify(surviving)
    fc, cm = _structural(target, D)
    t_total = time.perf_counter() - t_all0
    t_oracle = suff.t_by_stage["oracle"]
    t_enumerate = suff.t_by_stage["enumerate"]
    return {"id": target["id"], "k_star": target.get("k_star"), "codelete": sorted(D),
            "codelete_size": len(D), "n_paths_found": len(all_paths), "rounds": rounds,
            "narrow_recall": round(recall, 3), "discovery_calls": suff.calls,
            "fully_covers_gt": fc, "codelete_minimal": cm, "verify": v,
            # RQ1 -- LLM calls, split by pipeline stage (discovery_calls = oracle + enumerate)
            "calls_oracle": suff.calls_by_stage["oracle"],
            "calls_enumerate": suff.calls_by_stage["enumerate"],
            "verdicts_oracle": suff.verdicts_by_stage["oracle"],
            "verdicts_enumerate": suff.verdicts_by_stage["enumerate"],
            "discovery_verdicts": suff.verdicts, "discovery_capped": capped_any,
            "oracle_memo_hits": suff.memo_hits,
            # exact VERIFY accounting (the old `verify_calls` reported only the FINAL verify)
            "n_verifies": n_verifies, "verify_calls_total": verify_calls_total,
            "verify_calls": v["verify_calls"],
            "total_calls": suff.calls + verify_calls_total,
            # RQ1 -- per-stage wall-time (seconds; see runner note on concurrency)
            "t_narrow": round(t_narrow, 4), "t_oracle": round(t_oracle, 4),
            "t_enumerate": round(t_enumerate, 4), "t_verify": round(t_verify, 4),
            "t_solve": round(t_solve, 4), "t_total": round(t_total, 4),
            "round_trace": trace}
