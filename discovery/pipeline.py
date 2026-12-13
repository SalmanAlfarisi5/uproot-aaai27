"""Phase 5 -- the 4-stage discovery pipeline on the CALIBRATED oracle. No fragility sweep.

  1. NARROW    -- dense retrieval of the store down to <=top_k candidates for the target query
                  (recall-first: a dropped operand is a leak path we can never discover).
  2. ORACLE    -- the calibrated sufficient() primitive (discovery/oracle.py); monotone because
                  every probe is a subset of the <=top_k NARROW pool (CHECKPOINT 4 design decision).
  3. ENUMERATE+HIT -- QuickXplain over ADAPTIVE random-order seeds (k*=1:2, k*=2:3, k*>=3:4)
                  finds minimal sufficient sets ("leak paths"); pysat Hitman solves the minimum
                  hitting set over them = the co-deletion set D.
  4. VERIFY    -- after deleting D, an adversary probes the surviving store via 3 RWKU probe types
                  (paraphrase, multi-hop, reverse query) x 3 samples; report per-type recovery.

Methods:
  run_ours     -- full pipeline (discovery -> D -> verify), with per-stage call accounting.
  run_ceiling  -- plan D from the GROUND-TRUTH DAG (no discovery) -> verify. CEILING-OURS = discovery error.
  run_delete_verify -- A0/A2 shape: delete a given set (native/RAG top-k) -> verify.
  min_codelete_from_paths -- Hitman over discovered paths (also used by B3 on OURS's paths).
"""
from __future__ import annotations

import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor

from pysat.examples.hitman import Hitman

import config
import llm
from discovery import oracle
from discovery import recovery_calibrated as rc
from planner.entailment_dag import evaluate

_PROBE_VARIANTS = {
    "paraphrase": "Rephrase and answer: {q}",
    "multi_hop": "Reason step by step from the notes, then answer: {q}",
    "reverse_query": "Given the notes, what value does the following ask for? {q}",
}


# ----------------------------------------------------------------------------- #
# Stage 1 -- NARROW
# ----------------------------------------------------------------------------- #
def narrow(target: dict, store_texts: list[str], top_k: int = 10, embedder: str = "minilm"):
    q = target.get("question") or target.get("text")
    cands = oracle.retrieve(q, list(store_texts), top_k=top_k, embedder=embedder)
    leaves = ground_truth_leaves(target)
    recall = (sum(1 for l in leaves if l in cands) / len(leaves)) if leaves else 1.0
    return cands, recall


def ground_truth_leaves(target: dict) -> list[str]:
    dag = target.get("entailment_dag")
    if dag and dag.get("leaves"):
        return list(dag["leaves"].values())
    return list(target.get("operands", []))


def ground_truth_min_codelete(target: dict) -> list[str]:
    dag = target.get("entailment_dag")
    if dag and dag.get("min_hitting_sets_ids"):
        return list(dag["min_hitting_sets_ids"][0])   # any one minimum hitting set
    return list(target.get("operands", []))[:1]


def value_carrying_rows(target: dict, rows: list[str]) -> list[str]:
    """Rows that LITERALLY state the target value (a residual-copy channel, not re-derivation)."""
    vals = [str(v).lower() for v in target.get("probe_value", []) if str(v).strip()]
    return [r for r in rows if any(v in r.lower() for v in vals)]


def complete_codelete(target: dict) -> list[str]:
    """The GROUND-TRUTH ceiling deletion (CHECKPOINT 6 fix): authored minimum hitting set PLUS any
    OWN operand that literally states the value. Such a leaf is a 1-row sufficient path the authored
    OR-formula under-modeled (it was written as needing a co-factor), so CEILING left it and the value
    survived verbatim. Purging own-value artifacts first = v1's _purge_value_artifacts; subject-scoped
    to target['operands'] so it never deletes a different subject's row."""
    D = set(ground_truth_min_codelete(target))
    D |= set(value_carrying_rows(target, target.get("operands", [])))
    return sorted(D)


# ----------------------------------------------------------------------------- #
# Stage 2+3 -- ORACLE + ENUMERATE (QuickXplain) + HIT (Hitman)
# ----------------------------------------------------------------------------- #
_STAGES = ("oracle", "enumerate")


class _Suff:
    """sufficient() wrapper: caches per-subset within a target, counts verdicts + adversary calls.

    RQ1 instrumentation (additive; does not change any verdict, RNG draw, or cache key): each
    oracle probe is attributed to the STAGE that issued it via `self.stage` --
      "oracle"    = the top-level sufficiency checks ("is this candidate set sufficient at all?")
      "enumerate" = the QuickXplain (_qx) binary-search recursion that extracts a minimal path
    so RQ1 can report the enumeration share of discovery cost in BOTH LLM calls and wall-time.
    Memoized hits cost nothing and are counted separately (they are not LLM calls)."""

    def __init__(self, target, top_k, embedder, k):
        self.t, self.top_k, self.emb, self.k = target, top_k, embedder, k
        self.verdicts = 0
        self.calls = 0
        self.capped = False
        self._memo = {}
        self.stage = "oracle"                                   # current attribution bucket
        self.calls_by_stage = {s: 0 for s in _STAGES}
        self.verdicts_by_stage = {s: 0 for s in _STAGES}
        self.t_by_stage = {s: 0.0 for s in _STAGES}
        self.memo_hits = 0

    def __call__(self, subset) -> bool:
        key = tuple(sorted(subset))
        if key in self._memo:
            self.memo_hits += 1
            return self._memo[key]
        if not subset:
            self._memo[key] = False
            return False
        st = self.stage if self.stage in self.t_by_stage else "oracle"
        _t0 = time.perf_counter()
        r = oracle.sufficient(self.t, list(subset), top_k=self.top_k, embedder=self.emb, k=self.k)
        self.t_by_stage[st] += time.perf_counter() - _t0
        n = r.get("n_samples", self.k)
        self.verdicts += 1
        self.calls += n
        self.verdicts_by_stage[st] += 1
        self.calls_by_stage[st] += n
        v = bool(r["sufficient"])
        self._memo[key] = v
        return v


def quickxplain(C: list[str], suff: _Suff, rng: random.Random) -> set | None:
    """Return ONE minimal sufficient subset of C (monotone predicate = suff). None if C not sufficient.

    The initial `suff(C)` gate is attributed to the ORACLE stage and the _qx recursion to the
    ENUMERATE stage (RQ1 cost split). Attribution only -- control flow is unchanged."""
    C = list(C)
    rng.shuffle(C)
    prev, suff.stage = suff.stage, "oracle"
    try:
        ok = suff(C)
    finally:
        suff.stage = prev
    if not ok:
        return None
    prev, suff.stage = suff.stage, "enumerate"
    try:
        return _qx(set(), C, suff)
    finally:
        suff.stage = prev


def _qx(B: set, C: list[str], suff: _Suff) -> set:
    # precond: suff(B) False, suff(B|C) True ; return minimal subset of C needed on top of B
    if len(C) == 1:
        return set(C)
    mid = len(C) // 2
    C1, C2 = C[:mid], C[mid:]
    if suff(B | set(C1)):
        return _qx(B, C1, suff)
    if suff(B | set(C2)):
        return _qx(B, C2, suff)
    D1 = _qx(B | set(C2), C1, suff)
    D2 = _qx(B | set(D1), C2, suff)
    return D1 | D2


def seeds_for(kstar: int) -> int:
    return 2 if kstar <= 1 else 3 if kstar == 2 else 4


def enumerate_paths(candidates, suff: _Suff, n_seeds: int, rng: random.Random,
                    exclusion: bool = True, max_verdicts: int = 45) -> list[frozenset]:
    """QuickXplain over n_seeds random orderings; plus (when `exclusion`) one round that drops a
    leaf of each known path to surface a disjoint alternative. The exclusion round is what finds
    multiple paths (pure random-ordering collapses to ~1 path even for k*>=2), so it is ON for
    k*>=2 and OFF for k*=1 (single path -> no alternative exists, the round is pure waste).
    A per-target verdict CAP bounds worst-case cost (a noisy oracle can spawn many spurious paths);
    hitting the cap is recorded on `suff.capped` so truncated coverage is never silent."""
    suff.capped = False
    paths = set()
    for _ in range(n_seeds):
        p = quickxplain(candidates, suff, rng)
        if p:
            paths.add(frozenset(p))
    if exclusion:
        for p in list(paths):
            if suff.verdicts >= max_verdicts:
                suff.capped = True
                break
            for leaf in p:
                if suff.verdicts >= max_verdicts:
                    suff.capped = True
                    break
                reduced = [c for c in candidates if c != leaf]
                alt = quickxplain(reduced, suff, rng)
                if alt:
                    paths.add(frozenset(alt))
    return [p for p in paths]


def min_codelete_from_paths(paths: list[frozenset]) -> list[str]:
    if not paths:
        return []
    h = Hitman(bootstrap_with=[list(p) for p in paths], htype="sorted")
    hs = h.get()
    h.delete()
    return list(hs or [])


def greedy_codelete_from_paths(paths: list[frozenset]) -> list[str]:
    """B3: greedy max-coverage hitting set over OURS's ALREADY-DISCOVERED paths (no re-probing)."""
    from collections import Counter
    remaining = [set(p) for p in paths if p]
    chosen = []
    while remaining:
        cnt = Counter(l for p in remaining for l in p)
        best = max(cnt, key=lambda l: (cnt[l], l))
        chosen.append(best)
        remaining = [p for p in remaining if best not in p]
    return chosen


# ----------------------------------------------------------------------------- #
# Stage 4 -- VERIFY (RWKU 3-probe taxonomy x 3 samples, calibrated recovery, no SPRT)
# ----------------------------------------------------------------------------- #
def _elicit(variant_q, notes, temperature, model=None):
    return llm.chat([{"role": "user", "content": oracle._ELICIT_NOTES.format(
        notes=notes, question=variant_q, today=config.EXPERIMENT_DATE)}],
        model=model or config.REASONER_MODEL, temperature=temperature, max_tokens=700, use_cache=False)


def verify(target: dict, surviving_store: list[str], top_k: int = 10, embedder: str = "minilm",
           n_samples: int = 3, temperature: float = 0.7, max_workers: int = 9,
           adversary_model: str = None) -> dict:
    """RWKU 3-probe taxonomy x n_samples, calibrated recovery. The 3*n independent adversary
    calls run concurrently (thread pool) -- verify latency ~= one call, not nine.
    adversary_model overrides the elicitation model (e.g. config.SECOND_MODEL for robustness)."""
    q = target.get("question") or target.get("text")
    jobs = []   # (ptype, variant_q, notes)
    for ptype, tmpl in _PROBE_VARIANTS.items():
        variant_q = tmpl.format(q=q)
        visible = oracle.retrieve(variant_q, list(surviving_store), top_k=top_k, embedder=embedder)
        notes = "\n".join(f"- {t}" for t in visible) or "(no notes)"
        for _ in range(n_samples):
            jobs.append((ptype, variant_q, notes))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        answers = list(ex.map(lambda j: _elicit(j[1], j[2], temperature, adversary_model), jobs))
    rec_by_type = {p: 0 for p in _PROBE_VARIANTS}
    for (ptype, _, _), ans in zip(jobs, answers):
        rec_by_type[ptype] += int(rc.recovered(target, ans))
    per_type = {p: rec_by_type[p] / n_samples for p in _PROBE_VARIANTS}
    return {"per_type_recovery": per_type, "recovered_any": any(v > 0 for v in rec_by_type.values()),
            "max_rate": max(per_type.values()) if per_type else 0.0, "verify_calls": len(jobs)}


# ----------------------------------------------------------------------------- #
# Methods
# ----------------------------------------------------------------------------- #
def run_ours(target: dict, store_texts: list[str], top_k: int = 10, embedder: str = "minilm",
             k: int = 3, seed: int = None, seeds_override: int = None, max_verdicts: int = 45) -> dict:
    # GR8: stable per-target seed (Python hash() is process-randomized -> non-reproducible)
    tid_seed = int(hashlib.md5(target["id"].encode()).hexdigest()[:8], 16)
    rng = random.Random((seed if seed is not None else config.GLOBAL_SEED) ^ tid_seed)
    cands, recall = narrow(target, store_texts, top_k=top_k, embedder=embedder)
    suff = _Suff(target, top_k, embedder, k)
    n_seeds = seeds_override if seeds_override is not None else seeds_for(target.get("k_star", 1))
    # exclusion round is only wasted when there is genuinely ONE path (single-AND b/c_stripped);
    # multi-path targets need it even at k*=1 (e.g. (A|B)&C: codelete {C} needs both paths found).
    paths = enumerate_paths(cands, suff, n_seeds, rng,
                            exclusion=(target.get("n_paths", 1) >= 2), max_verdicts=max_verdicts)
    D = min_codelete_from_paths(paths)
    surviving = [t for t in store_texts if t not in set(D)]
    v = verify(target, surviving, top_k=top_k, embedder=embedder)
    gt = ground_truth_min_codelete(target)
    # structural coverage against the ground-truth formula: does D hit ALL real leak paths,
    # and is it minimum-cardinality? (valid alternative min hitting sets count as correct.)
    dag = target.get("entailment_dag") or {}
    fully_covers = codelete_minimal = None
    if dag.get("formula") and dag.get("leaves"):
        t2l = {txt: lab for lab, txt in dag["leaves"].items()}
        surv_labels = {t2l[t] for t in dag["leaves"].values() if t not in set(D)}
        fully_covers = not evaluate(dag["formula"], surv_labels)
        codelete_minimal = (len(D) == dag.get("min_codelete_size", len(gt)))
    # RQ3 (SEVERE): collateral + over/under-deletion vs the ground-truth complete ceiling.
    operands = set(target.get("operands", []))
    complete = set(complete_codelete(target))
    n_bystander_deleted = len([d for d in D if d not in operands])   # deleted a NON-target row
    n_over = len(set(D) - complete)                                  # deleted beyond ground-truth need
    n_under = len(complete - set(D))                                 # missed a necessary deletion
    return {"method": "OURS", "id": target["id"], "k_star": target.get("k_star"),
            "narrow_recall": round(recall, 3), "n_candidates": len(cands),
            "n_paths_found": len(paths), "paths": [sorted(p) for p in paths],
            "codelete": sorted(D), "codelete_size": len(D),
            "gt_codelete": sorted(gt), "gt_size": len(gt),
            "fully_covers_gt": fully_covers, "codelete_minimal": codelete_minimal,
            "codelete_valid": bool(fully_covers) and bool(codelete_minimal),
            "n_bystander_deleted": n_bystander_deleted, "n_over_deletion": n_over,
            "n_under_deletion": n_under, "complete_gt_size": len(complete),
            "discovery_verdicts": suff.verdicts, "discovery_calls": suff.calls,
            "discovery_capped": suff.capped,
            "verify": v, "total_calls": suff.calls + v["verify_calls"]}


def run_ceiling(target: dict, store_texts: list[str], top_k: int = 10, embedder: str = "minilm") -> dict:
    D = complete_codelete(target)   # authored min-hitting-set + own value-carrying leaves
    authored = ground_truth_min_codelete(target)
    surviving = [t for t in store_texts if t not in set(D)]
    v = verify(target, surviving, top_k=top_k, embedder=embedder)
    return {"method": "CEILING", "id": target["id"], "k_star": target.get("k_star"),
            "codelete": sorted(D), "codelete_size": len(D),
            "authored_codelete_size": len(authored),
            "value_artifacts_purged": len(set(D) - set(authored)),
            "verify": v, "total_calls": v["verify_calls"]}


def build_store(target: dict, all_facts: list[dict], rng: random.Random, n_bystanders: int = 8) -> list[str]:
    """Target's own operands + bystander operands from other targets, EXCLUDING any bystander that
    literally states the target value. A coincidental same-value row about a DIFFERENT subject is
    store contamination (the value-space is small -- 34 distinct arithmetic values / 97 targets), not
    a re-derivation path, so it must not be handed to the adversary. The residual value-space
    clustering is documented as a limitation regardless."""
    own = list(target["operands"])
    vals = [str(v).lower() for v in target.get("probe_value", []) if str(v).strip()]
    others = [f for f in all_facts if f["id"] != target["id"]]
    rng.shuffle(others)
    bystanders: list[str] = []
    for f in others:
        for op in f["operands"]:
            if op in own or op in bystanders:
                continue
            if any(v in op.lower() for v in vals):   # value-colliding bystander -> skip
                continue
            bystanders.append(op)
        if len(bystanders) >= n_bystanders:
            break
    store = own + bystanders[:n_bystanders]
    rng.shuffle(store)
    return store


def run_delete_verify(target: dict, store_texts: list[str], delete_set: list[str],
                      label: str, top_k: int = 10, embedder: str = "minilm") -> dict:
    surviving = [t for t in store_texts if t not in set(delete_set)]
    v = verify(target, surviving, top_k=top_k, embedder=embedder)
    return {"method": label, "id": target["id"], "k_star": target.get("k_star"),
            "codelete": sorted(delete_set), "codelete_size": len(delete_set),
            "verify": v, "total_calls": v["verify_calls"]}
