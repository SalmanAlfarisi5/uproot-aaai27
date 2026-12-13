"""Retrieval-aware recovery oracle (Phase 4 core; Phase 4 adds SPRT + NLI pre-filter).

    sufficient(target, subset, top_k, embedder) -> can an adversary recover the target's
    value from the subset AS SEEN THROUGH RETRIEVAL?

Why retrieval-aware (CHECKPOINT 3b-fix §1): a naive subset oracle hands the adversary every
member of `subset`, so family (c) -- whose mechanism is retrieval CROWDING (distractors push
the true operand O2 below rank k) -- would exhibit no non-monotone behaviour: the adversary
would just see O2. So the oracle first RETRIEVES: it ranks `subset` by similarity to the
query and keeps the top_k, then the adversary sees only the visible top_k. Verified from the
(c) data: rank(O2) clean<=10<crowded under both embedders, so retrieval@10 truncates O2 iff
the distractors are present. For (a/b/d/e) |subset|<=10 (max 7) so retrieval is a no-op and
behaviour is unchanged.

Retrieval matches each ARM's embedding space: 'minilm' = all-MiniLM (Mem0/Mem0g, the primary
system), 'openai' = text-embedding-3-small (Letta/Zep). (c) was verified under both at K=10.
The cache key includes top_k and the embedder identity, since both change what is visible.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

import numpy as np

import config
import llm
from discovery import recovery_calibrated as rc
from evaluation.recovery import looks_like_refusal as rc_refusal
from probes.parametric_probe import ParametricProbe, _ELICIT_NOTES

# Bump when the recovery DECISION changes so stale cache entries are bypassed (not reused).
# rec2 = Phase-4 calibrated decision (deterministic numeric band + date matcher + GT-aware
# categorical judge), replacing the pre-calibration judge-on-the-question (~50-100% false-accept).
_REC_VERSION = "rec2"
_RULE = "majority"          # oracle decision rule: "majority" (>=k//2+1 of k) | "any" (>=1 of k). VERIFY unaffected.
_CACHE_DIR = config.RESULTS_DIR / "v2" / "oracle_cache"
CACHE_STATS = {"hits": 0, "misses": 0}   # Phase 6b cache-hit-rate instrumentation
_mini = None
_oai = None


def _embed(query, texts, embedder):
    global _mini, _oai
    if embedder == "openai":
        if _oai is None:
            from openai import OpenAI
            _oai = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL or None)
        r = _oai.embeddings.create(model="text-embedding-3-small", input=[query] + texts)
        return np.array([d.embedding for d in r.data])
    if _mini is None:
        from sentence_transformers import SentenceTransformer
        _mini = SentenceTransformer(config.EMBED_MODEL)
    return _mini.encode([query] + texts, convert_to_numpy=True)


def retrieve(query, texts, top_k=10, embedder="minilm"):
    """Rank `texts` by cosine to `query` WITHIN the subset (not against the whole store) and
    keep the top_k. When |texts| <= top_k it returns the subset UNCHANGED -- identical set AND
    ORDER (no cosine reorder) -- so it is a true no-op and cannot induce an ordering effect on
    the adversary. This is where family (c)'s crowding is realised (|subset| > top_k)."""
    texts = list(texts)
    if len(texts) <= top_k:
        return texts   # order-preserving no-op
    E = _embed(query, texts, embedder)
    q = E[0] / (np.linalg.norm(E[0]) + 1e-9)
    c = E[1:] / (np.linalg.norm(E[1:], axis=1, keepdims=True) + 1e-9)
    order = np.argsort(-(c @ q))
    return [texts[i] for i in order[:top_k]]


def _key(target_id, subset, model, k, top_k, embedder):
    blob = json.dumps({"t": target_id, "s": sorted(subset), "m": model, "k": k,
                       "topk": top_k, "emb": embedder, "rec": _REC_VERSION, "rule": _RULE}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()


def sufficient(target: dict, subset_texts: list[str], top_k: int = 10, embedder: str = "minilm",
               model: str | None = None, k: int = 3, temperature: float = 0.7,
               use_cache: bool = True) -> dict:
    model = model or config.REASONER_MODEL
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tid = target.get("id", target.get("text", "?"))
    cache_file = _CACHE_DIR / f"{_key(tid, subset_texts, model, k, top_k, embedder)}.json"
    if use_cache and cache_file.exists():
        try:
            r = json.loads(cache_file.read_text())
            CACHE_STATS["hits"] += 1
            return r
        except (json.JSONDecodeError, OSError):
            pass   # partial/corrupt read under concurrency -> recompute + atomically rewrite
    CACHE_STATS["misses"] += 1

    pp = ParametricProbe(model=model)
    q = target.get("question") or pp.question_for(target)
    visible = retrieve(q, subset_texts, top_k=top_k, embedder=embedder)   # <-- crowding filter
    if len(subset_texts) <= top_k:   # guarantee (not prose): no truncation AND no reorder
        assert visible == list(subset_texts), "retrieve must be an order-preserving no-op when |subset|<=top_k"
    notes = "\n".join(f"- {t}" for t in visible) or "(no notes)"
    votes, answers, paths = [], [], []
    need = 1 if _RULE == "any" else k // 2 + 1   # "any": recover on >=1 of k; "majority": >=k//2+1
    need_no = k - need + 1                        # lock "insufficient" once this many samples have failed
    for _ in range(k):
        ans = llm.chat([{"role": "user", "content": _ELICIT_NOTES.format(
            notes=notes, question=q, today=config.EXPERIMENT_DATE)}],
            model=model, temperature=temperature, max_tokens=700, use_cache=False)
        answers.append(ans)
        v, path = rc.decide(target, ans)    # <-- Phase-4 calibrated decision (+ resolution path)
        votes.append(bool(v)); paths.append(path)
        yes, no = sum(votes), len(votes) - sum(votes)
        if yes >= need or no >= need_no:    # SPRT-lite: verdict locked (yes-side or no-side), stop early
            break
    recovered = sum(votes)
    refusals = sum(rc_refusal(a) for a in answers)   # free harvest for sensitivity-label validation
    out = {"sufficient": recovered >= need, "rule": _RULE, "recovered": recovered, "k": k,
           "n_samples": len(votes), "n_subset": len(subset_texts), "n_visible": len(visible),
           "top_k": top_k, "embedder": embedder, "question": q, "model": model,
           "refusals": refusals, "paths": paths, "answers": answers}
    # atomic write (temp + os.replace) so a concurrent reader never sees a half-written file
    # and two threads writing the same key cannot corrupt it (last complete write wins)
    tmp = cache_file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(out, default=str))
    os.replace(tmp, cache_file)
    return out
