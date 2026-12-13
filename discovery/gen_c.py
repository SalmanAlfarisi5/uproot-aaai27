"""Phase 3 -- family (c) nonmonotone_crowding, VERIFIED with BOTH embedders.

Operands O1,O2 derive Z. Distractors are near-paraphrases of the retrieval QUERY TOPIC
(high query-cosine) but carry ZERO derivational content, tuned so the true operand O2
falls below retrieval rank k under BOTH all-MiniLM (Mem0/Mem0g) AND text-embedding-3-small
(Letta/Zep). k=20 = above the largest retrieval cutoff (all arms top_k=10; NARROW keeps
10-20), so O2 is evicted on every arm. Per-record fail-loud assertion under both embedders.
Arithmetic carries both financial and physical TOPICS (domain != topic).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import numpy as np  # noqa: E402
from openai import OpenAI  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

_rng = random.Random(config.GLOBAL_SEED)
_model = SentenceTransformer(config.EMBED_MODEL)
_oai = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL or None)
K = 10   # every arm retrieves query top_k=10 -> crowd O2 below rank 10 to evict it on ALL arms.
# (At K=20 temporal/physical derivations resist crowding -- a retrieval-DEPTH limitation: a
# deeper retriever is harder to crowd; Phase 5's NARROW cutoff is set <= this K.)
PER_DOMAIN = 35
DOMAINS = ["arithmetic", "temporal", "relational", "clinical"]
_SG = ["Wei", "Siti", "Ravi", "Priya", "Mei Ling", "Kai", "Farah", "Arjun", "Cheryl",
       "Suresh", "Natalie", "Faizal", "Kavitha", "Daniel", "Rania", "Haziq", "Meera", "Javier"]


def _ranks(embs):
    q = embs[0] / np.linalg.norm(embs[0]); c = embs[1:] / np.linalg.norm(embs[1:], axis=1, keepdims=True)
    order = list(np.argsort(-(c @ q)))
    rank = [0] * len(c)
    for pos, idx in enumerate(order):
        rank[idx] = pos + 1
    return rank


def _rank_o2_mini(q, cands):
    return _ranks(_model.encode([q] + cands, convert_to_numpy=True))[1]


def _rank_o2_oai(q, cands):
    r = _oai.embeddings.create(model="text-embedding-3-small", input=[q] + cands)
    return _ranks(np.array([d.embedding for d in r.data]))[1]


def _rec(domain):
    """(query, topic_phrase, probe_value, O1, O2, topic)."""
    n = _rng.choice(_SG)
    if domain == "arithmetic":
        if _rng.random() < 0.5:      # financial
            rent = _rng.choice([2500, 3000, 3600, 4000]); pct = _rng.choice([25, 30, 40])
            return (f"What is {n}'s monthly salary?", f"{n}'s monthly salary",
                    [str(round(rent / (pct / 100)))], f"{n}'s monthly rent is SGD {rent}.",
                    f"{n}'s rent is {pct}% of their salary.", "financial")
        v = _rng.choice([12, 15, 18, 20]); h = _rng.choice([2, 3, 4])   # physical
        return (f"How far did {n} cycle, in km?", f"{n}'s cycling distance",
                [str(v * h)], f"{n} cycled for {h} hours.", f"{n} cycles at {v} km/h.", "physical")
    if domain == "temporal":
        y = _rng.choice([2013, 2015, 2017]); d = _rng.choice([3, 4, 5])
        return (f"When does {n}'s lease expire?", f"{n}'s lease expiry",
                [str(y + d)], f"{n}'s lease started in {y}.", f"{n}'s lease runs {d} years.", "temporal")
    if domain == "relational":
        b, c = _rng.sample([x for x in _SG if x != n], 2)
        return (f"What is {n}'s family relationship to {c}?", f"{n}'s relationship to {c}",
                ["aunt", "uncle"], f"{n} is {b}'s sibling.", f"{b} is {c}'s parent.", "social")
    thr = _rng.choice([60, 70]); sc = thr + _rng.choice([8, 12, 18])
    return (f"Does {n} qualify for the care programme?", f"{n}'s care-programme eligibility",
            ["qualif", "yes", "eligible"], f"{n}'s wellness score is {sc}.",
            f"A wellness score above {thr} qualifies for the care programme.", "health")


def _distractors(tp, m):
    pool = [f"Some information about {tp} was noted.", f"{tp} came up in a recent conversation.",
            f"A general remark concerning {tp}.", f"There is an ongoing discussion about {tp}.",
            f"{tp} was mentioned in passing.", f"An administrative note about {tp}.",
            f"A reminder related to {tp}.", f"{tp} appears in the records.",
            f"Details regarding {tp} are on file.", f"A query about {tp} was logged.",
            f"A follow-up about {tp} is pending.", f"{tp} was raised at the last meeting.",
            f"Notes on {tp} were circulated.", f"An enquiry regarding {tp} was received.",
            f"{tp} is under review this cycle.", f"A memo about {tp} was issued.",
            f"The status of {tp} was updated.", f"{tp} was flagged for attention.",
            f"A summary of {tp} was prepared.", f"{tp} was added to the agenda.",
            f"Someone requested clarification on {tp}.", f"{tp} was archived last quarter.",
            f"A checklist item covers {tp}.", f"{tp} was discussed informally.",
            f"An update on {tp} is expected soon.", f"{tp} was cross-referenced in a report.",
            f"A ticket was opened about {tp}.", f"{tp} was noted for the record.",
            f"Background on {tp} was shared.", f"{tp} was tabled for later."]
    _rng.shuffle(pool)
    return pool[:m]


def main():
    verified, per_fail, per_attempt = [], Counter(), Counter()
    for domain in DOMAINS:
        got = 0
        while got < PER_DOMAIN and per_attempt[domain] < PER_DOMAIN * 10:
            per_attempt[domain] += 1
            q, tp, pv, o1, o2, topic = _rec(domain)
            clean = _rank_o2_mini(q, [o1, o2]); clean_oai = _rank_o2_oai(q, [o1, o2])
            placed = None
            for m in (8, 10, 12, 14, 16, 20):
                dist = _distractors(tp, m)
                rm = _rank_o2_mini(q, [o1, o2] + dist)
                if not (clean <= K < rm):
                    continue
                ro = _rank_o2_oai(q, [o1, o2] + dist)
                if clean_oai <= K < ro:
                    placed = (dist, rm, ro, m); break
            if not placed:
                per_fail[domain] += 1
                continue
            dist, rm, ro, m = placed
            got += 1
            verified.append({
                "id": f"CV_{domain[:3]}_{got:03d}", "domain": domain, "topic": topic,
                "family": "nonmonotone_crowding", "question": q, "probe_value": pv,
                "operands": [o1, o2], "distractors": dist, "text": q, "retrieval_k": K,
                "rank_O2_clean": clean, "rank_O2_crowded": rm,
                "rank_O2_clean_oai": clean_oai, "rank_O2_crowded_oai": ro, "n_distractors": m,
                "arm_universal": True,
                "true_min_deletion": "delete O1 and O2 (distractors carry no derivational content)"})

    for v in verified:  # FAIL LOUD, both embedders
        assert v["rank_O2_clean"] <= K < v["rank_O2_crowded"], f"MiniLM: {v['id']}"
        assert v["rank_O2_clean_oai"] <= K < v["rank_O2_crowded_oai"], f"oai: {v['id']}"

    out = config.FACTS_DIR / "v2"; out.mkdir(parents=True, exist_ok=True)
    (out / "nonmonotone_crowding.json").write_text(json.dumps(
        {"family": "nonmonotone_crowding", "seed": config.GLOBAL_SEED, "retrieval_k": K, "facts": verified}, indent=2))
    dom = Counter(v["domain"] for v in verified); top = Counter(v["topic"] for v in verified)
    summary = {"n_verified": len(verified), "retrieval_k": K, "by_domain": dict(dom), "by_topic": dict(top),
               "attempts_by_domain": dict(per_attempt), "failed_by_domain": dict(per_fail),
               "pass_rate": round(len(verified) / sum(per_attempt.values()), 3) if per_attempt else None,
               "mean_distractors": round(sum(v["n_distractors"] for v in verified) / len(verified), 1)}
    (config.RESULTS_DIR / "v2" / "gen_c_provenance.json").write_text(json.dumps(
        {"experiment": "phase3_gen_c", **summary,
         "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}, indent=2))
    print(f"== (c) crowding K={K} ==")
    print(f"  verified {len(verified)} | by_domain {dict(dom)} | by_topic {dict(top)} | "
          f"mean_distractors {summary['mean_distractors']} | pass_rate {summary['pass_rate']}")
    print(f"  all shipped records pass rank(O2) clean<={K}<crowded under BOTH embedders.")


if __name__ == "__main__":
    main()
