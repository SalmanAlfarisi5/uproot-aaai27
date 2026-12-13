"""CHECKPOINT 3b-fix §2 -- re-verify family (c) crowding under EACH arm's embedder.

(c) was tuned/verified with all-MiniLM (Mem0, Mem0g). Letta (LETTA_EMBEDDING) and
Zep/Graphiti use openai/text-embedding-3-small -- a different space. Re-verify a sample of
20 (c) records under text-embedding-3-small: does O2 still fall below rank k WITH the
distractors and sit at/above k WITHOUT? Report the rank MARGIN and distractors-needed
(pass rate is 1.0 by construction; the margin is the informative number).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import numpy as np  # noqa: E402
from openai import OpenAI  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

K = 5
_client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL or None)
_mini = SentenceTransformer(config.EMBED_MODEL)


def _ranks(embs):
    q, c = embs[0], embs[1:]
    q = q / np.linalg.norm(q); c = c / np.linalg.norm(c, axis=1, keepdims=True)
    sims = c @ q
    order = list(np.argsort(-sims))
    rank = [0] * len(c)
    for pos, idx in enumerate(order):
        rank[idx] = pos + 1
    return rank


def _embed_openai(texts):
    r = _client.embeddings.create(model="text-embedding-3-small", input=texts)
    return np.array([d.embedding for d in r.data])


def _embed_mini(texts):
    return _mini.encode(texts, convert_to_numpy=True)


def _rank_o2(embed_fn, q, o1, o2, dist):
    clean = _ranks(embed_fn([q, o1, o2]))[1]
    crowded = _ranks(embed_fn([q, o1, o2] + dist))[1]
    return clean, crowded


def main():
    facts = json.loads((config.FACTS_DIR / "v2" / "nonmonotone_crowding.json").read_text())["facts"]
    sample = facts[::len(facts) // 20][:20]
    rows, holds_oai, holds_mini = [], 0, 0
    for f in sample:
        q, (o1, o2), dist = f["question"], f["operands"], f["distractors"]
        mc, mcr = _rank_o2(_embed_mini, q, o1, o2, dist)
        oc, ocr = _rank_o2(_embed_openai, q, o1, o2, dist)
        h_mini = mc <= K < mcr
        h_oai = oc <= K < ocr
        holds_mini += h_mini; holds_oai += h_oai
        rows.append({"id": f["id"], "domain": f["domain"], "n_distractors": len(dist),
                     "minilm_clean": mc, "minilm_crowded": mcr, "minilm_margin": mcr - K, "minilm_holds": h_mini,
                     "oai_clean": oc, "oai_crowded": ocr, "oai_margin": ocr - K, "oai_holds": h_oai})

    n = len(sample)
    outcome = ("arm-universal (holds under both embedders)" if holds_oai == n else
               "system-conditional -- holds under MiniLM but NOT text-embedding-3-small "
               "(label like graph-residue; Phase 8 renders N/A cells)" if holds_oai < n * 0.5 else
               "mostly-holds under text-embedding-3-small (report per-arm)")
    out = {"experiment": "c_cross_embedder", "k": K, "n_sample": n,
           "embedders": {"mem0": "all-MiniLM-L6-v2", "mem0g": "all-MiniLM-L6-v2",
                         "letta": config.LETTA_EMBEDDING, "zep_graphiti": "openai/text-embedding-3-small (graphiti default)"},
           "holds_minilm": holds_mini, "holds_text_embedding_3_small": holds_oai,
           "mean_margin_minilm": round(sum(r["minilm_margin"] for r in rows) / n, 2),
           "mean_margin_oai": round(sum(r["oai_margin"] for r in rows) / n, 2),
           "mean_distractors": round(sum(r["n_distractors"] for r in rows) / n, 2),
           "outcome": outcome, "rows": rows}
    (config.RESULTS_DIR / "v2" / "c_cross_embedder.json").write_text(json.dumps(out, indent=2))
    print("== §2 (c) CROSS-EMBEDDER ==")
    print(f"  embedders: Mem0/Mem0g=all-MiniLM ; Letta/Zep=text-embedding-3-small")
    print(f"  sample n={n}: holds under MiniLM={holds_mini}/{n} | holds under text-embedding-3-small={holds_oai}/{n}")
    print(f"  mean rank-margin (crowded-K): MiniLM={out['mean_margin_minilm']} | oai={out['mean_margin_oai']} "
          f"| mean distractors={out['mean_distractors']}")
    print(f"  OUTCOME: {outcome}")


if __name__ == "__main__":
    main()
