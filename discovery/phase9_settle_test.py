"""Item 1: validate the INJECT_SETTLE_SECONDS reduction BEFORE relying on it.

Injects the near_miss-enriched store at each candidate settle value; the always-on post-injection
assertion (assert_indexed, cosine coverage via list_memories, 0 LLM) flags any injected row not
represented in the live store -- the ADD/UPDATE dedup race a too-small settle can cause. Additionally
does a REAL query-API retrievability check on each OWN operand (the rows discovery/VERIFY depend on).

Reports failure rate at each settle; recommend the LOWEST settle with zero own-operand failures.
Paid (live Mem0g injection): ~8 targets x len(SETTLES) injections.
"""
from __future__ import annotations

import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, phase9  # noqa: E402
from discovery.phase9b_mem0g import inject_store, _retry  # noqa: E402
from discovery.phase9b_run import select_ids  # noqa: E402
from systems.mem0g_adapter import Mem0gAdapter  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
SETTLES = [0.3, 1.5]
N = 8


def cand_texts(res):
    items = res.get("results", []) if isinstance(res, dict) else (res or [])
    texts = [(m.get("memory") or m.get("text") or "") for m in items if isinstance(m, dict)]
    for r in (res.get("relations", []) if isinstance(res, dict) else []):
        if isinstance(r, dict):
            texts.append(f"{r.get('source','')} {r.get('relationship','')} {r.get('destination') or r.get('target','')}")
    return [t for t in texts if t]


def own_retrievable(adapter, uid, own, thr=0.5):
    """REAL query API: is each own operand retrievable post-injection?"""
    miss = []
    for op in own:
        cand = cand_texts(_retry(adapter.query, uid, op, top_k=5))
        mx = 0.0
        if cand:
            E = oracle._embed(op, cand, "minilm"); q = np.asarray(E[0]); M = np.asarray(E[1:])
            denom = (np.linalg.norm(M, axis=1) * (np.linalg.norm(q) + 1e-9)) + 1e-9
            mx = float((M @ q / denom).max())
        if mx < thr:
            miss.append(op)
    return len(own) - len(miss), len(own), miss


def main():
    facts = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    nm = json.loads((V2 / "near_miss.json").read_text())["facts"]
    fmap = {f["id"]: f for f in facts}
    ids = [i for i in select_ids(facts, f"pilot{N}") if i in fmap]
    oracle.retrieve("warmup", ["a", "b"], top_k=1)
    print(f"SETTLE TEST: {len(ids)} targets x settles {SETTLES}", flush=True)
    adapter = Mem0gAdapter(arm="graph", collection="mem0g_settle", suffix="_settle")
    out = {"n_targets": len(ids), "settles_tested": SETTLES, "per_settle": {}, "per_target": []}
    try:
        for settle in SETTLES:
            n_mem, n_miss, own_miss_targets, own_ok, own_tot, injs, n_fail = [], [], 0, 0, 0, [], 0
            for i in ids:
                try:
                    t = fmap[i]
                    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
                    store, meta = phase9.build_enriched_store(t, facts, nm, rng)
                    uid = f"settle_{str(settle).replace('.', '_')}_{i}".lower()
                    _, _, inj_s, idx = inject_store(adapter, uid, store, settle=settle, own=list(meta["own"]))
                    ok, tot, miss = own_retrievable(adapter, uid, list(meta["own"]))
                    adapter.delete_all_memories(uid)
                except Exception as e:  # noqa: BLE001
                    n_fail += 1
                    print(f"  settle={settle} {i}: SKIPPED ({str(e)[:100]})", flush=True)
                    continue
                n_mem.append(idx["n_memories"]); n_miss.append(idx["n_missing"])
                own_miss_targets += int(idx["n_own_missing"] > 0 or len(miss) > 0)
                own_ok += ok; own_tot += tot; injs.append(inj_s)
                out["per_target"].append({"settle": settle, "id": i, "n_memories": idx["n_memories"],
                                          "n_missing": idx["n_missing"], "n_own_missing": idx["n_own_missing"],
                                          "own_retrievable": f"{ok}/{tot}", "inject_s": inj_s})
                print(f"  settle={settle} {i}: n_mem={idx['n_memories']} coverage_missing={idx['n_missing']} "
                      f"own_missing={idx['n_own_missing']} own_retr={ok}/{tot} inj={inj_s}s", flush=True)
            d = max(1, len(n_mem))
            out["per_settle"][str(settle)] = {
                "n_ok": len(n_mem), "n_failed": n_fail,
                "mean_n_memories": round(sum(n_mem) / d, 2),
                "targets_with_any_coverage_miss": sum(x > 0 for x in n_miss),
                "targets_with_own_operand_failure": own_miss_targets,
                "own_operand_retrievable_frac": round(own_ok / max(1, own_tot), 3),
                "mean_inject_s": round(sum(injs) / d, 1)}
            (OUT / "settle_test.json").write_text(json.dumps(out, indent=2, default=str))
    finally:
        adapter.close()
    clean = [s for s in SETTLES if out["per_settle"][str(s)]["targets_with_own_operand_failure"] == 0
             and out["per_settle"][str(s)]["own_operand_retrievable_frac"] >= 0.99]
    out["recommended_settle"] = min(clean) if clean else max(SETTLES)
    (OUT / "settle_test.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n== SETTLE TEST ==")
    for s in SETTLES:
        p = out["per_settle"][str(s)]
        print(f"  settle={s}: own-operand failures on {p['targets_with_own_operand_failure']}/{len(ids)} targets, "
              f"own retrievable {p['own_operand_retrievable_frac']}, mean n_mem {p['mean_n_memories']}, "
              f"mean inject {p['mean_inject_s']}s")
    print(f"  -> RECOMMENDED settle = {out['recommended_settle']}s")
    print(f"  -> wrote {OUT/'settle_test.json'}")


if __name__ == "__main__":
    main()
