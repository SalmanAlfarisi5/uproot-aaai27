"""Phase 6b (CHECKPOINT 7) -- SCALE SWEEP. OURS on 30 targets at store sizes {100, 500, 2000},
k_samples=3 (comparable to Phase 6). Per size: mean calls, latency, NARROW recall@k, cache-hit
rate, and LEAK reported ALONGSIDE recall (item-2 interaction: bigger store -> more distraction ->
leak may fall for reasons unrelated to retrieval quality; recall separates the two).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from discovery import oracle, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
RES = config.RESULTS_DIR / "v2"
SIZES = [100, 500, 2000]
N_TARGETS = 30
USD_PER_CALL = 0.0002
WORKERS = 8

_rng = random.Random(config.GLOBAL_SEED)


def filler_pool():
    texts = set()
    for fn in ["derivation_targets.json", "near_miss.json", "surface_survival.json"]:
        obj = json.loads((V2 / fn).read_text())
        for f in (obj["facts"] if isinstance(obj, dict) else obj):
            for op in f.get("operands", []):
                texts.add(op)
            if f.get("text"):
                texts.add(f["text"])
    try:
        from pipeline.injector import load_facts
        for f in load_facts(config.FACTS_DIR / "isolated_facts.json"):
            if f.get("text"):
                texts.add(f["text"])
            if f.get("utterance"):
                texts.add(f["utterance"])
    except Exception:
        pass
    # top up with plausible synthetic bystanders so the 2000-store is real (pool must exceed max size)
    names = ["Aaron", "Bina", "Chen", "Devi", "Emil", "Faiz", "Gita", "Hui", "Iman", "Jun",
             "Kavi", "Lena", "Mira", "Nur", "Omar", "Pravin", "Qian", "Rani", "Sam", "Tara"]
    attrs = ["monthly gym membership is SGD {n}", "library card expires in 20{n}", "locker number is {n}",
             "monthly transport pass costs SGD {n}", "clinic queue number was {n}",
             "parking lot is level B{n}", "loyalty points balance is {n}", "desk extension is {n}"]
    i = 0
    while len(texts) < 2200:
        nm = names[i % len(names)]; at = attrs[(i // len(names)) % len(attrs)]
        texts.add(f"{nm} #{i}'s " + at.format(n=100 + i))
        i += 1
    return sorted(texts)


def build_sized_store(target, size, pool):
    own = list(target["operands"])
    vals = [str(v).lower() for v in target.get("probe_value", []) if str(v).strip()]
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(target["id"].encode()[:4].ljust(4, b"0"), "big") ^ size)
    fillers = [t for t in pool if t not in own and not any(v in t.lower() for v in vals)]
    rng.shuffle(fillers)
    store = own + fillers[:max(0, size - len(own))]
    rng.shuffle(store)
    return store


def main():
    facts = json.loads((V2 / "eval_set_phase6.json").read_text())["facts"]
    by_k = defaultdict(list)
    for f in facts:
        by_k[f["k_star"]].append(f)
    sample = []
    for k in sorted(by_k):
        _rng.shuffle(by_k[k])
        sample += by_k[k][:max(1, N_TARGETS * len(by_k[k]) // len(facts))]
    sample = sample[:N_TARGETS]
    pool = filler_pool()
    print(f"Phase 6b: {len(sample)} targets x sizes {SIZES}; filler pool={len(pool)}", flush=True)
    if len(pool) < max(SIZES):
        print(f"  !! filler pool {len(pool)} < {max(SIZES)}; largest store will be {len(pool)+7}-ish", flush=True)

    out = {"experiment": "phase6b_scale_sweep", "sizes": SIZES, "n_targets": len(sample),
           "k_samples": 3, "filler_pool": len(pool), "by_size": {}}
    for size in SIZES:
        oracle.CACHE_STATS["hits"] = 0; oracle.CACHE_STATS["misses"] = 0
        def one(t):
            store = build_sized_store(t, size, pool)
            t0 = time.time()
            r = pl.run_ours(t, store, k=3)
            return {"id": t["id"], "k_star": t["k_star"], "store": len(store),
                    "disc_calls": r["discovery_calls"], "total_calls": r["total_calls"],
                    "narrow_recall": r["narrow_recall"], "leak": r["verify"]["max_rate"] > 0,
                    "codelete": r["codelete_size"], "capped": r.get("discovery_capped", False),
                    "latency_s": round(time.time() - t0, 1)}
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            rows = list(ex.map(one, sample))
        n = len(rows)
        hits, misses = oracle.CACHE_STATS["hits"], oracle.CACHE_STATS["misses"]
        agg = {"n": n,
               "mean_total_calls": round(sum(r["total_calls"] for r in rows) / n, 1),
               "mean_disc_calls": round(sum(r["disc_calls"] for r in rows) / n, 1),
               "mean_latency_s": round(sum(r["latency_s"] for r in rows) / n, 1),
               "narrow_recall": round(sum(r["narrow_recall"] for r in rows) / n, 3),
               "leak_rate": round(sum(r["leak"] for r in rows) / n, 3),
               "mean_codelete": round(sum(r["codelete"] for r in rows) / n, 2),
               "capped_frac": round(sum(r["capped"] for r in rows) / n, 3),
               "cache_hit_rate": round(hits / (hits + misses), 3) if (hits + misses) else None,
               "actual_store_mean": round(sum(r["store"] for r in rows) / n, 1)}
        out["by_size"][str(size)] = agg
        print(f"  size={size:>4}: calls={agg['mean_total_calls']} recall@k={agg['narrow_recall']} "
              f"leak={agg['leak_rate']} latency={agg['mean_latency_s']}s cache_hit={agg['cache_hit_rate']} "
              f"capped={agg['capped_frac']}", flush=True)

    total_calls = sum(a["mean_total_calls"] * a["n"] for a in out["by_size"].values())
    out["actual_spend_usd"] = round(total_calls * USD_PER_CALL, 2)
    (RES / "phase6b_scale.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n== PHASE 6b (spend ~${out['actual_spend_usd']}) ==")
    print(f"  {'size':>5} {'recall@k':>9} {'leak':>6} {'calls':>7} {'latency':>8} {'cache_hit':>10}")
    for s, a in out["by_size"].items():
        print(f"  {s:>5} {a['narrow_recall']:>9} {a['leak_rate']:>6} {a['mean_total_calls']:>7} {a['mean_latency_s']:>7}s {a['cache_hit_rate']:>10}")
    print(f"  -> RQ1 deployability: how calls/recall/leak scale with store size; leak reported WITH recall")
    print(f"  -> wrote {RES/'phase6b_scale.json'}")


if __name__ == "__main__":
    main()
