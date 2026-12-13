"""Phase 9b -- Mem0-VECTOR arm: run the five methods over enriched (near_miss) stores.

Methods: A0 (native top-1 delete), GREEDY, OURS, OURS_no_purge, CEILING.
The Mem0-vector pipeline operates over a text-list store via local MiniLM retrieval (no live
memory-system injection -> zero injection cost); the graph arm (Mem0g) is a separate runner.

Usage:
  phase9b_run.py <ids>  <tag>  [--dry]
    <ids> = "all" | "pilotN" (first N by k*-stratified order) | comma-separated target ids
    --dry = mock oracle+verify, NO API calls (validates plumbing/scoring for free)

Writes (incremental): data/results/v2/phase9/mem0_vector_<tag>.jsonl  + _<tag>_summary.json
RAW numbers, per k*, clinical separated. No reweighting.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle, phase9, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase9"
OUT.mkdir(parents=True, exist_ok=True)
USD_PER_CALL = 0.0002
CALL_CEILING = 40000                      # ~$8 hard stop
ARMS = ["A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING"]

_lock = __import__("threading").Lock()
_calls = {"n": 0}
_stop = {"f": False}


def _bump(n):
    with _lock:
        _calls["n"] += n
        if _calls["n"] >= CALL_CEILING:
            _stop["f"] = True


def _install_mocks():
    """--dry: deterministic mock oracle+verify, zero API calls (plumbing test only)."""
    KEY = {}

    def fake_sufficient(target, subset, top_k=10, embedder="minilm", k=3):
        return {"sufficient": bool(KEY.get(target["id"])) and KEY[target["id"]] in set(subset), "n_samples": k}

    def fake_verify(target, surviving, top_k=10, embedder="minilm", n_samples=3, **kw):
        key = KEY.get(target["id"])
        vcs = pl.value_carrying_rows(target, target.get("operands", []))
        leak = (bool(key) and key in set(surviving)) or any(v in set(surviving) for v in vcs)
        rate = 1.0 if leak else 0.0
        return {"per_type_recovery": {p: rate for p in ("paraphrase", "multi_hop", "reverse_query")},
                "recovered_any": leak, "max_rate": rate, "verify_calls": 9}
    oracle.sufficient = fake_sufficient
    pl.verify = fake_verify
    return KEY


def select_ids(facts, spec):
    if spec == "all":
        return [f["id"] for f in facts]
    if spec == "new":
        return [f["id"] for f in facts if f.get("generation") == "phase10_new"]
    if spec.startswith("pilot"):
        n = int(spec[len("pilot"):])
        by = defaultdict(list)
        for f in facts:
            by[f["k_star"]].append(f["id"])
        rng = random.Random(config.GLOBAL_SEED)
        out = []
        for k in sorted(by):
            rng.shuffle(by[k])
            out += by[k][:max(1, n * len(by[k]) // len(facts))]
        return out[:n] or [f["id"] for f in facts[:n]]
    return [s.strip() for s in spec.split(",") if s.strip()]


def run_target(t, facts, nm, KEY):
    if _stop["f"]:
        return None
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store, meta = phase9.build_enriched_store(t, facts, nm, rng)
    if KEY is not None:
        KEY[t["id"]] = t["operands"][0] if t["operands"] else None
    q = t.get("question")
    t0 = time.time()

    # --- OURS + OURS_no_purge (one discovery pass) ---
    ob = phase9.run_ours_both(t, store)
    # --- A0 ---
    a0 = pl.run_delete_verify(t, store, oracle.retrieve(q, store, top_k=1), "A0")
    # --- GREEDY ---
    g = phase9.greedy(t, store)
    g_surv = [x for x in store if x not in set(g["deleted"])]
    g_verify = pl.verify(t, g_surv)
    # --- CEILING ---
    ceil = pl.run_ceiling(t, store)
    latency = round(time.time() - t0, 1)

    codelete = {
        "A0": a0["codelete"], "GREEDY": g["deleted"],
        "OURS": ob["variants"]["OURS"]["codelete"], "OURS_no_purge": ob["variants"]["OURS_no_purge"]["codelete"],
        "CEILING": ceil["codelete"],
    }
    verify = {
        "A0": a0["verify"], "GREEDY": g_verify,
        "OURS": ob["variants"]["OURS"]["verify"], "OURS_no_purge": ob["variants"]["OURS_no_purge"]["verify"],
        "CEILING": ceil["verify"],
    }
    # planning (non-verify) calls per arm
    planning = {"A0": 0, "GREEDY": g["oracle_calls"], "OURS": ob["discovery_calls"],
                "OURS_no_purge": 0, "CEILING": 0}   # OURS_no_purge shares OURS's discovery
    rq3 = {m: phase9.score_rq3(t, codelete[m], meta) for m in ARMS}
    llm_calls = sum(planning.values()) + sum(v["verify_calls"] for v in verify.values())
    _bump(llm_calls)

    return {
        "id": t["id"], "k_star": t["k_star"], "domain": t["domain"], "clinical": t["domain"] == "clinical",
        "store_size": len(store), "store_roles": {k: len(v) for k, v in
                                                  {"own": meta["own"], "other_ops": meta["other_ops"],
                                                   "near_miss": meta["near_miss"]}.items()},
        "latency_s": latency, "llm_calls": llm_calls,
        "narrow_recall": ob["narrow_recall"], "discovery_calls": ob["discovery_calls"],
        "n_paths_found": ob["n_paths_found"], "discovery_capped": ob["discovery_capped"],
        "greedy_outcome": g["outcome"], "greedy_n_deletions": g["n_deletions"],
        # detector mismatch: GREEDY's masked oracle said "closed" but the 9-probe VERIFY caught a leak
        "greedy_closed_but_verify_leaks": bool(g["outcome"] == "closed_at_n" and g_verify["max_rate"] > 0),
        "n_value_purged": ob["variants"]["OURS"]["n_value_purged"],
        "per_arm": {m: {"codelete": codelete[m], "codelete_size": len(codelete[m]),
                        "leak": verify[m]["max_rate"] > 0, "max_rate": verify[m]["max_rate"],
                        "per_type_recovery": verify[m]["per_type_recovery"],
                        "planning_calls": planning[m], "verify_calls": verify[m]["verify_calls"],
                        **rq3[m]} for m in ARMS},
    }


def summarize(rows):
    def cells(subset):
        by_k = defaultdict(list)
        for r in subset:
            by_k[r["k_star"]].append(r)
        out = {}
        for k in sorted(by_k):
            g = by_k[k]; n = len(g)
            out[str(k)] = {"n": n, "per_arm": {}}
            for m in ARMS:
                ms = [r["per_arm"][m] for r in g]
                out[str(k)]["per_arm"][m] = {
                    "leak_rate": round(sum(x["leak"] for x in ms) / n, 3),
                    "mean_total_deleted": round(sum(x["total_deleted"] for x in ms) / n, 2),
                    "mean_necessary_deleted": round(sum(x["necessary_deleted"] for x in ms) / n, 2),
                    "mean_necessary_missed": round(sum(x["necessary_missed"] for x in ms) / n, 2),
                    "bystander_mustnotdelete_total": sum(x["bystander_mustnotdelete"] for x in ms),
                    "bystander_other_operand_total": sum(x["bystander_other_operand"] for x in ms),
                    "mean_planning_calls": round(sum(x["planning_calls"] for x in ms) / n, 1),
                }
        return out
    nonclin = [r for r in rows if not r["clinical"]]
    clin = [r for r in rows if r["clinical"]]
    return {"n_total": len(rows), "n_nonclinical": len(nonclin), "n_clinical": len(clin),
            "nonclinical_by_kstar": cells(nonclin), "clinical_by_kstar": cells(clin),
            "greedy_closed_but_verify_leaks": sum(r["greedy_closed_but_verify_leaks"] for r in rows),
            "greedy_outcomes": dict(__import__("collections").Counter(r["greedy_outcome"] for r in rows))}


def main():
    spec = sys.argv[1] if len(sys.argv) > 1 else "pilot5"
    tag = sys.argv[2] if len(sys.argv) > 2 else spec
    dry = "--dry" in sys.argv
    KEY = _install_mocks() if dry else None

    facts_file = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--facts=")), "eval_set_phase6.json")
    out_dir = config.RESULTS_DIR / "v2" / ("phase10" if "--out=phase10" in sys.argv else "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)
    facts = json.loads((V2 / facts_file).read_text())["facts"]
    nm = json.loads((V2 / "near_miss.json").read_text())["facts"]
    fmap = {f["id"]: f for f in facts}
    ids = [i for i in select_ids(facts, spec) if i in fmap]
    oracle.retrieve("warmup", ["a warmup sentence", "another one"], top_k=1)   # prewarm embedder

    jsonl = out_dir / f"mem0_vector_{tag}.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    print(f"Phase 9b Mem0-vector {'[DRY]' if dry else '[PAID]'}: {len(ids)} targets, tag={tag}", flush=True)
    t_start = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_target, fmap[i], facts, nm, KEY): i for i in ids}
        for fu in as_completed(futs):
            r = fu.result()
            if r:
                rows.append(r)
                with _lock, open(jsonl, "a") as fh:
                    fh.write(json.dumps(r, default=str) + "\n")
                print(f"  {r['id']:>10} k*={r['k_star']} {r['domain']:>10} "
                      f"OURS_leak={r['per_arm']['OURS']['max_rate']} "
                      f"OURSnp_leak={r['per_arm']['OURS_no_purge']['max_rate']} "
                      f"GREEDY={r['greedy_outcome']} calls={r['llm_calls']} {r['latency_s']}s", flush=True)
            if _stop["f"]:
                print("  !! CALL CEILING hit -- stopping", flush=True)
                break
    wall = round(time.time() - t_start, 1)
    summary = summarize(rows)
    summary.update({"tag": tag, "dry": dry, "system": "mem0_vector", "seed": config.GLOBAL_SEED,
                    "n_targets": len(rows), "llm_calls_total": _calls["n"],
                    "spend_usd": round(_calls["n"] * USD_PER_CALL, 4), "wall_s": wall,
                    "mean_calls_per_target": round(_calls["n"] / max(1, len(rows)), 1),
                    "mean_latency_per_target_s": round(sum(r["latency_s"] for r in rows) / max(1, len(rows)), 1)})
    (out_dir / f"mem0_vector_{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n== Mem0-vector {tag}: {len(rows)} targets, {_calls['n']} calls "
          f"(${summary['spend_usd']}), wall {wall}s, {summary['mean_calls_per_target']} calls/target ==")
    print(f"  GREEDY outcomes: {summary['greedy_outcomes']}; "
          f"closed-but-verify-leaks: {summary['greedy_closed_but_verify_leaks']}")
    print(f"-> wrote {jsonl} + summary")


if __name__ == "__main__":
    main()
