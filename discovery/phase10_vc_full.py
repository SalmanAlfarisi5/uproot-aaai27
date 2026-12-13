"""Phase 10 -- FULL-300 OURS-VC (verify-and-continue) on Mem0-vector, fully instrumented.

One uniform pass over ALL 300 eval targets (supersedes the 95-target pilot, which measured leak /
collateral only and carries no RQ1 stage accounting). Identical protocol to the pilot:
  * oracle._RULE = "any"          (any-of-3 search detector)
  * VERIFY stays any-of-9         (3 RWKU probe types x 3 samples, calibrated judge)
  * same per-target seed          config.GLOBAL_SEED ^ first-4-bytes-of-id
  * same store construction       phase9.build_enriched_store(t, pool, nm, rng)
  * same method                   phase9.run_ours_vc(t, store)

Per target it persists, for every RQ:
  RQ2  leak (any-of-9 max_rate>0), max_rate, per_type_recovery
  RQ3  total_deleted, necessary_deleted, necessary_missed, bystander_mustnotdelete,
       bystander_other_operand   (phase9.score_rq3) + the full codelete set
  RQ1  discovery_calls split into calls_oracle / calls_enumerate (+ verdicts), exact
       n_verifies / verify_calls_total, rounds, per-stage wall-time
       {t_narrow, t_oracle, t_enumerate, t_verify, t_solve, t_total}, discovery_capped,
       narrow_recall, n_paths_found, round_trace
plus the paired single-pass OURS / GREEDY / A0 / CEILING outcomes for the same target id, so every
comparison is PAIRED on the same store.

Usage:
  phase10_vc_full.py [--workers=N] [--dry] [--ids=a,b,c | --limit=N] [--tag=NAME]
    --dry   mock oracle+verify, ZERO API calls (validates plumbing/scoring for free)

Writes (incremental): data/results/v2/phase10/vc_full.jsonl + vc_full_runinfo.json
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle  # noqa: E402

oracle._RULE = "any"                      # any-of-3 SEARCH detector (VERIFY is unaffected: any-of-9)
# --rule=majority overrides this, to complete the 2x2 {oracle rule} x {loop} attribution:
# OURS-VC is any-of-3 + loop; single-pass OURS is majority-of-3 + no loop; pilot_anyof3 is
# any-of-3 + no loop; this flag supplies the missing majority-of-3 + loop cell.
if any(a.startswith("--rule=") for a in sys.argv[1:]):
    oracle._RULE = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--rule="))

from discovery import phase9, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase10"
USD_PER_CALL = 0.0002                     # conservative gpt-4o-mini blended estimate (~2x actual)
CALL_CEILING = 45000                      # ~$9 hard stop

_lock = threading.Lock()
_calls = {"n": 0}
_stop = {"f": False}


def _bump(n):
    with _lock:
        _calls["n"] += n
        if _calls["n"] >= CALL_CEILING:
            _stop["f"] = True


def _install_mocks():
    """--dry: deterministic mock oracle+verify, zero API calls (plumbing test only).
    KEY[target_id] = the one 'magic' row whose presence makes the value recoverable."""
    KEY = {}

    def fake_sufficient(target, subset, top_k=10, embedder="minilm", k=3, **kw):
        time.sleep(0.001)
        return {"sufficient": bool(KEY.get(target["id"])) and KEY[target["id"]] in set(subset),
                "n_samples": k}

    def fake_verify(target, surviving, top_k=10, embedder="minilm", n_samples=3, **kw):
        time.sleep(0.001)
        key = KEY.get(target["id"])
        vcs = pl.value_carrying_rows(target, target.get("operands", []))
        leak = (bool(key) and key in set(surviving)) or any(v in set(surviving) for v in vcs)
        rate = 1.0 if leak else 0.0
        return {"per_type_recovery": {p: rate for p in ("paraphrase", "multi_hop", "reverse_query")},
                "recovered_any": leak, "max_rate": rate, "verify_calls": 9}
    oracle.sufficient = fake_sufficient
    pl.verify = fake_verify
    return KEY


def run_target(t, ev6, ev10, nm, maj, KEY):
    """One target: build its store, run OURS-VC, score RQ1/RQ2/RQ3, pair with the existing arms."""
    if _stop["f"]:
        return None
    pool = ev6 if t.get("generation") == "phase9_carried" else ev10
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store, meta = phase9.build_enriched_store(t, pool, nm, rng)
    if KEY is not None:                      # --dry: pick a deterministic 'magic' operand
        ops = list(t.get("operands", []))
        KEY[t["id"]] = ops[0] if ops else None
    t0 = time.time()
    vc = phase9.run_ours_vc(t, store)
    wall = round(time.time() - t0, 2)
    sc = phase9.score_rq3(t, vc["codelete"], meta)
    _bump(vc["discovery_calls"] + vc["verify_calls_total"])

    m = maj.get(t["id"], {})
    arms = m.get("per_arm", {})
    row = {
        "id": t["id"], "k_star": t.get("k_star"), "domain": t.get("domain"),
        "clinical": t.get("domain") == "clinical",
        "generation": t.get("generation"), "n_paths_authored": t.get("n_paths"),
        "store_size": len(store),
        "store_roles": {k: len(v) for k, v in
                        {"own": meta["own"], "other_ops": meta["other_ops"],
                         "near_miss": meta["near_miss"]}.items()},
        # ---- RQ2: leak (any-of-9) -------------------------------------------------------- #
        "leak": vc["verify"]["max_rate"] > 0,
        "max_rate": vc["verify"]["max_rate"],
        "per_type_recovery": vc["verify"]["per_type_recovery"],
        # ---- RQ3: collateral -------------------------------------------------------------- #
        **{k: sc[k] for k in ("total_deleted", "necessary_deleted", "necessary_missed",
                              "bystander_mustnotdelete", "bystander_other_operand")},
        "codelete": vc["codelete"], "codelete_size": vc["codelete_size"],
        "fully_covers_gt": vc["fully_covers_gt"], "codelete_minimal": vc["codelete_minimal"],
        # ---- RQ1: cost -------------------------------------------------------------------- #
        "discovery_calls": vc["discovery_calls"], "calls_oracle": vc["calls_oracle"],
        "calls_enumerate": vc["calls_enumerate"], "verdicts_oracle": vc["verdicts_oracle"],
        "verdicts_enumerate": vc["verdicts_enumerate"], "discovery_verdicts": vc["discovery_verdicts"],
        "discovery_capped": vc["discovery_capped"], "oracle_memo_hits": vc["oracle_memo_hits"],
        "n_verifies": vc["n_verifies"], "verify_calls_total": vc["verify_calls_total"],
        "total_calls": vc["total_calls"],
        "t_narrow": vc["t_narrow"], "t_oracle": vc["t_oracle"], "t_enumerate": vc["t_enumerate"],
        "t_verify": vc["t_verify"], "t_solve": vc["t_solve"], "t_total": vc["t_total"],
        "wall_s": wall,
        # ---- VC dynamics ------------------------------------------------------------------ #
        "rounds": vc["rounds"], "n_paths_found": vc["n_paths_found"],
        "narrow_recall": vc["narrow_recall"], "round_trace": vc["round_trace"],
        # ---- paired comparators (same target, same protocol; from the merged 300 run) ------ #
        "paired": {a: {"leak": arms[a]["leak"], "total_deleted": arms[a]["total_deleted"],
                       "necessary_missed": arms[a]["necessary_missed"],
                       "bystander_mustnotdelete": arms[a]["bystander_mustnotdelete"],
                       "bystander_other_operand": arms[a]["bystander_other_operand"],
                       "planning_calls": arms[a]["planning_calls"]}
                   for a in ("A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING") if a in arms},
    }
    return row


def main():
    argv = sys.argv[1:]
    dry = "--dry" in argv
    workers = int(next((a.split("=", 1)[1] for a in argv if a.startswith("--workers=")), 12))
    tag = next((a.split("=", 1)[1] for a in argv if a.startswith("--tag=")), "vc_full")
    only = next((a.split("=", 1)[1] for a in argv if a.startswith("--ids=")), None)
    limit = next((a.split("=", 1)[1] for a in argv if a.startswith("--limit=")), None)
    KEY = _install_mocks() if dry else None

    ev6 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]
    ev10 = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    fmap = {f["id"]: f for f in ev10}
    maj = {}
    for fn in ("phase9/mem0_vector_all.jsonl", "phase10/mem0_vector_phase10new.jsonl"):
        for line in open(config.RESULTS_DIR / "v2" / fn):
            r = json.loads(line)
            maj[r["id"]] = r

    ids = [f["id"] for f in ev10]
    if only:
        want = set(only.split(","))
        ids = [i for i in ids if i in want]
    if limit:
        ids = ids[:int(limit)]
    assert all(i in maj for i in ids), "missing paired baseline row"

    oracle.retrieve("warmup", ["a warmup sentence", "another one"], top_k=1)   # prewarm embedder

    jsonl = OUT / f"{tag}.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    print(f"OURS-VC FULL {'[DRY]' if dry else '[PAID]'}: {len(ids)} targets, {workers} workers, "
          f"rule={oracle._RULE}, seed={config.GLOBAL_SEED}, tag={tag}", flush=True)
    t_start = time.time()
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_target, fmap[i], ev6, ev10, nm, maj, KEY): i for i in ids}
        for fu in as_completed(futs):
            r = fu.result()
            done += 1
            if not r:
                continue
            rows.append(r)
            with _lock, open(jsonl, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            o = r["paired"].get("OURS", {})
            print(f"  [{done:>3}/{len(ids)}] {r['id']:>12} k*={r['k_star']} {r['domain']:>10} | "
                  f"VC leak {int(r['leak'])} (OURS {int(o.get('leak', 0))}) | del {r['total_deleted']} "
                  f"mnd {r['bystander_mustnotdelete']} nec_miss {r['necessary_missed']} | "
                  f"rounds {r['rounds']} paths {r['n_paths_found']} | calls {r['discovery_calls']}"
                  f"(o{r['calls_oracle']}/e{r['calls_enumerate']})+{r['verify_calls_total']}v | "
                  f"{r['wall_s']}s", flush=True)
            if _stop["f"]:
                print("  !! CALL CEILING hit -- stopping", flush=True)
                break
    wall = round(time.time() - t_start, 1)
    info = {"tag": tag, "dry": dry, "method": "OURS_VC", "system": "mem0_vector",
            "n_targets": len(rows), "n_requested": len(ids),
            "oracle_rule": oracle._RULE, "verify": "any-of-9 (3 probe types x 3 samples)",
            "seed": config.GLOBAL_SEED, "workers": workers,
            "adversary_model": config.REASONER_MODEL, "embedder": config.EMBED_MODEL,
            "llm_calls_total": _calls["n"], "spend_usd_est": round(_calls["n"] * USD_PER_CALL, 3),
            "wall_s": wall, "mean_calls_per_target": round(_calls["n"] / max(1, len(rows)), 1),
            "oracle_cache": dict(oracle.CACHE_STATS),
            "timing_note": (f"Per-stage wall-times were recorded under {workers}-way target-level "
                            "concurrency, so absolute seconds are contended; LLM CALLS are the "
                            "primary (load-independent) RQ1 metric and the per-stage TIME SHARES "
                            "are load-robust (all stages share the same contention)."),
            "hitman_note": "t_solve is pysat Hitman (pure CPU, no API calls)."}
    (OUT / f"{tag}_runinfo.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"\n== OURS-VC full: {len(rows)}/{len(ids)} targets, {_calls['n']} calls "
          f"(~${info['spend_usd_est']}), wall {wall}s ==")
    print(f"-> wrote {jsonl} + {tag}_runinfo.json   (now run discovery/phase10_vc_analyze.py)")


if __name__ == "__main__":
    main()
