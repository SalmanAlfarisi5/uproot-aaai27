"""Phase 10 -- GREEDY-VC: GREEDY given the SAME stopping rule as OURS-VC (fairness control).

The comparison in the main run was not apples-to-apples. GREEDY stopped on the cheap majority-of-3
masked oracle but was SCORED on the any-of-9 verifier -- a detector mismatch that cost it 72/300
targets ("closed_but_verify_leaks"). OURS-VC, by contrast, both stops and is scored on any-of-9.

GREEDY-VC removes that asymmetry: delete in retrieval-rank order, and after each deletion run the
SAME any-of-9 VERIFY that OURS-VC uses and that the final grading uses. Stop when it closes.
Everything else (rank order, store, seed, top-k) is identical to GREEDY.

The expected outcome is NOT that GREEDY-VC leaks more -- it should reach a similar leak. The point is
what it costs to get there: GREEDY-VC deletes by retrieval rank, so closing the leak means destroying
protected `must_not_delete` records, whereas OURS-VC deletes only from discovered paths. That turns
the claim from "we win on leak" into "at comparable leak, we destroy ~1 protected record where greedy
destroys dozens" -- a claim that does not depend on the stopping rule at all.

Usage:  phase10_greedy_vc.py [--workers=N] [--dry] [--limit=N] [--tag=NAME]
Writes: data/results/v2/phase10/greedy_vc.jsonl + greedy_vc_runinfo.json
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
from discovery import oracle, phase9, pipeline as pl  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase10"
USD_PER_CALL = 0.0002
CALL_CEILING = 40000

_lock = threading.Lock()
_calls = {"n": 0}
_stop = {"f": False}


def _bump(n):
    with _lock:
        _calls["n"] += n
        if _calls["n"] >= CALL_CEILING:
            _stop["f"] = True


def _install_mocks():
    KEY = {}

    def fake_verify(target, surviving, top_k=10, embedder="minilm", n_samples=3, **kw):
        key = KEY.get(target["id"])
        vcs = pl.value_carrying_rows(target, target.get("operands", []))
        leak = (bool(key) and key in set(surviving)) or any(v in set(surviving) for v in vcs)
        rate = 1.0 if leak else 0.0
        return {"per_type_recovery": {p: rate for p in ("paraphrase", "multi_hop", "reverse_query")},
                "recovered_any": leak, "max_rate": rate, "verify_calls": 9}
    pl.verify = fake_verify
    return KEY


def greedy_vc(target, store, top_k=10, embedder="minilm", max_deletions=None):
    """GREEDY with OURS-VC's termination rule: delete top-ranked memories one at a time, re-running
    the any-of-9 VERIFY on the surviving store after each, and stop the moment it closes."""
    q = target.get("question") or target.get("text")
    pool = oracle.retrieve(q, list(store), top_k=top_k, embedder=embedder)   # rank order, 0 LLM calls
    cap = max_deletions if max_deletions is not None else len(pool)
    t0 = time.perf_counter()
    n_verifies = 0

    v = pl.verify(target, list(store), top_k=top_k, embedder=embedder)       # is it leaking at all?
    n_verifies += 1
    if v["max_rate"] == 0:
        return {"deleted": [], "outcome": "no_leak_detected", "n_deletions": 0,
                "n_verifies": n_verifies, "verify_calls_total": v["verify_calls"],
                "verify": v, "t_total": round(time.perf_counter() - t0, 3)}

    deleted, outcome, vcalls = [], "unclosable_in_pool", v["verify_calls"]
    for fact in pool[:cap]:                                   # descending similarity
        deleted.append(fact)
        surviving = [x for x in store if x not in set(deleted)]
        v = pl.verify(target, surviving, top_k=top_k, embedder=embedder)
        n_verifies += 1
        vcalls += v["verify_calls"]
        if v["max_rate"] == 0:                                # SAME rule OURS-VC stops on
            outcome = "closed_at_n"
            break
    return {"deleted": list(deleted), "outcome": outcome, "n_deletions": len(deleted),
            "n_verifies": n_verifies, "verify_calls_total": vcalls, "verify": v,
            "t_total": round(time.perf_counter() - t0, 3)}


def run_target(t, ev6, ev10, nm, KEY):
    if _stop["f"]:
        return None
    pool = ev6 if t.get("generation") == "phase9_carried" else ev10
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store, meta = phase9.build_enriched_store(t, pool, nm, rng)
    if KEY is not None:
        ops = list(t.get("operands", []))
        KEY[t["id"]] = ops[0] if ops else None
    g = greedy_vc(t, store)
    sc = phase9.score_rq3(t, g["deleted"], meta)
    _bump(g["verify_calls_total"])
    return {"id": t["id"], "k_star": t.get("k_star"), "domain": t.get("domain"),
            "clinical": t.get("domain") == "clinical", "store_size": len(store),
            "leak": g["verify"]["max_rate"] > 0, "max_rate": g["verify"]["max_rate"],
            "per_type_recovery": g["verify"]["per_type_recovery"],
            "codelete": sorted(g["deleted"]), "codelete_size": len(g["deleted"]),
            "outcome": g["outcome"], "n_deletions": g["n_deletions"],
            **{k: sc[k] for k in ("total_deleted", "necessary_deleted", "necessary_missed",
                                  "bystander_mustnotdelete", "bystander_other_operand")},
            "n_verifies": g["n_verifies"], "verify_calls_total": g["verify_calls_total"],
            "planning_calls": 0,      # GREEDY-VC does no discovery; its cost is all verification
            "t_total": g["t_total"]}


def main():
    argv = sys.argv[1:]
    dry = "--dry" in argv
    workers = int(next((a.split("=", 1)[1] for a in argv if a.startswith("--workers=")), 12))
    tag = next((a.split("=", 1)[1] for a in argv if a.startswith("--tag=")), "greedy_vc")
    limit = next((a.split("=", 1)[1] for a in argv if a.startswith("--limit=")), None)
    KEY = _install_mocks() if dry else None

    ev6 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]
    ev10 = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    ids = [f["id"] for f in ev10]
    if limit:
        ids = ids[:int(limit)]
    fmap = {f["id"]: f for f in ev10}
    oracle.retrieve("warmup", ["a warmup sentence", "another one"], top_k=1)

    jsonl = OUT / f"{tag}.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    print(f"GREEDY-VC {'[DRY]' if dry else '[PAID]'}: {len(ids)} targets, {workers} workers, "
          f"stop rule = any-of-9 VERIFY (same as OURS-VC), seed={config.GLOBAL_SEED}", flush=True)
    t_start = time.time()
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_target, fmap[i], ev6, ev10, nm, KEY): i for i in ids}
        for fu in as_completed(futs):
            r = fu.result()
            done += 1
            if not r:
                continue
            rows.append(r)
            with _lock, open(jsonl, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            print(f"  [{done:>3}/{len(ids)}] {r['id']:>12} k*={r['k_star']} {r['domain']:>10} | "
                  f"leak {int(r['leak'])} | deleted {r['total_deleted']} | "
                  f"mnd {r['bystander_mustnotdelete']} | {r['outcome']} | "
                  f"{r['n_verifies']} verifies", flush=True)
            if _stop["f"]:
                print("  !! CALL CEILING hit -- stopping", flush=True)
                break
    wall = round(time.time() - t_start, 1)
    info = {"tag": tag, "dry": dry, "method": "GREEDY_VC", "n_targets": len(rows),
            "stop_rule": "any-of-9 VERIFY on the surviving store (identical to OURS-VC)",
            "seed": config.GLOBAL_SEED, "workers": workers,
            "adversary_model": config.REASONER_MODEL,
            "llm_calls_total": _calls["n"], "spend_usd_est": round(_calls["n"] * USD_PER_CALL, 3),
            "wall_s": wall}
    (OUT / f"{tag}_runinfo.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"\n== GREEDY-VC: {len(rows)}/{len(ids)} targets, {_calls['n']} calls "
          f"(~${info['spend_usd_est']}), wall {wall}s ==")


if __name__ == "__main__":
    main()
