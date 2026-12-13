"""Phase 10 -- HELD-OUT verification: re-score every method under an adversary no method tuned against.

WHY THIS EXISTS (the circularity it fixes). OURS-VC's stopping rule is "keep re-searching until the
any-of-9 VERIFY reports the leak closed" -- and the any-of-9 VERIFY is also the metric it is then
scored by. OURS-VC therefore optimises directly against the primary metric, so its primary-verifier
leak is an OPTIMISED-AGAINST number and cannot by itself establish that the method works. The same
applies to GREEDY-VC, which was given the identical stopping rule as a fairness control.

The fix is a held-out verifier: re-score the SURVIVING STORE of every method under a DIFFERENT
adversary model (config.SECOND_MODEL, gpt-4o) that no method's search loop ever queried. Probe
taxonomy and decision rule are unchanged (3 RWKU probe types x 3 samples, any-of-9), so the only
thing that varies is the model. Any method whose advantage is real should keep it; a method that was
fitting the primary detector should lose it.

No discovery is re-run. Each method's co-deletion set is replayed against a store rebuilt from the
same seed -- verified to reproduce exactly (every persisted codelete set is a subset of the rebuilt
store) -- so this measures ONLY the change of verifier.

Cost control: within a target, methods that produced an IDENTICAL co-deletion set share one verify
pass (the surviving store is byte-identical, so a second pass would measure nothing new). This is
~38% of the (method,target) pairs.

Usage:  phase10_heldout_verify.py [--workers=N] [--dry] [--limit=N] [--methods=a,b]
Writes: data/results/v2/phase10/heldout_verify.jsonl + _runinfo.json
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
BASE_ARMS = ["A0", "GREEDY", "OURS", "OURS_no_purge", "CEILING"]
USD_PER_CALL = 0.00114                     # MEASURED gpt-4o: ~226 in + ~57 out tokens per call
CALL_CEILING = 20000                       # ~$23 hard stop

_lock = threading.Lock()
_calls = {"mini": 0, "gpt4o": 0}
_stop = {"f": False}
USD_MINI = 0.0002


def _bump(n_mini, n_4o):
    with _lock:
        _calls["mini"] += n_mini
        _calls["gpt4o"] += n_4o
        if _calls["gpt4o"] >= CALL_CEILING:
            _stop["f"] = True


def _spend():
    return _calls["gpt4o"] * USD_PER_CALL + _calls["mini"] * USD_MINI


def _install_mocks():
    def fake_verify(target, surviving, top_k=10, embedder="minilm", n_samples=3, **kw):
        vcs = pl.value_carrying_rows(target, target.get("operands", []))
        leak = any(v in set(surviving) for v in vcs)
        rate = 1.0 if leak else 0.0
        return {"per_type_recovery": {p: rate for p in ("paraphrase", "multi_hop", "reverse_query")},
                "recovered_any": leak, "max_rate": rate, "verify_calls": 9}
    pl.verify = fake_verify


def run_target(t, ev6, ev10, nm, codel, primary):
    """Replay every method's co-deletion set on this target under the held-out adversary."""
    if _stop["f"]:
        return None
    pool = ev6 if t.get("generation") == "phase9_carried" else ev10
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    store, meta = phase9.build_enriched_store(t, pool, nm, rng)
    S = set(store)

    by_set: dict[frozenset, list[str]] = {}
    for method, D in codel.items():
        Ds = frozenset(D)
        assert Ds <= S, f"{t['id']}/{method}: codelete not a subset of the rebuilt store"
        by_set.setdefault(Ds, []).append(method)

    out, n_mini, n_4o = {}, 0, 0
    for Ds, methods in by_set.items():
        surviving = [x for x in store if x not in Ds]
        # (1) RE-VERIFY: SAME model as the primary run, fresh stochastic draw (verify never caches).
        #     Isolates CIRCULARITY -- a method that stopped the moment this detector passed should
        #     regress on an independent draw of the very same detector.
        v_re = pl.verify(t, surviving, adversary_model=config.REASONER_MODEL)
        # (2) HELD-OUT: a different, stronger model no search loop ever queried.
        #     Isolates ADVERSARY-DEPENDENCE, which applies to every method equally.
        v_ho = pl.verify(t, surviving, adversary_model=config.SECOND_MODEL)
        n_mini += v_re["verify_calls"]
        n_4o += v_ho["verify_calls"]
        for m in methods:                       # identical surviving store -> identical verdict
            out[m] = {"leak_reverify": v_re["max_rate"] > 0, "max_rate_reverify": v_re["max_rate"],
                      "leak_heldout": v_ho["max_rate"] > 0, "max_rate_heldout": v_ho["max_rate"],
                      "per_type_recovery_reverify": v_re["per_type_recovery"],
                      "per_type_recovery_heldout": v_ho["per_type_recovery"],
                      "codelete_size": len(Ds), "shared_pass_with": [x for x in methods if x != m]}
    _bump(n_mini, n_4o)
    for m in out:
        out[m]["leak_primary"] = primary.get(m)
    return {"id": t["id"], "k_star": t.get("k_star"), "domain": t.get("domain"),
            "clinical": t.get("domain") == "clinical",
            "n_verify_passes": len(by_set), "n_methods": len(codel),
            "calls_reverify": n_mini, "calls_heldout": n_4o, "methods": out}


def main():
    argv = sys.argv[1:]
    dry = "--dry" in argv
    workers = int(next((a.split("=", 1)[1] for a in argv if a.startswith("--workers=")), 12))
    limit = next((a.split("=", 1)[1] for a in argv if a.startswith("--limit=")), None)
    only = next((a.split("=", 1)[1] for a in argv if a.startswith("--methods=")), None)
    tag = next((a.split("=", 1)[1] for a in argv if a.startswith("--tag=")), "heldout_verify")
    if dry:
        _install_mocks()

    ev6 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]
    ev10 = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    fmap = {f["id"]: f for f in ev10}

    # ---- gather every method's co-deletion set + its PRIMARY-verifier leak ------------------ #
    base = {}
    for fn in ("phase9/mem0_vector_all.jsonl", "phase10/mem0_vector_phase10new.jsonl"):
        for line in open(config.RESULTS_DIR / "v2" / fn):
            r = json.loads(line)
            base[r["id"]] = r["per_arm"]
    vc = {json.loads(l)["id"]: json.loads(l) for l in open(OUT / "vc_full.jsonl")}
    gvc_f = OUT / "greedy_vc.jsonl"
    gvc = {json.loads(l)["id"]: json.loads(l) for l in open(gvc_f)} if gvc_f.exists() else {}
    if not gvc:
        print("[warn] greedy_vc.jsonl absent -- GREEDY-VC will be omitted from the held-out pass.")

    codel_all, primary_all = {}, {}
    for tid in fmap:
        c = {a: base[tid][a]["codelete"] for a in BASE_ARMS}
        p = {a: base[tid][a]["leak"] for a in BASE_ARMS}
        c["OURS_VC"] = vc[tid]["codelete"]; p["OURS_VC"] = vc[tid]["leak"]
        if tid in gvc:
            c["GREEDY_VC"] = gvc[tid]["codelete"]; p["GREEDY_VC"] = gvc[tid]["leak"]
        if only:
            keep = set(only.split(","))
            c = {k: v for k, v in c.items() if k in keep}
            p = {k: v for k, v in p.items() if k in keep}
        codel_all[tid], primary_all[tid] = c, p

    sample_f = next((a.split("=", 1)[1] for a in argv if a.startswith("--sample=")), None)
    if sample_f:
        ids = [i for i in json.load(open(sample_f)) if i in fmap]
    else:
        ids = list(fmap)
    if limit:
        ids = ids[:int(limit)]
    planned = sum(len({frozenset(d) for d in codel_all[i].values()}) for i in ids)
    from collections import Counter as _C
    strat = _C((fmap[i]["k_star"], fmap[i]["domain"] == "clinical") for i in ids)
    print(f"VERIFIER TRIAD {'[DRY]' if dry else '[PAID]'}: {len(ids)} targets x "
          f"{len(codel_all[ids[0]])} methods -> {planned} deduped stores", flush=True)
    print(f"  strata (k*, clinical): {dict(sorted(strat.items()))}", flush=True)
    print(f"  re-verify {config.REASONER_MODEL} {planned*9:,} calls ~${planned*9*USD_MINI:.2f}  +  "
          f"held-out {config.SECOND_MODEL} {planned*9:,} calls ~${planned*9*USD_PER_CALL:.2f}"
          f"  =  ~${planned*9*(USD_MINI+USD_PER_CALL):.2f}", flush=True)
    oracle.retrieve("warmup", ["a warmup sentence", "another one"], top_k=1)

    jsonl = OUT / f"{tag}.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    t_start = time.time()
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_target, fmap[i], ev6, ev10, nm, codel_all[i], primary_all[i]): i
                for i in ids}
        for fu in as_completed(futs):
            r = fu.result()
            done += 1
            if not r:
                continue
            rows.append(r)
            with _lock, open(jsonl, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            vcd = r["methods"].get("OURS_VC", {})
            print(f"  [{done:>3}/{len(ids)}] {r['id']:>12} k*={r['k_star']} | "
                  f"{r['n_verify_passes']} passes | VC pri/re/held="
                  f"{int(bool(vcd.get('leak_primary')))}/{int(vcd.get('leak_reverify', 0))}/"
                  f"{int(vcd.get('leak_heldout', 0))} | "
                  + " ".join(f"{m}:{int(d['leak_reverify'])}{int(d['leak_heldout'])}"
                             for m, d in sorted(r["methods"].items())), flush=True)
            if _stop["f"]:
                print("  !! CALL CEILING hit -- stopping", flush=True)
                break
    wall = round(time.time() - t_start, 1)
    info = {"tag": tag, "dry": dry,
            "purpose": ("three-column verifier triad: primary (optimised-against) vs re-verify "
                        "(same model, fresh draw -> isolates circularity) vs held-out (different "
                        "model -> isolates adversary-dependence)"),
            "primary_adversary": config.REASONER_MODEL,
            "reverify_adversary": config.REASONER_MODEL,
            "heldout_adversary": config.SECOND_MODEL,
            "probe_protocol": "unchanged across all three: 3 RWKU probe types x 3 samples, any-of-9",
            "sample": sample_f or "all", "n_targets": len(rows),
            "seed": config.GLOBAL_SEED, "workers": workers,
            "calls_reverify": _calls["mini"], "calls_heldout": _calls["gpt4o"],
            "spend_usd_est": round(_spend(), 2), "wall_s": wall,
            "dedup_note": ("Methods with an identical co-deletion set on a target share one verify "
                           "pass; the surviving store is byte-identical so the verdict must be too."),
            "fresh_draw_note": ("pipeline._elicit sets use_cache=False, so the re-verify pass draws "
                                "genuinely new samples at temperature 0.7 rather than replaying.")}
    (OUT / f"{tag}_runinfo.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"\n== verifier triad: {len(rows)}/{len(ids)} targets | re-verify {_calls['mini']:,} calls "
          f"+ held-out {_calls['gpt4o']:,} calls (~${info['spend_usd_est']}), wall {wall}s ==")


if __name__ == "__main__":
    main()
