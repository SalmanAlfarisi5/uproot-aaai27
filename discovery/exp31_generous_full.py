"""3.1 -- generous-budget operating point on the FULL 127-target eval (attacks rejection risk #2).
Re-run OURS at seeds=8, no verdict cap, k_samples=5, oracle top_k=40, and report BOTH configs
(this GENEROUS vs the Phase-6 DEFAULT already on disk) as operating points on a cost/completeness
curve: calls/target, discovery coverage, leak, collateral, by k* stratum. (On the small eval stores
top_k=40 is a no-op; the budget knobs that bite are seeds/cap/k -- the cutoff knob is the scale
result, item 5.)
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
from discovery import pipeline as pl  # noqa: E402

RES = config.RESULTS_DIR / "v2"
USD_PER_CALL = 0.0002
CALL_CEILING = 60000   # ~$12 hard stop
_calls = {"n": 0}; _stop = {"f": False}
import threading  # noqa: E402
_lock = threading.Lock()


def store_for(t, allf):
    rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
    return pl.build_store(t, allf, rng)


def main():
    ev = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["facts"]
    rw = json.loads((config.FACTS_DIR / "v2" / "eval_set_phase6.json").read_text())["manifest"]["reweight_per_target"]
    default = {r["id"]: r["methods"]["OURS"] for r in json.loads((RES / "phase6_results.json").read_text())["rows"]}
    allf = ev

    def run(t):
        if _stop["f"]:
            return None
        store = store_for(t, allf)
        t0 = time.time()
        r = pl.run_ours(t, store, top_k=40, k=5, seeds_override=8, max_verdicts=10**9)
        with _lock:
            _calls["n"] += r["total_calls"]
            if _calls["n"] >= CALL_CEILING:
                _stop["f"] = True
        return {"id": t["id"], "k_star": t["k_star"], "domain": t["domain"], "latency": round(time.time()-t0,1),
                "GEN_calls": r["total_calls"], "GEN_disc": r["discovery_calls"],
                "GEN_covers": bool(r["fully_covers_gt"]), "GEN_leak": r["verify"]["max_rate"] > 0,
                "GEN_codelete": r["codelete_size"], "GEN_bystander": r["n_bystander_deleted"],
                "DEF_calls": default[t["id"]]["total_calls"], "DEF_covers": bool(default[t["id"]]["fully_covers_gt"]),
                "DEF_leak": default[t["id"]]["verify"]["max_rate"] > 0, "DEF_codelete": default[t["id"]]["codelete_size"]}

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = [r for r in ex.map(run, ev) if r]

    nonclin = [r for r in rows if r["domain"] != "clinical"]
    def by_k(rs, key):
        d = defaultdict(list)
        for r in rs: d[r["k_star"]].append(r[key])
        return {str(k): round(sum(v)/len(v), 3) for k, v in sorted(d.items())}
    def wm(rs, fn):
        num=den=0
        for r in rs:
            w=rw.get(str(r["k_star"]),1.0); num+=w*fn(r); den+=w
        return round(num/den,3)

    out = {"experiment": "generous_operating_point", "n": len(rows), "stopped_early": _stop["f"],
           "spend_usd": round(_calls["n"]*USD_PER_CALL, 2),
           "GENEROUS": {"config": "seeds=8, no cap, k=5, top_k=40",
                        "calls_by_k": by_k(rows, "GEN_calls"), "coverage_by_k": by_k(rows, "GEN_covers"),
                        "leak_by_k": by_k(nonclin, "GEN_leak"), "codelete_by_k": by_k(rows, "GEN_codelete"),
                        "leak_reweighted_nonclinical": wm(nonclin, lambda r: r["GEN_leak"]),
                        "bystander_total": sum(r["GEN_bystander"] for r in rows)},
           "DEFAULT": {"config": "seeds=2/3/4, cap=45, k=3, top_k=10 (Phase 6)",
                       "calls_by_k": by_k(rows, "DEF_calls"), "coverage_by_k": by_k(rows, "DEF_covers"),
                       "leak_by_k": by_k(nonclin, "DEF_leak"),
                       "leak_reweighted_nonclinical": wm(nonclin, lambda r: r["DEF_leak"])},
           "rows": rows}
    (RES / "generous_operating_point.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"== 3.1 GENEROUS vs DEFAULT (n={len(rows)}, spend ${out['spend_usd']}{' EARLY-STOP' if _stop['f'] else ''}) ==")
    print(f"  {'k*':>3} | {'DEF cov':>7} {'GEN cov':>7} | {'DEF leak':>8} {'GEN leak':>8} | {'DEF calls':>9} {'GEN calls':>9}")
    for k in ("1","2","3","4"):
        g=out["GENEROUS"]; d=out["DEFAULT"]
        print(f"  {k:>3} | {d['coverage_by_k'].get(k,'-'):>7} {g['coverage_by_k'].get(k,'-'):>7} | "
              f"{d['leak_by_k'].get(k,'-'):>8} {g['leak_by_k'].get(k,'-'):>8} | {d['calls_by_k'].get(k,'-'):>9} {g['calls_by_k'].get(k,'-'):>9}")
    print(f"  reweighted non-clinical leak: DEFAULT {out['DEFAULT']['leak_reweighted_nonclinical']} -> GENEROUS {out['GENEROUS']['leak_reweighted_nonclinical']}")
    print(f"  -> wrote {RES/'generous_operating_point.json'}")


if __name__ == "__main__":
    main()
