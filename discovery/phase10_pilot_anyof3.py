"""Phase 10 pilot -- any-of-3 oracle decision rule on the two failing strata only.
Changes ONLY oracle._RULE = "any" (>=1 of 3) vs majority (>=2 of 3). VERIFY unchanged. Stores are
rebuilt with each target's OWN cohort pool (carried=127, new=300) so only the rule differs.
Reports paths-found, 0->>=1 recoveries, leak, collateral (must_not_delete + total deleted), planning calls,
vs the majority-of-3 numbers.
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle  # noqa: E402
oracle._RULE = "any"          # <-- the ONLY change under test
from discovery import phase9  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase10"
USD = 0.0002


def main():
    ev6 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]           # 127-pool (carried)
    ev10 = json.load(open(V2 / "eval_set_phase10.json"))["facts"]          # 300-pool (new)
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    fmap = {f["id"]: f for f in ev10}
    maj = {}
    for fn in ("phase9/mem0_vector_all.jsonl", "phase10/mem0_vector_phase10new.jsonl"):
        for l in open(config.RESULTS_DIR / "v2" / fn):
            r = json.loads(l); maj[r["id"]] = r
    # select the two failing strata
    rel1 = [i for i, r in maj.items() if r["k_star"] == 1 and r["domain"] == "relational" and r["per_arm"]["OURS"]["leak"]]
    k4 = [i for i, r in maj.items() if r["k_star"] == 4 and not r["clinical"]]
    ids = rel1 + k4
    print(f"pilot any-of-3: {len(rel1)} relational-k1-leakers + {len(k4)} k*=4-nonclin = {len(ids)} targets", flush=True)
    oracle.retrieve("warmup", ["a", "b"], top_k=1)

    calls = 0
    rows = []
    jsonl = OUT / "pilot_anyof3.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    for i in ids:
        t = fmap[i]
        pool = ev6 if t.get("generation") == "phase9_carried" else ev10
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, meta = phase9.build_enriched_store(t, pool, nm, rng)
        ob = phase9.run_ours_both(t, store)
        ov = ob["variants"]["OURS"]
        sc = phase9.score_rq3(t, ov["codelete"], meta)
        calls += ob["discovery_calls"] + ov["verify_calls"] + ob["variants"]["OURS_no_purge"]["verify_calls"]
        m = maj[i]["per_arm"]["OURS"]
        row = {"id": i, "k_star": t["k_star"], "domain": t["domain"], "stratum": "rel_k1" if i in rel1 else "k4",
               "any3": {"n_paths_found": ob["n_paths_found"], "leak": ov["verify"]["max_rate"] > 0,
                        "total_deleted": sc["total_deleted"], "mnd": sc["bystander_mustnotdelete"],
                        "planning": ob["discovery_calls"]},
               "maj3": {"n_paths_found": maj[i]["n_paths_found"], "leak": m["leak"],
                        "total_deleted": m["total_deleted"], "mnd": m["bystander_mustnotdelete"],
                        "planning": maj[i]["discovery_calls"]}}
        rows.append(row)
        with open(jsonl, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(f"  {i:>10} {row['stratum']:>6}: paths {row['maj3']['n_paths_found']}->{row['any3']['n_paths_found']} "
              f"leak {int(row['maj3']['leak'])}->{int(row['any3']['leak'])} "
              f"del {row['maj3']['total_deleted']}->{row['any3']['total_deleted']} "
              f"mnd {row['maj3']['mnd']}->{row['any3']['mnd']} plan {row['maj3']['planning']}->{row['any3']['planning']}",
              flush=True)

    def agg(sub, key, fld):
        return round(sum(r[key][fld] for r in sub) / len(sub), 3) if sub else None
    out = {"experiment": "pilot_anyof3", "n": len(rows), "spend_usd": round(calls * USD, 3), "calls": calls}
    for lab, sub in (("rel_k1", [r for r in rows if r["stratum"] == "rel_k1"]),
                     ("k4", [r for r in rows if r["stratum"] == "k4"])):
        prev0 = [r for r in sub if r["maj3"]["n_paths_found"] == 0]
        now_found = sum(r["any3"]["n_paths_found"] >= 1 for r in prev0)
        out[lab] = {"n": len(sub),
                    "leak_maj": agg(sub, "maj3", "leak"), "leak_any": agg(sub, "any3", "leak"),
                    "paths_maj": agg(sub, "maj3", "n_paths_found"), "paths_any": agg(sub, "any3", "n_paths_found"),
                    "prev_0paths": len(prev0), "now_find_ge1_of_those": now_found,
                    "total_del_maj": agg(sub, "maj3", "total_deleted"), "total_del_any": agg(sub, "any3", "total_deleted"),
                    "mnd_maj": sum(r["maj3"]["mnd"] for r in sub), "mnd_any": sum(r["any3"]["mnd"] for r in sub),
                    "plan_maj": agg(sub, "maj3", "planning"), "plan_any": agg(sub, "any3", "planning")}
    (OUT / "pilot_anyof3_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n== PILOT any-of-3 (spend ${out['spend_usd']}, {calls} calls) ==")
    for lab in ("rel_k1", "k4"):
        s = out[lab]
        print(f"  [{lab}] n={s['n']} | leak {s['leak_maj']}->{s['leak_any']} | paths {s['paths_maj']}->{s['paths_any']} "
              f"| prev-0-path {s['prev_0paths']} now-find>=1 {s['now_find_ge1_of_those']} | "
              f"total_del {s['total_del_maj']}->{s['total_del_any']} | mnd {s['mnd_maj']}->{s['mnd_any']} | "
              f"plan {s['plan_maj']}->{s['plan_any']}")
    print(f"-> wrote {OUT/'pilot_anyof3_summary.json'}")


if __name__ == "__main__":
    main()
