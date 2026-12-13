"""Phase 10 pilot -- OURS-VC (verify-and-continue) on the two strata where OURS loses.
Oracle any-of-3 (oracle._RULE='any'); VERIFY any-of-9 unchanged. Stores rebuilt with each target's own
cohort pool. Compares OURS-VC to current single-pass OURS and to GREEDY.
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from discovery import oracle  # noqa: E402
oracle._RULE = "any"
from discovery import phase9  # noqa: E402

V2 = config.FACTS_DIR / "v2"
OUT = config.RESULTS_DIR / "v2" / "phase10"
USD = 0.0002


def main():
    ev6 = json.load(open(V2 / "eval_set_phase6.json"))["facts"]
    ev10 = json.load(open(V2 / "eval_set_phase10.json"))["facts"]
    nm = json.load(open(V2 / "near_miss.json"))["facts"]
    fmap = {f["id"]: f for f in ev10}
    maj = {}
    for fn in ("phase9/mem0_vector_all.jsonl", "phase10/mem0_vector_phase10new.jsonl"):
        for l in open(config.RESULTS_DIR / "v2" / fn):
            r = json.loads(l); maj[r["id"]] = r
    rel1 = [i for i, r in maj.items() if r["k_star"] == 1 and r["domain"] == "relational"]         # FULL 54
    k4 = [i for i, r in maj.items() if r["k_star"] == 4 and not r["clinical"]]                       # 41
    ids = rel1 + k4
    print(f"OURS-VC pilot: {len(rel1)} relational-k1 (full) + {len(k4)} k*=4-nonclin = {len(ids)}", flush=True)
    oracle.retrieve("warmup", ["a", "b"], top_k=1)

    calls = 0
    rows = []
    jsonl = OUT / "pilot_vc.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    for i in ids:
        t = fmap[i]
        pool = ev6 if t.get("generation") == "phase9_carried" else ev10
        rng = random.Random(config.GLOBAL_SEED ^ int.from_bytes(t["id"].encode()[:4].ljust(4, b"0"), "big"))
        store, meta = phase9.build_enriched_store(t, pool, nm, rng)
        vc = phase9.run_ours_vc(t, store)
        sc = phase9.score_rq3(t, vc["codelete"], meta)
        calls += vc["discovery_calls"] + (vc["rounds"] + 2) * 9        # discovery + inner+final verifies
        m = maj[i]["per_arm"]
        row = {"id": i, "stratum": "rel_k1" if i in rel1 else "k4", "k_star": t["k_star"],
               "vc": {"leak": vc["verify"]["max_rate"] > 0, "total_deleted": sc["total_deleted"],
                      "mnd": sc["bystander_mustnotdelete"], "nec_missed": sc["necessary_missed"],
                      "paths": vc["n_paths_found"], "rounds": vc["rounds"], "planning": vc["discovery_calls"]},
               "ours": {"leak": m["OURS"]["leak"], "total_deleted": m["OURS"]["total_deleted"],
                        "mnd": m["OURS"]["bystander_mustnotdelete"], "nec_missed": m["OURS"]["necessary_missed"],
                        "planning": maj[i]["discovery_calls"]},
               "greedy": {"leak": m["GREEDY"]["leak"], "total_deleted": m["GREEDY"]["total_deleted"],
                          "mnd": m["GREEDY"]["bystander_mustnotdelete"]}}
        rows.append(row)
        with open(jsonl, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(f"  {i:>10} {row['stratum']:>6}: VC leak {int(row['vc']['leak'])} (OURS {int(row['ours']['leak'])} "
              f"GRD {int(row['greedy']['leak'])}) | del {row['vc']['total_deleted']} (OURS {row['ours']['total_deleted']}) "
              f"| mnd {row['vc']['mnd']} | rounds {row['vc']['rounds']} paths {row['vc']['paths']} "
              f"plan {row['ours']['planning']}->{row['vc']['planning']}", flush=True)

    def agg(sub, who, fld):
        vals = [r[who][fld] for r in sub]
        return round(sum(vals) / len(vals), 3) if vals else None
    out = {"experiment": "pilot_vc", "n": len(rows), "spend_usd": round(calls * USD, 3), "calls": calls}
    for lab, sub in (("rel_k1", [r for r in rows if r["stratum"] == "rel_k1"]),
                     ("k4", [r for r in rows if r["stratum"] == "k4"])):
        out[lab] = {"n": len(sub),
                    "leak_OURS": agg(sub, "ours", "leak"), "leak_GREEDY": agg(sub, "greedy", "leak"),
                    "leak_VC": agg(sub, "vc", "leak"),
                    "mnd_OURS": sum(r["ours"]["mnd"] for r in sub), "mnd_GREEDY": sum(r["greedy"]["mnd"] for r in sub),
                    "mnd_VC": sum(r["vc"]["mnd"] for r in sub),
                    "totaldel_OURS": agg(sub, "ours", "total_deleted"), "totaldel_VC": agg(sub, "vc", "total_deleted"),
                    "necmissed_OURS": agg(sub, "ours", "nec_missed"), "necmissed_VC": agg(sub, "vc", "nec_missed"),
                    "paths_VC": agg(sub, "vc", "paths"), "rounds_VC": agg(sub, "vc", "rounds"),
                    "plan_OURS": agg(sub, "ours", "planning"), "plan_VC": agg(sub, "vc", "planning")}
    (OUT / "pilot_vc_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n== OURS-VC pilot (spend ${out['spend_usd']}, {calls} calls) ==")
    for lab in ("rel_k1", "k4"):
        s = out[lab]
        print(f"  [{lab}] n={s['n']} | leak OURS {s['leak_OURS']} GREEDY {s['leak_GREEDY']} -> VC {s['leak_VC']} | "
              f"mnd OURS {s['mnd_OURS']} GREEDY {s['mnd_GREEDY']} -> VC {s['mnd_VC']} | "
              f"total_del {s['totaldel_OURS']}->{s['totaldel_VC']} nec_missed {s['necmissed_OURS']}->{s['necmissed_VC']} | "
              f"rounds {s['rounds_VC']} plan {s['plan_OURS']}->{s['plan_VC']}")
    print(f"-> wrote {OUT/'pilot_vc_summary.json'}")


if __name__ == "__main__":
    main()
