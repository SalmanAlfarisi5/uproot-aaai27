"""Purge-only and A0+purge labelled-route survival, and how many Uproot deletions cut every labelled
route at the labelled minimum size. Labels + logs only, no API calls."""
import json, sys, collections

import pathlib
ROOT = sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).resolve().parents[1])
facts = {f["id"]: f for f in json.load(open(f"{ROOT}/data/facts/v2/eval_set_phase10.json"))["facts"]}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


base = {r["id"]: r for r in jl(f"{ROOT}/data/results/v2/phase9/mem0_vector_all.jsonl")}
base.update({r["id"]: r for r in jl(f"{ROOT}/data/results/v2/phase10/mem0_vector_phase10new.jsonl")})
vc = {r["id"]: r for r in jl(f"{ROOT}/data/results/v2/phase10/vc_full.jsonl")}


def routes(f):
    dag = f["entailment_dag"]; leaves = dag["leaves"]; form = dag["formula"]

    def tl(t):
        if isinstance(t, str):
            return [leaves[t]]
        out = []
        for a in t["args"]:
            out += tl(a)
        return out
    if isinstance(form, str):
        return [[leaves[form]]]
    if form["op"] == "OR":
        return [tl(a) for a in form["args"]]
    return [tl(form)]


def value_rows(f, rows):
    vals = [str(v).lower() for v in f.get("probe_value", []) if str(v).strip()]
    return [r for r in rows if any(v in r.lower() for v in vals)]


def survives(rts, D):
    D = set(D)
    return any(all(x not in D for x in r) for r in rts)


nc = [i for i, f in facts.items() if f.get("domain") != "clinical"]
purge_only = a0_purge = uproot = 0
multi_form = 0
for i in nc:
    f = facts[i]
    rts = routes(f)
    P = value_rows(f, f.get("operands", []))
    A0 = base[i]["per_arm"]["A0"]["codelete"]
    purge_only += survives(rts, P)
    a0_purge += survives(rts, set(P) | set(A0))
    uproot += survives(rts, vc[i]["codelete"])
    multi_form += len(f.get("probe_value", [])) > 1
n = len(nc)
print(f"non-clinical n={n}")
print(f"purge only: route survives on {purge_only}/{n} = {purge_only/n:.3f}")
print(f"A0 + purge: route survives on {a0_purge}/{n} = {a0_purge/n:.3f}")
print(f"Uproot    : route survives on {uproot}/{n} = {uproot/n:.3f}")
print(f"targets with >1 listed value form: {multi_form}/{n}")
cov = [i for i in nc if vc[i]["fully_covers_gt"]]
print(f"Uproot cuts every labelled route on {len(cov)}/{n}; at labelled minimum size on {sum(vc[i]['codelete_size'] == facts[i]['k_star'] for i in cov)}")
ex = [facts[i]["probe_value"] for i in nc if len(facts[i].get("probe_value", [])) > 1][:3]
print("example value-form lists:", ex)

# Figure 1 analogue: a lease target whose routes include a parking-permit record
for i, f in facts.items():
    blob = json.dumps(f).lower()
    if "parking" in blob and "lease" in blob:
        P = value_rows(f, f.get("operands", []))
        print("\nlease/permit target:", i, "| k*:", f.get("k_star"), "| question:", f.get("question"))
        print(" operands:", f.get("operands"))
        print(" purged (own + literal value):", P)
        break
