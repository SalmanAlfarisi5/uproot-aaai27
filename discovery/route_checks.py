"""Offline (zero-API) label-based analyses reported in the Uproot camera-ready version.

Reads only persisted run logs + the labelled eval set. Answers:
  Q-48LU-1  labelled-route survival per method (does a full labelled route survive deletion?)
  Q-Gn4k-1  cause breakdown of the 30 'no new route' terminations
  Q-Gn4k-2  cause breakdown of k*=1 relational leaks
  Q-ret     NARROW recall stats + store sizes
"""
import json, collections, statistics as st, math, sys

import pathlib
ROOT = str(pathlib.Path(__file__).resolve().parents[1] / "data")
facts = {f["id"]: f for f in json.load(open(f"{ROOT}/facts/v2/eval_set_phase10.json"))["facts"]}

def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]

base = {r["id"]: r for r in jl(f"{ROOT}/results/v2/phase9/mem0_vector_all.jsonl")}
base.update({r["id"]: r for r in jl(f"{ROOT}/results/v2/phase10/mem0_vector_phase10new.jsonl")})
vc = {r["id"]: r for r in jl(f"{ROOT}/results/v2/phase10/vc_full.jsonl")}
gvc = {r["id"]: r for r in jl(f"{ROOT}/results/v2/phase10/greedy_vc.jsonl")}
assert len(base) == len(vc) == len(gvc) == len(facts) == 300, (len(base), len(vc), len(gvc), len(facts))


def routes(f):
    """Labelled routes = terms of the top-level OR; each term is a leaf or an AND of leaves."""
    dag = f["entailment_dag"]
    leaves = dag["leaves"]
    form = dag["formula"]

    def term_leaves(t):
        if isinstance(t, str):
            return [leaves[t]]
        assert t["op"] == "AND", t
        out = []
        for a in t["args"]:
            out += term_leaves(a)
        return out

    if isinstance(form, str):
        return [[leaves[form]]]
    if form["op"] == "OR":
        return [term_leaves(a) for a in form["args"]]
    if form["op"] == "AND":
        return [term_leaves(form)]
    raise ValueError(form)


def deletion_sets(tid):
    b = base[tid]["per_arm"]
    return {
        "A0": b["A0"]["codelete"],
        "GREEDY": b["GREEDY"]["codelete"],
        "GREEDY-VC": gvc[tid]["codelete"],
        "UPROOT-1P": b["OURS"]["codelete"],
        "UPROOT-NP": b["OURS_no_purge"]["codelete"],
        "UPROOT": vc[tid]["codelete"],
        "GT": b["CEILING"]["codelete"],
    }, {
        "A0": b["A0"]["leak"], "GREEDY": b["GREEDY"]["leak"], "GREEDY-VC": gvc[tid]["leak"],
        "UPROOT-1P": b["OURS"]["leak"], "UPROOT-NP": b["OURS_no_purge"]["leak"],
        "UPROOT": vc[tid]["leak"], "GT": b["CEILING"]["leak"],
    }


def survives(rts, D):
    Ds = set(D)
    return any(all(x not in Ds for x in r) for r in rts)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


METHODS = ["A0", "GREEDY", "GREEDY-VC", "UPROOT-1P", "UPROOT-NP", "UPROOT", "GT"]
nonclin = [t for t in facts if not facts[t]["domain"] == "clinical"]
print("non-clinical n =", len(nonclin))

# sanity: route count == k*
bad = [t for t in facts if len(routes(facts[t])) != facts[t]["k_star"]]
print("targets where #labelled routes != k*:", len(bad), bad[:5])

# ---------------------------------------------------------------- Q-48LU-1
print("\n=== Labelled-route survival (a complete labelled route left intact), non-clinical n=218 ===")
by_k = collections.defaultdict(list)
for t in nonclin:
    by_k[facts[t]["k_star"]].append(t)
hdr = "method      " + "  ".join(f"k*={k}(n={len(by_k[k])})" for k in sorted(by_k)) + "   pooled      | measured leak | leak&route-closed | route-open&no-leak"
print(hdr)
for m in METHODS:
    cells = []
    tot = 0
    leak_tot = 0
    leak_closed = 0
    open_noleak = 0
    for k in sorted(by_k):
        s = 0
        for t in by_k[k]:
            D, L = deletion_sets(t)
            sv = survives(routes(facts[t]), D[m])
            s += sv
            leak_tot += L[m]
            leak_closed += (L[m] and not sv)
            open_noleak += (sv and not L[m])
        cells.append(f"{s/len(by_k[k]):.3f}({s:>2})")
        tot += s
    lo, hi = wilson(tot, len(nonclin))
    print(f"{m:10s}  " + "  ".join(f"{c:>13s}" for c in cells) + f"   {tot/len(nonclin):.3f} [{lo:.3f},{hi:.3f}] ({tot})"
          f" | {leak_tot/len(nonclin):.3f} ({leak_tot}) | {leak_closed} | {open_noleak}")

# ---------------------------------------------------------------- Q-ret
print("\n=== Store size + NARROW recall (UPROOT run, all 300) ===")
ss = [vc[t]["store_size"] for t in facts]
print("store size mean %.1f median %s min %d max %d" % (st.mean(ss), st.median(ss), min(ss), max(ss)))
nr = [vc[t]["narrow_recall"] for t in facts]
print("narrow_recall mean %.4f ; targets with recall<1: %d" % (st.mean(nr), sum(1 for x in nr if x < 1)))
low = [(t, vc[t]["narrow_recall"], facts[t]["domain"], facts[t]["k_star"], vc[t]["leak"]) for t in facts if vc[t]["narrow_recall"] < 1]
for x in low:
    print("   low-recall:", x)

# ---------------------------------------------------------------- Q-Gn4k-1
def term_action(r):
    return r["round_trace"][-1]["action"] if r.get("round_trace") else None

acts = collections.Counter(term_action(vc[t]) for t in facts)
print("\n=== terminal actions (all 300) ===", dict(acts))


def diagnose(t):
    r = vc[t]
    f = facts[t]
    D = r["codelete"]
    sv = survives(routes(f), D)
    cause = []
    if r["narrow_recall"] < 1:
        cause.append("retrieval-miss")
    if r.get("discovery_capped"):
        cause.append("budget-capped")
    if r["n_paths_found"] == 0:
        cause.append("0-paths(gate-rejected)")
    elif r["n_paths_found"] < f["k_star"]:
        cause.append("partial-paths")
    return dict(id=t, domain=f["domain"], k=f["k_star"], leak=r["leak"], recall=r["narrow_recall"],
                capped=r.get("discovery_capped"), paths=r["n_paths_found"], route_survives=sv,
                cause="+".join(cause) or "routes-found", max_rate=r["max_rate"],
                per_type=r["per_type_recovery"])


nonew = [t for t in facts if term_action(vc[t]) not in ("closed",)]
print("\n=== the %d non-'closed' terminations ===" % len(nonew))
rows = [diagnose(t) for t in nonew]
print("leak rate: %d/%d" % (sum(r["leak"] for r in rows), len(rows)))
print("domain:", collections.Counter(r["domain"] for r in rows))
print("k*:", collections.Counter(r["k"] for r in rows))
print("clinical:", sum(r["domain"] == "clinical" for r in rows))
print("cause:", collections.Counter(r["cause"] for r in rows))
print("leakers only cause:", collections.Counter(r["cause"] for r in rows if r["leak"]))
print("route_survives (labelled) among them:", sum(r["route_survives"] for r in rows),
      " among leakers:", sum(r["route_survives"] for r in rows if r["leak"]))
print("narrow recall==1 among them:", sum(r["recall"] == 1 for r in rows))
print("capped among them:", sum(bool(r["capped"]) for r in rows))
for r in rows:
    print("   ", {k: v for k, v in r.items() if k != "per_type"}, r["per_type"])

# ---------------------------------------------------------------- Q-Gn4k-2
print("\n=== k*=1 relational under UPROOT and UPROOT-1P ===")
rel1 = [t for t in facts if facts[t]["domain"] == "relational" and facts[t]["k_star"] == 1]
print("n =", len(rel1))
for m in ["UPROOT-1P", "UPROOT", "GT", "A0"]:
    lk = sum(deletion_sets(t)[1][m] for t in rel1)
    rs = sum(survives(routes(facts[t]), deletion_sets(t)[0][m]) for t in rel1)
    print(f"  {m:10s} leak {lk}/{len(rel1)} = {lk/len(rel1):.3f} ; labelled route survives {rs}/{len(rel1)}")
rows = [diagnose(t) for t in rel1 if vc[t]["leak"]]
print("UPROOT relational k*=1 leakers:", len(rows))
print("  cause:", collections.Counter(r["cause"] for r in rows))
print("  recall==1:", sum(r["recall"] == 1 for r in rows), " capped:", sum(bool(r["capped"]) for r in rows),
      " 0 paths:", sum(r["paths"] == 0 for r in rows), " route survives:", sum(r["route_survives"] for r in rows))
# 1P relational leakers: paths found?
b1 = [t for t in rel1 if base[t]["per_arm"]["OURS"]["leak"]]
print("UPROOT-1P relational k*=1 leakers:", len(b1), " with 0 paths:",
      sum(base[t]["n_paths_found"] == 0 for t in b1), " narrow_recall<1:", sum(base[t]["narrow_recall"] < 1 for t in b1))
# what do relational k*=1 targets look like?
for t in rel1[:3]:
    f = facts[t]
    print("  example", t, "|", f["question"], "|", f["probe_value"], "|", routes(f))
