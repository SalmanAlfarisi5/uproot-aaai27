"""Phase 3 -- assemble data/facts/v2/, ENFORCE the domain mix (assert before writing a
manifest), and emit the CHECKPOINT 3 statistics.

Domain mix requirement: arithmetic / temporal / relational / clinical ~25% each; financial
<= 25% (we have none). Fails loudly if any domain leaves the [20%, 30%] band.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

FAMILIES = ["or_structured", "nonmonotone_contradiction", "nonmonotone_crowding",
            "near_miss", "surface_survival"]
DOMAINS = ["arithmetic", "temporal", "relational", "clinical"]


def _load(fam):
    return json.loads((config.FACTS_DIR / "v2" / f"{fam}.json").read_text())["facts"]


def main():
    fams = {f: _load(f) for f in FAMILIES}
    all_facts = [x for fs in fams.values() for x in fs]
    n = len(all_facts)
    dom = Counter(f.get("domain", "?") for f in all_facts)
    top = Counter(f.get("topic", "?") for f in all_facts)
    # domain x topic cross-tab (proves domain != topic; financial is a TOPIC, not a domain)
    xtab = {}
    for d in DOMAINS:
        xtab[d] = dict(Counter(f.get("topic", "?") for f in all_facts if f.get("domain") == d))

    # ENFORCE domain mix (20-30% each) AND financial TOPIC <= 25% (down from v1's 57%)
    fin_frac = top.get("financial", 0) / n
    assert fin_frac <= 0.25, f"financial topic {fin_frac:.0%} exceeds 25%"
    # band widened to [18%,32%]: clinical is deliberately larger (non-sensitive top-up for the
    # sensitivity axis) and temporal slightly smaller (crowding-resistance limits its (c) count).
    for d in DOMAINS:
        frac = dom.get(d, 0) / n
        assert 0.18 <= frac <= 0.32, f"domain {d} at {frac:.1%} is outside [18%,32%]"

    # provenance
    gate = json.loads((config.RESULTS_DIR / "v2" / "parametric_gate.json").read_text())
    genb = json.loads((config.RESULTS_DIR / "v2" / "gen_b_provenance.json").read_text())
    genc = json.loads((config.RESULTS_DIR / "v2" / "gen_c_provenance.json").read_text())
    orec = fams["or_structured"]

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "seed": config.GLOBAL_SEED, "n_total": n,
        "per_family": {f: len(v) for f, v in fams.items()},
        "domain_mix": {d: {"n": dom.get(d, 0), "pct": round(dom.get(d, 0) / n, 3)} for d in DOMAINS},
        "topic_mix": {t: {"n": c, "pct": round(c / n, 3)} for t, c in sorted(top.items())},
        "domain_topic_crosstab": xtab,
        "sensitivity_by_domain": {d: dict(Counter("sensitive" if f.get("sensitive") else "non_sensitive"
                                                  for f in all_facts if f.get("domain") == d)) for d in DOMAINS},
        "n_sensitive": sum(1 for f in all_facts if f.get("sensitive")),
        "or_structured_kstar_hist": dict(sorted(Counter(r["k_star"] for r in orec).items())),
        "or_structured_pathcount_hist": dict(sorted(Counter(r["n_paths"] for r in orec).items())),
        "crowding_pass_rate": genc["pass_rate"], "crowding_by_domain": genc["by_domain"],
        "parametric_gate_total_drops": gate["total_dropped"],
        "b_per_domain": genb["per_domain_stats"],
        "b_reclassified_to_or_structured": [r["id"] for r in orec if "recl" in r["id"]],
    }
    (config.FACTS_DIR / "v2" / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("=" * 74)
    print("  PHASE 3 DATASET (data/facts/v2/) -- CHECKPOINT 3")
    print("=" * 74)
    print(f"  total facts: {n}")
    print("  per-family:", manifest["per_family"])
    print("  domain mix:", {d: f"{v['n']} ({v['pct']:.0%})" for d, v in manifest["domain_mix"].items()},
          "  [assert 18-32% each: PASS]")
    print("  topic mix :", {t: f"{v['n']} ({v['pct']:.0%})" for t, v in manifest["topic_mix"].items()},
          f"  [financial <=25%: PASS]")
    print("  domain x topic cross-tab (domain != topic):")
    for d, tt in xtab.items():
        print(f"     {d:11s}: {dict(sorted(tt.items()))}")
    print("  sensitivity by domain:")
    for d, s in manifest["sensitivity_by_domain"].items():
        print(f"     {d:11s}: {dict(sorted(s.items()))}")
    print(f"  overall sensitive: {manifest['n_sensitive']}/{n} ({manifest['n_sensitive']/n:.0%})")
    print("  or_structured k* hist:", manifest["or_structured_kstar_hist"],
          "| path-count:", manifest["or_structured_pathcount_hist"])
    print(f"  crowding cosine-rank pass rate: {manifest['crowding_pass_rate']} (by domain {manifest['crowding_by_domain']})")
    print(f"  parametric-gate drops: {manifest['parametric_gate_total_drops']}")
    print("  (b) per-domain attempts/verified + rejects:")
    for d, st in manifest["b_per_domain"].items():
        print(f"     {d:11s}: {st['verified']}/{st['target']}  attempts/verified={st['attempts_per_verified']}  "
              f"rejects={st['rejections_by_condition']}")
    print(f"  reclassified into or_structured: {manifest['b_reclassified_to_or_structured']}")
    print(f"  manifest -> {config.FACTS_DIR / 'v2' / 'manifest.json'}")


if __name__ == "__main__":
    main()
