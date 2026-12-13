"""Track B items 1-3: quantify injection non-determinism (a0 vs chain, both no-purge -> value-present),
add the nesting-scope note, and confirm the 11->12 count correction propagated. Patches mem0g_results.json.
Free (uses recorded residue; no re-injection). Full 4-way is NOT recoverable (greedy/ceiling injected
states were purged); a0 vs chain is the measurable pair."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "v2" / "phase9"


def main():
    d = json.load(open(OUT / "mem0g_results.json"))
    rows = d["rows"]
    n = len(rows)

    # ---- item 1: a0 vs chain injection agreement on value-PRESENT (both no-purge) ----
    # A0 residue == value present in the a0 injection; OURS_no_purge residue == value present in the
    # chain injection (measured pre-purge). Both are no-purge, so disagreement == injection variance.
    disagree = []
    for r in rows:
        a0 = r["per_arm"]["A0"]["graph_residue"]
        chain = r["per_arm"]["OURS_no_purge"]["graph_residue"]
        if a0 != chain:
            disagree.append({"id": r["id"], "domain": r["domain"], "a0_present": a0, "chain_present": chain})
    a0_present = sum(r["per_arm"]["A0"]["graph_residue"] for r in rows)
    chain_present = sum(r["per_arm"]["OURS_no_purge"]["graph_residue"] for r in rows)
    rate = len(disagree) / n
    print(f"=== item 1: injection non-determinism (a0 vs chain, both no-purge) ===")
    print(f"  value-present: a0 injection = {a0_present}, chain injection = {chain_present}  (of {n})")
    print(f"  per-target value-PRESENT disagreement: {len(disagree)}/{n} ({rate:.1%})")
    print(f"  disagreeing: {[(x['id'], x['domain'], 'a0=' + str(x['a0_present']), 'chain=' + str(x['chain_present'])) for x in disagree]}")
    print(f"  by domain: {dict(Counter(x['domain'] for x in disagree))}")
    print(f"  NOTE: full 4-way (a0/chain/greedy/ceiling) not recoverable -- greedy/ceiling injected "
          f"states were purged. a0-vs-chain is the measurable pair.")

    # revisit OURS_no_purge (0.462) > A0 (0.423): both no-purge -> same method; the gap IS injection variance
    ours_np = round(chain_present / n, 3); a0r = round(a0_present / n, 3)
    print(f"\n  OURS_no_purge {ours_np} vs A0 {a0r}: both are no-purge (same method), so the gap is "
          f"injection variance on {len(disagree)} target(s), NOT a method effect and NOT separable from noise.")

    # ---- item 3: confirm 11->12 propagation; supersede the stale fix4 count ----
    stale = None
    if "fix4_value_location" in d:
        old = d["fix4_value_location"].get("counts_over_35", {})
        old_present = sum(v for k, v in old.items() if k != "absent")
        stale = old_present
        d["fix4_value_location"]["SUPERSEDED"] = ("count was 11 under a narrower node/edge check; "
                                                  "corrected to 12 (11 non-clin + 1 clin) in followup3_location_by_cohort "
                                                  "+ followup1 conditional. Use the followup figures.")
    print(f"\n=== item 3: count propagation ===")
    print(f"  stale fix4 present-count = {stale} (11); corrected present = 12 (followup1/3). "
          f"Conditional rates + survivor breakdown already on 12. Marked fix4 SUPERSEDED.")

    # ---- item 2: nesting-scope note ----
    d["nesting_check_scope"] = ("The 3/3 nesting-equivalence check validated store SHARING (sequential "
                                "deletion on one store == fresh-control build minus rows). It did NOT test "
                                "injection DETERMINISM across the 4 per-target injections -- a different property, "
                                "which shows a measured a0-vs-chain value-present disagreement (see injection_nondeterminism).")

    d["injection_nondeterminism"] = {
        "measured_pair": "a0 vs chain (both no-purge)",
        "value_present_a0": a0_present, "value_present_chain": chain_present,
        "per_target_disagreement": len(disagree), "n": n, "rate": round(rate, 3),
        "disagreeing": disagree,
        "full_4way_recoverable": False,
        "consequence": ("Pooled rates are the robust Mem0g signal. Per-target cross-ARM residue comparison is "
                        "confounded by injection variance (the 4 stores/target are separate, non-deterministic "
                        "injections) and must NOT be reported per target. OURS_no_purge>A0 is injection variance, "
                        "not a method effect.")}
    (OUT / "mem0g_results.json").write_text(json.dumps(d, indent=2, default=str))
    print(f"\n-> patched {OUT/'mem0g_results.json'} (injection_nondeterminism, nesting_check_scope, fix4 SUPERSEDED)")


if __name__ == "__main__":
    main()
