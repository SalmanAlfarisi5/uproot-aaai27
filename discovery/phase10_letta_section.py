"""Emit the final_results.md section for the Letta/MemGPT arm straight from the metrics JSON, so no
number in the doc is hand-transcribed.

Usage: phase10_letta_section.py [--tag=letta_pilot]
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

OUT = config.RESULTS_DIR / "v2" / "phase10"


def ci(t):
    return f"{t[0]:.3f} [{t[1]:.2f},{t[2]:.2f}]"


def main():
    tag = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "letta_pilot")
    m = json.load(open(OUT / f"{tag}_metrics.json"))
    info = json.load(open(OUT / f"{tag}_runinfo.json"))
    n = m["n"]
    ei, r2, r3, r1, pv = (m["execution_integrity"], m["rq2_leak"], m["rq3_collateral"],
                          m["rq1_cost"], m["paired_vs_mem0"])

    L = []
    A = L.append
    A(f"## 8b. RQ2c — MemGPT/Letta (live server, n={n}): the plan transfers to a real system")
    A(f"*Runner `discovery/phase10_letta.py` (tag `{tag}`), analysis `discovery/phase10_letta_analyze.py`. "
      f"Letta {info.get('letta_version')} + letta-client {info.get('letta_client')}, Postgres/pgvector, "
      f"embedding `{info.get('embedder')}`, adversary `{info.get('adversary_model')}`, seed "
      f"{info.get('seed')}, {info.get('workers')} workers, {info.get('llm_calls_total')} LLM calls, "
      f"${info.get('spend_usd_est')}, {info.get('wall_s')}s wall. Sampling: {info.get('sampling')}.*")
    A("")
    A("**What is live vs simulated.** The Mem0-vector arm never calls Mem0: in `discovery/` the store is a "
      "`list[str]`, NARROW is a local all-MiniLM cosine over that list, and deletion is set subtraction — "
      "a retrieval-faithful *simulation* whose system identity is the `embedder` knob. This arm executes "
      "the stages that act on the store:")
    A("")
    A("| stage | Mem0-vector arm | Letta arm |")
    A("|---|---|---|")
    A("| NARROW | simulated MiniLM cosine | **live** `agents.passages.search` (pgvector) |")
    A("| ENUMERATE oracle | local, `minilm` | local, `openai` — Letta's own embedding space |")
    A("| DELETE | list subtraction | **live** `agents.passages.delete` by captured passage id |")
    A("| VERIFY | over the surviving list | **live** — adversary sees only what Letta's search returns |")
    A("")
    A("Only ENUMERATE's subset-visibility oracle stays local: Letta-native subset probing would need a "
      "delete+reinsert round-trip per QuickXplain query (thousands per target). Everything the plan *acts "
      "on* is real. Store rows, per-target seed and near-miss decoys are byte-identical to the Mem0 arm "
      "(`phase9.build_enriched_store`), so every comparison below is paired by target.")
    A("")
    A(f"**Execution integrity.** {ei['targets_surviving_matches_plan']}/{n} targets ended with the server "
      f"holding exactly `injected − deleted` passages; {ei['targets_with_unmapped_rows']} targets had a row "
      f"the passage map could not resolve; {ei['passages_deleted_total']} passages deleted in total; mean "
      f"store {ei['mean_store_size']} rows, mean injection {ei['mean_inject_s']}s. A store that fails this "
      "check raises and is never scored.")
    A("")
    A(f"**RQ2 — leak (any-of-9, live).** A0 (native top-1 delete) leaks **{ci(r2['A0']['rate_ci'])}** "
      f"({r2['A0']['k']}/{n}); Deep Deletion leaks **{ci(r2['DD']['rate_ci'])}** ({r2['DD']['k']}/{n}). "
      f"Discordant pairs {r2['discordant_A0only']} (A0-only) vs {r2['discordant_DDonly']} (DD-only), "
      f"exact McNemar **p={r2['mcnemar_p']}**. Mean max recovery rate {r2['mean_max_rate_A0']} → "
      f"{r2['mean_max_rate_DD']}.")
    A("")
    A("| k\\* | n | A0 leak | DD leak | mean del A0 | mean del DD |")
    A("|---|---|---|---|---|---|")
    for k, v in m["rq2_by_kstar"].items():
        A(f"| {k} | {v['n']} | {ci(v['A0_leak'])} | {ci(v['DD_leak'])} | {v['mean_deleted_A0']} | "
          f"{v['mean_deleted_DD']} |")
    A("")
    A(f"**RQ3 — collateral.** DD deletes {r3['mean_total_deleted_DD']} rows/target vs A0's "
      f"{r3['mean_total_deleted_A0']}. **{r3['targets_deleting_a_must_not_delete']}/{n} targets deleted a "
      f"`must_not_delete` near-miss** ({r3['must_not_delete_rows_total']} rows total); "
      f"{r3['targets_deleting_other_operand']} deleted another target's operand; "
      f"{r3['necessary_missed_total']} necessary rows missed; {r3['fully_covers_gt']}/{n} plans fully cover "
      "the authored ground-truth co-deletion set.")
    A("")
    A(f"**RQ1 — cost.** {r1['mean_discovery_calls']} discovery calls/target "
      f"({r1['mean_calls_oracle']} ORACLE + {r1['mean_calls_enumerate']} ENUMERATE) plus "
      f"{r1['mean_verify_calls']} verify calls; {r1['mean_rounds']} VC rounds, {r1['mean_paths_found']} "
      f"paths found, NARROW recall {r1['mean_narrow_recall']}, {r1['targets_capped']}/{n} hit the verdict "
      f"budget, {r1['mean_wall_s']}s/target.")
    A("")
    A(f"**Paired against Mem0-vector on the same targets.** A0: Letta {pair_fmt(pv, 'A0')} "
      f"(discordant {pv['A0_discordant_letta_only']} Letta-only / {pv['A0_discordant_mem0_only']} "
      f"Mem0-only, McNemar p={pv['A0_mcnemar_p']}). DD: Letta {pair_fmt(pv, 'DD')} "
      f"(discordant {pv['DD_discordant_letta_only']} / {pv['DD_discordant_mem0_only']}, "
      f"p={pv['DD_mcnemar_p']}). Identical co-deletion set on "
      f"{pv['DD_codelete_identical']}/{pv['n_paired_DD']} targets; mean rows deleted "
      f"{pv['DD_mean_deleted_letta']} (Letta) vs {pv['DD_mean_deleted_mem0']} (Mem0).")
    print("\n".join(L))


def pair_fmt(pv, arm):
    return f"{pv[f'{arm}_letta_leak']}/{pv[f'n_paired_{arm}']} leak vs Mem0 {pv[f'{arm}_mem0_leak']}/{pv[f'n_paired_{arm}']}"


if __name__ == "__main__":
    main()
