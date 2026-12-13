# Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory

Code and data for the AAAI-27 paper (Main Technical Track) by **Muhammad Salman Al Farisi** and
**Tian Huat Tan**, National University of Singapore.

Everything needed to reproduce the numbers in the paper. Self-contained: no network resource other
than the LLM API used as the adversary and judge, and the shipped result files reproduce every table
without any API spend.

---

## 1. What is here

```
config.py, llm.py            configuration and the LLM client (caching, retries, cost accounting)
requirements.txt             pinned dependencies

discovery/                   UPROOT itself and every runner/analyser used in the paper
  pipeline.py                  NARROW / PROBE (sufficiency oracle) / ENUMERATE (QuickXplain) / VERIFY
  oracle.py                    retrieval-aware sufficiency test + calibrated recovery decision
  phase9.py                    store construction, GREEDY, UPROOT-1P, UPROOT (verify-and-continue)
  phase10_vc_full.py           the full 300-target UPROOT run: leak, collateral and cost
  phase10_greedy_vc.py         GREEDY-VC, greedy at UPROOT's stopping rule
  phase10_heldout_verify.py    the three-verifier re-scoring (robustness subsection)
  phase10_letta.py             the live Letta/MemGPT arm (cross-system consistency, RQ1)
  phase10_*_analyze.py         the analysis scripts that emit every metrics JSON
  build_eval_set.py, gen_*.py  benchmark generation and validation

systems/                     memory-system adapters (Mem0 vector, Mem0 graph, Graphiti, Letta)
evaluation/, probes/         recovery judge, RWKU probe taxonomy, parametric probe
pipeline/                    injection and deletion helpers shared by the adapters
planner/                     entailment DAG utilities used by the store builder and generator

data/facts/v2/               THE BENCHMARK (see Section 2)
data/results/v2/             every result file backing every number in the paper
data/generate_facts.py       the generator, and validate_facts.py, for rebuilding the benchmark
```

Excluded on purpose: the sufficiency-oracle cache (51 MB of memoised adversary verdicts) and the
Chroma vector-store directories. Both are regenerable and neither is an input to any result.

## 2. The benchmark

`data/facts/v2/eval_set_phase10.json` is the 300-target evaluation set used throughout the paper.
Each target carries its value, its elicitation query, the records that state or imply the value,
the labelled derivation routes, and the optimal deletion set computed from that structure.

| file | contents |
|---|---|
| `eval_set_phase10.json` | the 300 targets, stratified `k*=1..4` (100/67/67/66), four domains |
| `eval_set_phase6.json` | the earlier cohort, source of bystanders for the 127 carried targets |
| `near_miss.json` | the `must_not_delete` decoy pool (six seeded per store) |
| `derivation_targets.json`, `or_structured.json`, `surface_survival.json` | generator families |
| `nonmonotone_contradiction.json`, `nonmonotone_crowding.json` | the non-monotone families, **excluded** from the 300 |
| `manifest.json` | provenance and generation parameters |

## 3. Reproducing the results

Everything is seeded. `config.GLOBAL_SEED = 42`, and each target additionally derives its own
stream from `GLOBAL_SEED ^ md5(target_id)`, so stores rebuild identically across runs.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...          # adversary + judge
```

Validate the plumbing with no API spend first — `--dry` mocks every paid call:

```bash
python discovery/phase10_vc_full.py --dry --limit=8
```

Then the runs behind the paper:

```bash
python discovery/phase10_vc_full.py                 # 300 targets, all RQs   (~25k calls)
python discovery/phase10_greedy_vc.py               # GREEDY-VC baseline      (~11k calls)
python discovery/phase10_heldout_verify.py          # three-verifier re-scoring
python discovery/phase10_letta.py --per-stratum=6   # live Letta arm (needs a Letta server)
```

Each writes to `data/results/v2/phase10/`. The analysis scripts recompute every reported figure
from those files:

```bash
python discovery/phase10_vc_analyze.py      # leak, collateral and cost tables
python discovery/phase10_triad_analyze.py   # the verifier-robustness table
python discovery/phase10_letta_analyze.py   # the Letta arm
```

Because the shipped `data/results/v2/` already contains the run outputs, the analysis scripts
reproduce every table in the paper **without spending anything**.

## 4. Systems under test

| arm | backend | note |
|---|---|---|
| primary (300 targets) | retrieval-faithful vector-store simulation | records held as a list, `all-MiniLM-L6-v2` retrieval, exact removal (does not call Mem0) |
| graph | Mem0 graph backend | `mem0ai[graph]==0.1.118`, isolated env, Neo4j |
| graph | Graphiti | `graphiti-core==0.29.2`, its own Neo4j instance |
| live | Letta / MemGPT | `letta==0.16.8`, Postgres + pgvector, server on `:8283` |

The two knowledge graphs run as separate Neo4j instances so they cannot contaminate one another,
and the two Mem0 releases live in separate environments because the graph backend requires the
older one. `data/results/v2/environment.json` records the exact versions used.

## 5. Cost and hardware

The adversary and judge are hosted API models (`gpt-4o-mini`; `gpt-4o` for the held-out verifier).
Everything else runs locally on CPU. The full 300-target UPROOT run is roughly 25k adversary calls;
the analysis scripts alone cost nothing. Wall-times in the paper were recorded under 12-way
target-level concurrency, so adversary-call counts, not seconds, are the load-independent metric.

## 6. Camera-ready analyses (no API calls)

Two stdlib-only scripts recompute the label-based checks added in the camera-ready version from the
shipped logs and labels:

```bash
python discovery/route_checks.py      # labelled-route survival per method and k*, the 30 unresolved exits, pool recall
python discovery/purge_baselines.py   # purge-only (199/218) and A0+purge (52/218) baselines; 203/218 routes cut, 190 at minimum size
```

## Citation

```bibtex
@inproceedings{alfarisi2027uproot,
  title     = {Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory},
  author    = {Al Farisi, Muhammad Salman and Tan, Tian Huat},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

Code: MIT (see `LICENSE`). Benchmark and result files under `data/`: CC BY 4.0.
