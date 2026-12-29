# Reproducing the AssetOps paper

The paper: *arXiv:2605.26874*. The posted **arXiv v3** is the version accepted at
AG2026 @ VLDB 2026. `run.sh` regenerates, from result files committed in
[`results/`](results/), the evaluation tables of v3 listed below (Tables 3, 4, 5,
6, 10 and 11), plus a set of post-v3 corrections that are not in the posted v3.
It does not cover every number in the paper: see
[What the quick check does not cover](#what-the-quick-check-does-not-cover).

## Quick check (no API keys, a few seconds)

```bash
git clone https://github.com/samyama-ai/assetops-kg.git
cd assetops-kg
./run.sh
```

`run.sh` needs only `bash`, `sha256sum`, `git` and Python 3.10+ (standard library).
It:

1. checks the result files the numbers are computed from against
   [`SHA256SUMS`](SHA256SUMS), so a changed input is caught before anything runs;
2. regenerates the numbers with `python3 -m evaluation.paper3_v3_numbers`,
   `python3 -m evaluation.paper3_numbers` and
   `python3 -m evaluation.paper3_audit_numbers`;
3. fails unless `results/paper3_v3_numbers.json`, `results/paper3_numbers.json`
   and `results/paper3_audit_numbers.json` come out byte-for-byte as committed.

A scenario counts as correct when its record has `"passed": true`; an average
score is the mean of the per-scenario `score` (or `y1`/`y2`/`y3` for the rubric
re-scoring) over every scenario in the file.

## arXiv v3 (the posted version)

| v3 table | Numbers | Input (in `results/`) | Output |
|---|---|---|---|
| Table 3, B: NLQ + graph (GPT-4) | 114/139 (82%), 11,033 ms | `nlq_gpt4_full_results.json` | `paper3_v3_numbers.json` |
| Table 3, B: NLQ + graph (GPT-4o) | 115/139 (83%), 5,874 ms | `nlq_gpt4o_v3_results.json` | `paper3_v3_numbers.json` |
| Table 3, B: NLQ + graph (gpt-4.1) | 116/139 (83%), 5,671 ms | `nlq_gpt41_results.json` | `paper3_v3_numbers.json` |
| Table 3, C: Deterministic | 137/139 (99%), 63 ms; failures are ids 411 and 424 (§5.2) | `ibm_samyama_results_v5.json` | `paper3_v3_numbers.json` |
| Table 4, per type | deterministic 137/139, avg 0.889; NLQ (GPT-4o) 115/139, avg 0.789; and each type row | `ibm_samyama_results_v5.json`, `nlq_gpt4o_v3_results.json` | `paper3_v3_numbers.json` |
| Table 5, rubric y1 / y2 / y3 | GPT-4 0.665 / 0.479 / 0.606; GPT-4o 0.693 / 0.490 / 0.662; gpt-4.1 0.708 / 0.512 / 0.656 | `rubric/nlq_gpt4_rubric.json`, `rubric/nlq_gpt4o_rubric.json`, `rubric/nlq_gpt41_rubric.json` | `paper3_v3_numbers.json` |
| Table 6, NLQ progression | v1 77/139 (55%), 0.583; v2 108/139 (78%), 0.755; v3 115/139 (83%), 0.789 | `nlq_gpt4o_results.json`, `nlq_gpt4o_v2_results.json`, `nlq_gpt4o_v3_results.json` | `paper3_v3_numbers.json` |
| Table 10, 467 scenarios | 467/467 (100%), avg 0.848; and each config row | `hf_full_v5.json` | `paper3_v3_numbers.json` |
| Table 11, GAK | 10/10 equipment types, 100% answerability lift, 72/88 (81.8%), avg judge score 0.882 | `gak_full.json` | `paper3_numbers.json` (`claude-sonnet-4-5`) |

The first row of Table 3, **91/139 (65%)**, is IBM's published KDD'26 baseline
(GPT-4, Agent-As-Tool over documents), cited in the paper. It is not a run in
this repository and is not recounted. The same holds for the IBM leaderboard rows
of Tables 3 and 5.

## Post-v3 corrections (not in the posted arXiv v3)

These numbers come from a reconciliation done after v3 was posted, and do not
appear in the posted v3. They are regenerated here so the corrections get the
same check as the v3 numbers.

| Numbers | Input (in `results/`) | Output |
|---|---|---|
| GAK with gpt-4.1 and gpt-4o enrichment: 65/88 (73.9%) and 46/88 (52.3%), a 29.5 pp spread from the 81.8% row | `repro_gak_gpt41_2026-06-30.json`, `repro_gak_2026-06-30.json` | `paper3_numbers.json` |
| The audit: documents baseline vs. NLQ over the graph, 58.3% vs. 81.3% on all 139, 66.3% vs. 84.2% (Δ17.9) on the 95-scenario data-path-matched subset, and the related figures | `arch_a_gpt4o.json`, `repro_nlq_gpt4o_2026-06-29.json`, `nc_nograph.json`, `baseline_gpt4o_results.json` | `paper3_audit_numbers.json` |

## What the quick check does not cover

- **The runs behind the result files.** The files come from runs against a live
  Samyama engine and hosted LLMs (an OpenAI or Anthropic API key), e.g.
  `python -m benchmark.run_gak --output results/gak_full.json`; see
  [`benchmark/`](benchmark/) and [`GETTING_STARTED.md`](GETTING_STARTED.md) for
  loading the graph. Those runs call models whose outputs vary, so a re-run is
  expected to land near the committed numbers, not on them; the committed files
  are the record the paper reports.
- **v3 numbers outside the tables above**, for example the custom 40-scenario
  comparison (Tables 7 to 9) and the 201 provenance-tagged nodes and 33.6 s mean
  enrichment latency in Table 11.
