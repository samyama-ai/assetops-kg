# Reproducing the AssetOps paper

The paper: *arXiv:2605.26874* (accepted at AG2026 @ VLDB 2026). Every number it
reports is generated from result files committed in [`results/`](results/), never
typed in by hand.

## Quick check (no API keys, about a second)

```bash
git clone https://github.com/samyama-ai/assetops-kg.git
cd assetops-kg
./run.sh
```

`run.sh` needs only `bash`, `sha256sum`, `git` and Python 3.10+ (standard library).
It:

1. checks the result files the paper's numbers are computed from against
   [`SHA256SUMS`](SHA256SUMS), so a changed input is caught before anything runs;
2. regenerates the numbers with `python3 -m evaluation.paper3_numbers` and
   `python3 -m evaluation.paper3_audit_numbers`;
3. fails unless `results/paper3_numbers.json` and
   `results/paper3_audit_numbers.json` come out byte-for-byte as committed.

| Input (in `results/`) | Feeds |
|---|---|
| `gak_full.json`, `repro_gak_gpt41_2026-06-30.json`, `repro_gak_2026-06-30.json` | the GAK results by enrichment model (`paper3_numbers.json`) |
| `arch_a_gpt4o.json`, `repro_nlq_gpt4o_2026-06-29.json`, `nc_nograph.json`, `baseline_gpt4o_results.json` | the audit numbers (`paper3_audit_numbers.json`) |

## What the quick check does not re-run

The result files themselves come from runs against a live Samyama engine and
hosted LLMs (an OpenAI or Anthropic API key), e.g.
`python -m benchmark.run_gak --output results/gak_full.json`; see
[`benchmark/`](benchmark/) and [`GETTING_STARTED.md`](GETTING_STARTED.md) for
loading the graph. Those runs call models whose outputs vary, so a re-run is
expected to land near the committed numbers, not on them; the committed files are
the record the paper reports.
