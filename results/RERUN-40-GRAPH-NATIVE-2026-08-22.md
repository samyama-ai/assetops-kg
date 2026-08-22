# Reproduction — 40 graph-native scenarios (2026-08-22)

Re-ran the 40 graph-native scenarios (our contribution, merged into IBM AssetOpsBench via
[PR #203](https://github.com/IBM/AssetOpsBench/pull/203), scenario IDs 601–640) on the current
OSS engine, to confirm the paper's §16 headline still holds.

Commands (assetops-kg):
- graph arm: `python -m benchmark.run_samyama`   (deterministic Cypher traversal, no API key)
- no-graph baseline: `python -m benchmark.run_baseline`   (GPT-4o, `OPENAI_API_KEY`)

## Result — reproduced

| Arm | Paper (§16) | Re-run 2026-08-22 |
|-----|-------------|-------------------|
| **Samyama-KG** (graph traversal) | 40/40 (100%), avg 0.927 | **40/40 (100%), avg 0.927**, ~1 ms/scenario |
| **GPT-4o, no graph** | 34/40 (85%), avg 0.602 | **33/40 (82.5%), avg 0.598**, ~6 s/scenario |

The graph arm reproduces exactly (40/40, 0.927). The no-graph baseline lands at 33/40 vs the paper's
34 — a one-scenario swing from LLM nondeterminism; avg 0.598 ≈ 0.602 (statistically identical).

## Where the graph wins most (matches the paper)

| Category | graph | no-graph |
|----------|:-----:|:--------:|
| failure_similarity | 6/6 @ 0.902 | 2/6 @ 0.491 |
| multi_hop_dependency | 8/8 @ 0.934 | 6/8 @ 0.593 |
| criticality_analysis | 5/5 @ 0.938 | 4/5 @ 0.593 |
| root_cause_analysis | 5/5 @ 0.934 | 5/5 @ 0.588 |

## Scope note

These 40 are graph-**traversal** questions (multi-hop `DEPENDS_ON`, reverse-edge root-cause,
criticality) over the extended dependency graph (`etl/eamlite_loader.py`). The graph arm is
deterministic Cypher traversal — **not GAK**. GAK (materialize absent knowledge) does not apply here;
the answers live in the graph's own edges. This reproduces the **"graph structure beats no-graph"**
result — complementary to, and distinct from, the governed-GAK combined-knowledge experiment
(`COMBINED-KNOWLEDGE-FINDINGS.md`, the 115-scenario public+private + taxonomy story).

Raw: `rerun_40_graph_native_samyama_2026-08-22.json`,
`rerun_40_graph_native_baseline_gpt4o_2026-08-22.json`.
