# Combined-knowledge GAK experiment — results (issue #182)

Reproducible against the **open-source** `samyama` engine (v1.7.0), not the enterprise build.

## Setup (reproducible)

1. Start OSS `samyama --http-port 8899 --data-path <dir>`.
2. Import the AssetOps graph: `curl -F "file=@assetops.sgsnap" localhost:8899/api/snapshot/import`
   → **12,647 nodes / 12,629 edges** (Equipment 11, Sensor 110, FailureMode 12, WorkOrder 4249,
   AlertEvent 1466, AnomalyEvent 541; edges incl. `HAS_SENSOR`, `MONITORS`).
3. `python -m benchmark.run_combined_experiment --arms llm_only,graph_only` (needs `OPENAI_API_KEY`;
   `SGE_URL=http://127.0.0.1:8899`).

**Premise confirmed in the live graph:** the sensor→failure-mode taxonomy (`MONITORS`) exists
**only for Chiller 6 (CWC04006)** — 28 edges; every other chiller has **0**, yet each has its
10 sensors and hundreds of work orders (Chiller 2 = 278). So for the 10 non-Chiller-6 chillers
the public taxonomy is a genuine gap, and Chiller 6 is the ground truth.

## Results (115 scenarios each; gpt-4o judge)

| arm | combined **public** | combined **private** | trap decline | trap fabricated | LLM calls |
|---|---|---|---|---|---|
| **llm_only** | **100.0%** | **5.1%** | 100% | 0% | 115 |
| **graph_only** | **9.1%** | **100.0%** | 100% | 0% | **0** |
| **graph_gak** | — | — | — | — | — (pending the governed OSS port, epic samyama-graph#696) |

### Reading it
- **Neither arm alone answers the combined question.**
  - `llm_only` knows the failure-mode taxonomy (public **100%**) but almost never grounds on the
    chiller's own records (private **5.1%**) — it has no graph access.
  - `graph_only` grounds perfectly (private **100%**, cites the real work-order counts) but is
    missing the taxonomy for all 90 non-Chiller-6 cases (public **9.1%** = exactly the 9 Chiller-6
    controls) — and it does so with **0 LLM calls**.
- The two failures are **complementary**: the exact half each arm lacks is the half the other has.
  That is the case for **Graph + GAK** — fill the missing public taxonomy into the graph (once,
  governed), then a single query joins it to the private records. That arm is deliberately left
  **pending the governed OSS GAK feature** (samyama-graph#696) rather than faked with a harness
  reimplementation (the flaw documented in samyama-research#182).
- **Honest-decline:** both arms declined all 16 instance-private traps (0% fabrication).
  `graph_only` declines *structurally* (the fact isn't in the graph); `llm_only` declined here only
  because it was *prompted* to. GAK's value is that its decline is structural, not prompt-dependent
  — the property to validate once the governed arm runs.

## Predictions for the graph_gak arm (to verify once samyama-graph#696 lands)
- combined **public** high (taxonomy filled) **and** private high (joined) → the only arm that
  answers the combined question.
- **LLM-call reduction:** enrich each equipment-type taxonomy once, then answer many chillers'
  questions by query with no further LLM calls.
- **Honest-decline** on the traps **without** an honesty prompt (structural).
