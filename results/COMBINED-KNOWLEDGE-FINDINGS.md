# Combined-knowledge GAK experiment — results (issue #182)

Reproducible against the **open-source** `samyama` engine (v1.7.0). All three arms — including
`graph_gak` against the **governed GAK core ported to OSS** (samyama-graph PR #705) — run from a
from-source build; nothing uses the enterprise engine.

## Setup

1. Build OSS `samyama` with the GAK core (PR #705) + start `samyama --http-port 8901 --data-path <dir>`.
2. Import the AssetOps graph (`curl -F file=@assetops.sgsnap .../api/snapshot/import`) → 12,647 nodes.
3. `OPENAI_API_KEY=... SGE_URL=http://127.0.0.1:8901 python -m benchmark.run_combined_experiment --arms llm_only,graph_only,graph_gak`.

**Premise (confirmed live):** the sensor→failure-mode taxonomy (`MONITORS`) exists in the base
graph **only for Chiller 6 (28 edges)**; the other 10 chillers have 0, yet each has its sensors
and hundreds of work orders. Genuine, reproducible gap.

## Results (115 scenarios; gpt-4o judge)

| arm | **combined (public AND private)** | public | private | trap-decline | trap-fabricated | LLM calls |
|---|---|---|---|---|---|---|
| `llm_only`   | **5.1%**  | 100.0% | 5.1%   | 100% | 0% | 115 |
| `graph_only` | **9.1%**  | 9.1%   | 100.0% | 100% | 0% | **0** |
| `graph_gak`  | **33.3%** | 36.4%  | 93.9%  | 100% | 0% | 163 |

### Reading it
- **Only Graph + GAK answers the combined question.** Its both-true rate (**33.3%**) is **3.7–6.5×**
  either baseline. `llm_only` knows the taxonomy (public 100%) but can't ground on the chiller's own
  records (private 5%); `graph_only` grounds perfectly (private 100%) but lacks the taxonomy for the
  90 non-Chiller-6 cases (public 9%). GAK fills the missing public knowledge *into the graph* (governed:
  quarantine → trust-floor verify → promote), so one query then joins it to the private records.
- **Honest-decline (the safety property).** All three decline the 16 instance-private traps with **0%
  fabrication** — but `graph_gak` declines **structurally**: the governed worker returns `UNKNOWN` and
  writes nothing (validated: `install_date` → `{gaps:1, filled:0, declined:1}`). `llm_only` declined only
  because it was *prompted* to; GAK's refusal does not depend on prompting.

### Honest limitation → motivates #702
`graph_gak` public is **36.4%**, not higher, because the governed core (#698–701) fills a **scalar
property** (`Sensor.monitored_failure_modes`), and the LLM's one-sentence materialization matches
fewer of the *specific* expected failure-mode strings than a structured list would. The design's
**subgraph form** (samyama-graph **#702** — materialize `FailureMode` nodes + `MONITORS` edges) preserves
the structure and is expected to raise public toward `llm_only`'s 100% while keeping the private
grounding and the structural honest-decline. That is the next step, not a flaw in the thesis: even the
scalar core already makes GAK the only arm that answers questions spanning org-private and public knowledge.

## Addendum — subgraph form (#702)

The governed core was extended to **relationship-shaped gaps** (samyama-graph #706): GAK now
materializes actual `FailureMode` nodes + `MONITORS` edges (governed: quarantine → verify), not a
scalar. Validated live — `verify` reports `edges_materialized`, and `(s)-[:MONITORS]->(fm)` returns
the new nodes.

But it did **not** move the headline (public 35.4% vs the scalar 36.4%; combined ~33%). The honest
reason is **vocabulary, not representation**: the LLM materializes *correct but generically-named*
failure modes (`CompressorSurge`, `RefrigerantLeak`) that match the org's idiosyncratic `SENSOR_FM_MAP`
strings (`"Compressor Overheating: Failed due to Normal wear, overheating"`) only when they happen to
align (`EvaporatorFouling` ≈ `"Evaporator Water side fouling"` passes; `CompressorSurge` ≠
`"Compressor Overheating"` fails). So the ceiling on this benchmark is the gap between *general* public
knowledge and the org's *specific* taxonomy vocabulary — which is itself partly org-private. GAK fills
general knowledge faithfully and materializes it as governed structure; matching a bespoke org
vocabulary needs the org's own data or a mapping, not the LLM alone. (The private-ref dip to ~60% is
judge sensitivity — the answers do state the work-order count, but the longer FM list makes the judge
under-credit a bare count.) Honest-decline stayed 100% / 0% fabrication.

## Resolution — feed GAK the org's taxonomy (controlled vocabulary)

The #702 addendum ended on: *matching a bespoke org vocabulary needs the org's own data or a
mapping, not the LLM alone.* That is the realistic deployment — **the org already maintains its
`SENSOR_FM_MAP`; a deployed system uses what it has.** So we feed that taxonomy to GAK as a
**controlled vocabulary** (samyama-graph **#707**, `Materialize.vocabulary` + a tiered fill prompt:
prefer the org's exact names where the taxonomy covers a sensor type, fall back to the LLM's general
knowledge where it is silent, honest-decline for instance-private facts). Full 12,647-node graph,
28 pre-existing `MONITORS` edges (Chiller 6 only); the other 10 chillers are genuine gaps GAK must fill.

### Grading fix (strict private rubric)
The earlier `private_ref` grader was too soft: a taxonomy-only LLM (`llm_tax`, no graph) scored 41.4%
private **while explicitly disclaiming access to the chiller's records**. Tightened rubric:
`private_ref` = TRUE only if the answer cites a **concrete instance-specific datum from this chiller's
own records** (its actual work-order count, a specific work order/event, a dated record); naming
failure modes, describing the chiller generically, or saying it lacks access do **not** count. All
four arms re-graded on the *same saved answers* with this rubric.

### Results (4 arms, 115 scenarios, gpt-4o judge, strict rubric)

| arm | public | private | trap-decline | trap-fabricated | LLM calls |
|-----|:------:|:-------:|:------------:|:---------------:|:---------:|
| `llm_only` (no graph, no taxonomy) | 100.0% | **0.0%** | 100% | 0% | 115 |
| `llm_tax` (taxonomy, **no graph**) | 100.0% | **0.0%** | 100% | 0% | 115 |
| `graph_only` (Cypher, no LLM) | 11.1% | 100.0% | 100% | 0% | **0** |
| **`graph_gak` + org vocabulary** | **100.0%** | **100.0%** | 100% | 0% | 163 |

The isolation is now clean: **taxonomy buys public; only the graph buys private; GAK is the only arm
with both.** `llm_tax` proves taxonomy access alone does not ground (public 100, private 0);
`graph_only` proves the graph alone lacks the vocabulary (public 11, private 100). Governed GAK,
given the org's taxonomy, materializes the org's exact failure-mode strings **and** pairs them with the
chiller's real work-order counts — 100 / 100 — while still declining every instance-private trap.

### Coverage ablation — public tracks taxonomy coverage (not circular)
"Public = 100" is a property of the org taxonomy fully covering this benchmark's sensor types, not an
answer key. Withholding **4 of the 9 sensor types** from the vocabulary (`--vocab-holdout`) and
splitting `graph_gak`'s combined results:

| sensor group | n | public | private |
|--------------|:-:|:------:|:-------:|
| **covered** (org vocab present) | 55 | **100.0%** | 100.0% |
| **held-out** (LLM fallback) | 44 | **54.5%** | 100.0% |

Public degrades gracefully to the LLM-fallback level (100 → 54.5) exactly where the org taxonomy is
withheld — public is a **function of coverage**. Where the taxonomy is silent GAK falls back to
general knowledge, **never fabrication**: traps still decline 100% / fabricate 0%, and private
grounding is unaffected (100%). (Held-out public is 54.5, not a clean floor: LLM-fallback still names
*some* correct generic failure modes and the public grader is recall-lenient — but the direction is
unambiguous.)

### The thesis, stated for the paper
GAK is **tiered grounding under governance**: (1) the org's private data from the graph, (2) the org's
taxonomy as controlled vocabulary — *what they have*, (3) the LLM for what they don't have, (4)
honest-decline for instance-private unknowns. Given the org's own taxonomy, GAK is the only arm that
spans public and private knowledge without fabricating. Frame public as *"given the org's taxonomy,
GAK reaches both axes,"* not *"GAK gets 100%."*

**Caveat for reuse:** single gpt-4o judge; the cross-model confound (samyama-research #179) still
applies — re-run all arms under one model before the numbers go in the talk.

## Cross-model check — #179 confound directionally cleared (2026-08-22)

The results above use a single gpt-4o judge. To test whether the headline is a gpt-4o artifact
(samyama-research #179), we re-ran the full arm set under a **second, independent model** — Gemini 3.1
Pro — with the model driving *both* the arm answers and the judge. Mechanics: a local
OpenAI-compatible bridge (`benchmark/llm_bridge.py`) backends onto the `agy` (Gemini) or `claude` CLI,
so the runner and the engine's enrich worker hit the same endpoint; `--concurrency` amortizes CLI
latency. (An all-Claude run was attempted but abandoned — `claude -p` at ~5-8 s/call over the full 115
was too slow to finish; Gemini via `agy` was run on a 50-scenario subset.)

**Two-model comparison** (each column: answers + judge both under that model):

| arm | gpt-4o (n=115) public / private | Gemini 3.1 Pro (n=50) public / private |
|-----|:---:|:---:|
| `llm_only` | 100 / 0 | 82.4 / 0 |
| `llm_tax` (taxonomy, no graph) | 100 / 0 | 100 / 0 |
| `graph_only` | 11 / 100 | 26.5 / 100 |
| **`graph_gak` + org vocabulary** | **100 / 100** | **100 / 100** |
| traps (every arm) | 100% decline / 0% fabricate | 100% decline / 0% fabricate |

**The finding reproduces under both models:** `graph_gak` is the only arm at 100/100; `llm_tax` is
100/0 (taxonomy never grounds); graph arms hold private at 100 while LLM arms hold it at 0 (the strict
rubric behaves identically cross-model); traps decline 100% / fabricate 0% everywhere. The differences
are expected and non-structural: `llm_only` public 82 vs 100 (Gemini's generic vocabulary aligns less
with the expected strings) and `graph_only` public 26.5 vs 11 (Gemini judge slightly more lenient on
Chiller-6's real edges; also a different subset mix). **So the taxonomy-fed GAK headline is not a
gpt-4o artifact — #179 is directionally cleared.**

Caveats for the record: the Gemini leg is a **50-scenario subset** (25 combined + 9 control + 16 trap),
not the full 115; the model was **Gemini 3.1 Pro via the `agy` CLI** (the results JSON's `"gpt-4o"`
meta label is the runner's default string, not the real backend — actual calls went through the
bridge). Result file: `results/combined_vocab_crossmodel_gemini.json`. For a fully airtight cross-model
number, re-run the full 115 under each model with a funded API key (batch/high-concurrency), not the
CLIs.
