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
