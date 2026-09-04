# Recovered AssetOpsBench inputs

Nine files that IBM/AssetOpsBench has **deleted from its working tree** but which the
139-scenario benchmark needs. Recovered from IBM's own git history and kept here so that
reproducing the paper does not depend on that history staying intact, or on any one laptop.

| Source commit | What it removed |
|---|---|
| `cbff39f` (2026-04-09) *"chore: archive and remove legacy src/tmp/ directory"* | the five scenario files (20+20+36+23+40 = **139**) and `sample_data/{alert_events,anomaly_events,event}.csv` |
| `5a297aa` (2026-05-18) *"revised code"* | `aobench/datalayer/eamlite/db/data/workorders.csv` (4,249 rows) |

Restore them with `scripts/recover_upstream_inputs.sh <AssetOpsBench-clone>`, which prefers
IBM's history and falls back to these copies, verifying the SHA-256 either way.

Each file is stored with `/` flattened to `_`, beside its `.sha256`.

**Why this exists.** Without these the ETL silently builds a partial graph: the deterministic
tier scores **111/152** instead of **137/139**, and the work-order scenarios that fail are
exactly the ten the empty-graph control identified as the graph's only genuine contribution.
With them restored, the published numbers reproduce exactly, on both samyama 0.6.1 and 1.7.1.

**Licence.** AssetOpsBench is Apache-2.0 (see the upstream `LICENSE`); these files are
redistributed unmodified under that licence. They are IBM's data, not ours.
