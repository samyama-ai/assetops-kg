---
license: apache-2.0
pretty_name: AssetOps Knowledge Graph
tags:
  - knowledge-graph
  - samyama
  - property-graph
  - industrial
language:
  - en
size_categories:
  - 10K<n<100K
---

# Dataset Card for `assetops-kg`

**12,647 nodes. 12,662 edges. IBM AssetOpsBench at 99% accuracy -- deterministic graph queries, zero LLM tokens.**

> Part of the **Samyama** ecosystem. This card describes the dataset; the repository
> holds the loader and source-data specifics.

## Structure

**9 node labels** -- Equipment, Sensor, FailureMode, WorkOrder, Location, Site, Event, AnomalyEvent, AlertEvent

**5 edge types** -- CONTAINS_LOCATION, CONTAINS_EQUIPMENT, HAS_SENSOR, FOR_EQUIPMENT, MONITORS

**Data source** -- [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench) (139 scenarios, 9 asset classes)

## Provenance and licence

Apache 2.0 covers both here: the loader, and IBM AssetOpsBench, which is Apache 2.0 itself.
Carry IBM's copyright notice with any redistribution. Nodes stamped `source:"LLM-derived"`
are ours and are not part of the IBM data. See [`DATA-LICENSES.md`](DATA-LICENSES.md).

## Freshness

**Refresh cadence:** IBM AssetOpsBench is a versioned research benchmark, not a live
feed — IBM revises it occasionally (bug fixes, scenario additions) rather than on any
recurring publication calendar. This repository ships no vendored snapshot (the
previously-published `kg-snapshots-v5/assetops.sgsnap` release now 404s — see
"Snapshot — currently unavailable" in the README); the build-from-source path clones
IBM's repository fresh, so any given build is only as current as IBM's `main` branch
at clone time, not a fixed cadence this repository controls.

**Data as of:** the upstream terms page (Apache 2.0) was last checked 2026-09-18, per
[`DATA-LICENSES.md`](DATA-LICENSES.md)'s "Checked" column. The loader was last
verified to work against real upstream data 2026-09-04 (`git log`, commit "repro T1:
fix three silent misroutes, recover the deleted upstream inputs (#11)"), which
recovered and committed raw upstream CSVs into `fixtures/assetopsbench-recovered/`
with SHA-256 sidecars after upstream inputs had gone missing — i.e. the loader's
correctness against IBM's actual data shape was re-confirmed, not merely assumed, on
that date.

## Reproducing

The loader in this repository rebuilds the graph from the upstream source. See the
README's Quick Start for the snapshot download and the from-source build.

## Known limitations

- Counts here are those stated by the repository README at the time this card was
  written; they are not re-measured by the card.
- Where a field above says *not recorded*, that is a gap in this repository rather
  than a property of the data.

## Links

| | |
|---|---|
| Samyama Graph | [github.com/samyama-ai/samyama-graph](https://github.com/samyama-ai/samyama-graph) |
| The Book | [samyama-ai.github.io/samyama-graph-book](https://samyama-ai.github.io/samyama-graph-book/) |
| IBM AssetOpsBench | [github.com/IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench) |
| Contact | [samyama.dev/contact](https://samyama.dev/contact) |

## Citation

Please cite this repository if you use it. See [`CITATION.cff`](CITATION.cff) for
machine-readable metadata (CFF 1.2.0).

```bibtex
@misc{assetops_kg_2026,
  title        = {AssetOps Knowledge Graph},
  author       = {Samyama},
  year         = {2026},
  howpublished = {\url{https://git.samyama.ai/Samyama.ai/assetops-kg}}
}
```

**No DOI.** This release has not been deposited to Zenodo, so there is no DOI to
cite. Getting one is open work — it requires a human to make the Zenodo deposit
(KG-06).
