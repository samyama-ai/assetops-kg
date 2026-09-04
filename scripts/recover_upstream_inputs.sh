#!/usr/bin/env bash
# Recover the AssetOpsBench inputs the benchmark needs, which IBM has deleted.
#
# The 139 scenarios and the source CSVs behind them are no longer in
# IBM/AssetOpsBench at any current revision. They are still in its git history:
#
#   cbff39f (2026-04-09) "chore: archive and remove legacy src/tmp/ directory"
#       -> the five scenario files (20+20+36+23+40 = 139) and the sample_data CSVs
#   5a297aa (2026-05-18) "revised code"
#       -> aobench/datalayer/eamlite/db/data/workorders.csv (4,249 rows)
#
# Without these the ETL builds a PARTIAL graph and the deterministic tier scores
# 111/152 instead of 137/139 -- see samyama-cloud
# docs/research/paper3-reproduction-plan-2026-09-04.md.
#
# Usage:  ./scripts/recover_upstream_inputs.sh <path-to-AssetOpsBench-clone>
#
# A copy of each file is committed under fixtures/assetopsbench-recovered/ with
# its SHA-256 (AssetOpsBench is Apache-2.0). This script restores from IBM's
# history when available and falls back to the fixture, then verifies both agree.
set -euo pipefail

AOB="${1:?usage: $0 <path-to-AssetOpsBench-clone>}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
FIX="$HERE/fixtures/assetopsbench-recovered"

SCEN_COMMIT=cbff39f
WO_COMMIT=5a297aa

restore() {  # <repo-relative-path> <source-commit>
  local rel="$1"
  local commit="$2"
  local dest="$AOB/$rel"
  local name
  name="$(echo "$rel" | tr '/' '_')"
  mkdir -p "$(dirname "$dest")"
  if git -C "$AOB" cat-file -e "${commit}^:${rel}" 2>/dev/null; then
    git -C "$AOB" show "${commit}^:${rel}" > "$dest"
    echo "  recovered from ${commit}^  $rel"
  elif [ -f "$FIX/$name" ]; then
    cp "$FIX/$name" "$dest"
    echo "  restored from fixture     $rel"
  else
    echo "  MISSING, and no fixture:  $rel" >&2; return 1
  fi
  if [ -f "$FIX/$name.sha256" ]; then
    local want got
    want="$(cut -d' ' -f1 < "$FIX/$name.sha256")"
    got="$(sha256sum "$dest" | cut -d' ' -f1)"
    [ "$want" = "$got" ] || { echo "  CHECKSUM MISMATCH for $rel" >&2; return 1; }
  fi
}

for f in iot_utterance_meta fmsr_utterance wo_utterance tsfm_utterance; do
  restore "src/tmp/assetopsbench/scenarios/single_agent/$f.json" "$SCEN_COMMIT"
done
restore "src/tmp/assetopsbench/scenarios/multi_agent/end2end_utterance.json" "$SCEN_COMMIT"
for f in alert_events.csv anomaly_events.csv event.csv; do
  restore "src/tmp/assetopsbench/sample_data/$f" "$SCEN_COMMIT"
done
restore "aobench/datalayer/eamlite/db/data/workorders.csv" "$WO_COMMIT"

echo "Done. Verify with:"
echo "  python -m benchmark.run_ibm_scenarios --data-dir $AOB"
echo "  expected: 137/139 (99%), avg score 0.889"
