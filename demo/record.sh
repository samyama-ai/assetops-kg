#!/usr/bin/env bash
# Record the AssetOps walkthroughs.
#
#   demo/record.sh                       # demo.demo     → demo/assetops.cast + .gif
#   demo/record.sh gak                   # demo.demo_gak → demo/assetops_gak.cast + .gif
#                                        #   (needs the graph loaded, and OPENAI_API_KEY unless
#                                        #    the engine build has /api/enrich)
#
# Records against the engine you already have up: the demo resets the `assetops`
# tenant and reloads the full IBM graph itself (~2 min, compressed by the idle cap). Requires asciinema + agg and .venv with
# the samyama client (see GETTING_STARTED.md).
#
# Format mirrors lea-cybercrime/demo/lea-triage/record.sh: a tall terminal
# window so the whole walkthrough stays on one screen (the GIF is scrolled, not
# the terminal), real-time pacing with a short idle cap, and a 10 s hold on the
# last frame before the GIF loops.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WHICH="${1:-main}"
case "$WHICH" in
  main) MODULE=demo.demo;     NAME=assetops;     DEFAULT_ROWS=215 ;;  # ~205 lines
  gak)  MODULE=demo.demo_gak; NAME=assetops_gak; DEFAULT_ROWS=345 ;;  # ~335 lines
  *) echo "[rec] usage: demo/record.sh [main|gak]"; exit 1 ;;
esac
ROOT="$(cd "$HERE/.." && pwd)"
export SGE_URL="${SGE_URL:-http://localhost:8080}"
export SGE_GRAPH="${SGE_GRAPH:-assetops}"
# IBM AssetOpsBench clone, checked out at `archive/legacy-tmp` (the branch that
# still carries the CSV exports etl.ibm_loader reads).
export ASSETOPSBENCH_DIR="${ASSETOPSBENCH_DIR:-$ROOT/../../AssetOpsBench-ibm}"
[ "$WHICH" != main ] || [ -d "$ASSETOPSBENCH_DIR" ] || { echo "[rec] no AssetOpsBench clone at $ASSETOPSBENCH_DIR"; exit 1; }

COLS="${COLS:-100}"
ROWS="${ROWS:-$DEFAULT_ROWS}"  # tall enough to keep the whole walkthrough on one screen
HOLD="${HOLD:-10}"           # seconds the last frame stays before the GIF loops
IDLE="${IDLE:-4}"            # cap on idle gaps inside the recording

CAST="$HERE/$NAME.cast"
GIF="$HERE/$NAME.gif"

for t in asciinema agg; do
  command -v "$t" >/dev/null || { echo "[rec] '$t' not installed"; exit 1; }
done
curl -sf "$SGE_URL/api/status" >/dev/null || {
  echo "[rec] no engine at $SGE_URL — start it first"; exit 1; }

echo "[rec] recording → $CAST (${COLS}x${ROWS})"
# asciinema 3.x ignores COLUMNS/LINES and needs --window-size; without it the
# cast records at 80x24 and the tables wrap. COLUMNS is still exported so rich
# renders at the same width inside.
cd "$ROOT" || exit 1
COLUMNS=$COLS LINES=$ROWS TERM=xterm-256color asciinema rec --overwrite -q -i "$IDLE" \
  --window-size "${COLS}x${ROWS}" \
  -c "env COLUMNS=$COLS LINES=$ROWS TERM=xterm-256color PYTHONUNBUFFERED=1 $ROOT/.venv/bin/python -m $MODULE" \
  "$CAST" || { echo "[rec] asciinema failed"; exit 1; }

echo "[rec] rendering → $GIF"
agg --speed 1.0 --idle-time-limit "$IDLE" --last-frame-duration "$HOLD" \
  --font-size 18 --theme asciinema "$CAST" "$GIF" || { echo "[rec] agg failed"; exit 1; }
echo "[rec] wrote $GIF ($(du -h "$GIF" | cut -f1))"
