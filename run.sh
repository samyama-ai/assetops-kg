#!/usr/bin/env bash
# Reproduce the numbers in the AssetOps paper (arXiv:2605.26874) from the
# committed result files. No API keys, no engine, no network, standard-library
# Python 3.10+ only. See REPRODUCIBILITY.md for what this does and does not
# re-run.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"

echo "1/3  checking the committed result files against SHA256SUMS"
sha256sum -c --quiet SHA256SUMS

echo "2/3  regenerating the paper's numbers from those files"
"$PY" -m evaluation.paper3_numbers > /dev/null
"$PY" -m evaluation.paper3_audit_numbers > /dev/null

echo "3/3  comparing with the committed numbers"
if git diff --quiet -- results/paper3_numbers.json results/paper3_audit_numbers.json; then
    echo "OK: results/paper3_numbers.json and results/paper3_audit_numbers.json regenerate byte-for-byte."
else
    echo "MISMATCH: the regenerated numbers differ from the committed ones:" >&2
    git --no-pager diff --stat -- results/paper3_numbers.json results/paper3_audit_numbers.json >&2
    exit 1
fi
