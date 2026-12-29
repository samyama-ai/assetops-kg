#!/usr/bin/env bash
# Reproduce the numbers of the AssetOps paper (arXiv:2605.26874) from the
# committed result files. No API keys, no engine, no network, standard-library
# Python 3.10+ only. See REPRODUCIBILITY.md for what this does and does not
# re-run, and for which numbers are in the posted arXiv v3 and which are
# post-v3 corrections.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
OUTPUTS=(results/paper3_v3_numbers.json results/paper3_numbers.json results/paper3_audit_numbers.json)

echo "1/3  checking the committed result files against SHA256SUMS"
sha256sum -c --quiet SHA256SUMS

echo "2/3  regenerating the numbers from those files"
echo "     arXiv v3 (the posted version):"
echo "       Tables 3, 4, 5, 6 and 10            -> results/paper3_v3_numbers.json"
echo "       Table 11, GAK (72/88 = 81.8%, 0.882) -> results/paper3_numbers.json, claude-sonnet-4-5 row"
"$PY" -m evaluation.paper3_v3_numbers > /dev/null
"$PY" -m evaluation.paper3_numbers > /dev/null
echo "     post-v3 corrections (not in the posted arXiv v3):"
echo "       GAK on gpt-4.1 and gpt-4o, and the spread -> results/paper3_numbers.json"
echo "       the audit numbers                         -> results/paper3_audit_numbers.json"
"$PY" -m evaluation.paper3_audit_numbers > /dev/null

echo "3/3  comparing with the committed numbers"
if git diff --quiet -- "${OUTPUTS[@]}"; then
    echo "OK: ${OUTPUTS[*]} regenerate byte-for-byte."
else
    echo "MISMATCH: the regenerated numbers differ from the committed ones:" >&2
    git --no-pager diff --stat -- "${OUTPUTS[@]}" >&2
    exit 1
fi
