#!/usr/bin/env bash
# Baseline: ungated RAG. Every question gets answered, no referral.
# This is the row the whole paper is measured against, so run it first.
set -euo pipefail
cd "$(dirname "$0")/.."

# Use the active interpreter, whatever it is called on this machine.
PY="${PYTHON:-$(command -v python || command -v python3)}"

"$PY" -m src.data --config configs/default.yaml

"$PY" -m src.eval \
  --config configs/default.yaml \
  --run-name baseline_ungated \
  --set gate.tau_low=0.0 \
  --set gate.tau_high=1.01 \
  "$@"

echo
echo "Baseline done. Row written to runs/baseline_ungated/row.md"
