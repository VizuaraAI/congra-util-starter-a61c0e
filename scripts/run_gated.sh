#!/usr/bin/env bash
# The full method: fit the gate, solve thresholds from the operational cost,
# then evaluate. This produces the "ConGRA-Util (ours)" row of the table.
set -euo pipefail
cd "$(dirname "$0")/.."

# Use the active interpreter, whatever it is called on this machine.
PY="${PYTHON:-$(command -v python || command -v python3)}"

"$PY" -m src.data --config configs/default.yaml

"$PY" -m src.train_gate --config configs/default.yaml "$@"

"$PY" -m src.eval \
  --config configs/default.yaml \
  --run-name congra_util \
  --gate-path runs/gate.json \
  --fit-thresholds \
  "$@"

echo
echo "Gated run done. Row written to runs/congra_util/row.md"
