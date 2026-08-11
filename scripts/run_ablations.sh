#!/usr/bin/env bash
# Signal ablation: every subset of the three confidence signals.
# The output of this script is the right-hand panel of figure 2 in the paper.
set -euo pipefail
cd "$(dirname "$0")/.."

# Use the active interpreter, whatever it is called on this machine.
PY="${PYTHON:-$(command -v python || command -v python3)}"

R="--set confidence.use_retrieval_sufficiency"
E="--set confidence.use_self_evaluation"
D="--set confidence.use_semantic_dispersion"

run () {
  name="$1"; shift
  echo "--- ablation: ${name} ---"
  "$PY" -m src.eval --config configs/default.yaml --run-name "ablate_${name}" "$@"
}

run retrieval_only     $R=true  $E=false $D=false
run selfeval_only      $R=false $E=true  $D=false
run dispersion_only    $R=false $E=false $D=true
run retrieval_selfeval $R=true  $E=true  $D=false
run retrieval_disp     $R=true  $E=false $D=true
run selfeval_disp      $R=false $E=true  $D=true
run all_three          $R=true  $E=true  $D=true

echo
echo "Retrieval depth sweep (k), the other half of the analysis section:"
for k in 3 5 10; do
  "$PY" -m src.eval --config configs/default.yaml \
    --run-name "topk_${k}" --set retrieval.top_k=${k}
done

echo
echo "Normalisation ablation (expect this to matter more than k):"
"$PY" -m src.eval --config configs/default.yaml \
  --run-name norm_off --set data.normalise_short_text=false

echo
echo "All ablation rows:"
cat runs/*/row.md
