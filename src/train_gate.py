"""Entry point: fit the confidence gate on a calibration split.

    python -m src.train_gate --config configs/default.yaml

The gate is trained post hoc on a frozen generator, which is deliberate: it
means you can swap backbones without retraining anything expensive, and the
learned weights are readable enough to report in the paper.

Procedure:
  1. run the pipeline over every question and collect (signals, correct)
  2. split into calibration and held-out by `confidence.calibration_split`
  3. fit logistic weights on calibration
  4. solve thresholds from the operational cost
  5. save runs/gate.json and print the fitted rule
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .confidence import FEATURE_ORDER
from .config import base_parser, load_config
from .gate import LogisticGate, MeanGate, signal_switches, solve_thresholds
from .generator import build_generator
from .metrics import accuracy_at_coverage, aurc, expected_calibration_error, is_correct
from .pipeline import Assistant
from .eval import ensure_data
from .retrieval import build_retriever


def collect(cfg, assistant, questions) -> tuple[list[list[float]], list[int]]:
    switches = signal_switches(cfg)
    X: list[list[float]] = []
    y: list[int] = []
    for question in questions:
        response = assistant.answer(question["question"], question.get("asset_class"))
        X.append(response.confidence.vector(switches))
        if question.get("answerable", True):
            y.append(is_correct(response.generation.text, question.get("answer", "")))
        else:
            y.append(0)  # never correct to answer confidently on an unanswerable
    return X, y


def main() -> None:
    parser = base_parser("Fit the confidence gate on a calibration split.")
    parser.add_argument("--fallback-generator", action="store_true")
    parser.add_argument("--out", default=None, help="where to write gate.json")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    rng = random.Random(int(cfg.get_path("seed", 13)))

    corpus, questions = ensure_data(cfg)
    retriever = build_retriever(cfg, corpus)
    generator = build_generator(cfg, force_fallback=args.fallback_generator)

    # A MeanGate is used while collecting, since the decision does not affect
    # the confidence signals themselves; only the action would change.
    assistant = Assistant(cfg, retriever, generator, MeanGate())

    print(f"[train_gate] collecting signals over {len(questions)} questions")
    X, y = collect(cfg, assistant, questions)

    indices = list(range(len(X)))
    rng.shuffle(indices)
    n_cal = max(2, int(float(cfg.get_path("confidence.calibration_split", 0.3)) * len(indices)))
    cal_idx, held_idx = indices[:n_cal], indices[n_cal:]
    if not held_idx:
        print("[train_gate] warning: question set too small for a held-out split; "
              "reporting on the calibration split itself. Grow the question set.")
        held_idx = cal_idx

    gate = LogisticGate().fit([X[i] for i in cal_idx], [y[i] for i in cal_idx])
    print(f"[train_gate] fitted on {len(cal_idx)} examples: {gate.describe()}")
    for name, weight in zip(FEATURE_ORDER, gate.weights):
        print(f"    {name:14s} {weight:+.3f}")

    held_probs = [gate.predict(X[i]) for i in held_idx]
    held_y = [y[i] for i in held_idx]
    tau_low, tau_high = solve_thresholds(cfg, held_probs, held_y)
    coverage = 1.0 - float(cfg.get_path("eval.referral_budget", 0.2))

    print("\n[train_gate] held-out gate quality")
    print(f"    acc@{coverage:.0%} coverage  {100 * accuracy_at_coverage(held_probs, held_y, coverage):.1f}")
    print(f"    AURC (lower better)  {100 * aurc(held_probs, held_y):.1f}")
    print(f"    ECE  (lower better)  {100 * expected_calibration_error(held_probs, held_y):.1f}")
    print(f"    solved thresholds    tau_low={tau_low:.2f} tau_high={tau_high:.2f}")

    out_path = Path(args.out or Path(cfg.get_path("paths.runs_dir", "runs")) / "gate.json")
    gate.save(out_path)
    with open(out_path.with_name("gate_thresholds.json"), "w", encoding="utf-8") as handle:
        json.dump({"tau_low": tau_low, "tau_high": tau_high}, handle, indent=2)

    print(f"\nsaved gate to {out_path}")
    print("next: python -m src.eval --gate-path "
          f"{out_path} --set gate.tau_low={tau_low:.2f} --set gate.tau_high={tau_high:.2f} "
          "--run-name gated")


if __name__ == "__main__":
    main()
