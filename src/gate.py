"""The confidence gate: fuse three signals into P(correct), then pick an action.

Actions
  ANSWER         P(correct) >= tau_high        answer with citations
  CAVEAT         tau_low <= P(correct) < tau_high   answer, flag weak evidence
  REFER          P(correct) < tau_low          hand the case to a human expert

Thresholds can be set by hand in the config, or solved from an operational
cost. The cost framing is what makes the paper an engineering contribution
rather than a leaderboard entry: a utility picks c_wrong / c_refer, and the
gate follows.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .confidence import FEATURE_ORDER, ConfidenceReport
from .config import Config

ANSWER = "answer"
CAVEAT = "caveat"
REFER = "refer"


@dataclass
class GateDecision:
    action: str
    p_correct: float
    tau_low: float
    tau_high: float

    def is_answered(self) -> bool:
        return self.action in (ANSWER, CAVEAT)


class LogisticGate:
    """Small logistic regression over the three signals, trained with plain
    gradient descent so the repo has no hard scikit-learn dependency at
    training time. Weights are readable, which matters: the paper reports them."""

    def __init__(self, weights: Sequence[float] | None = None, bias: float = 0.0):
        self.weights = list(weights) if weights is not None else [1.0] * len(FEATURE_ORDER)
        self.bias = float(bias)
        self.fitted = weights is not None

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))

    def predict(self, x: Sequence[float]) -> float:
        z = self.bias + sum(w * xi for w, xi in zip(self.weights, x))
        return self._sigmoid(z)

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        epochs: int = 500,
        lr: float = 0.5,
        l2: float = 1e-3,
    ) -> "LogisticGate":
        if not X:
            raise ValueError("no calibration examples: run src.eval first to collect them")
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0
        n = len(X)
        for _ in range(epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            for xi, yi in zip(X, y):
                error = self.predict(xi) - yi
                for j in range(n_features):
                    grad_w[j] += error * xi[j]
                grad_b += error
            for j in range(n_features):
                self.weights[j] -= lr * (grad_w[j] / n + l2 * self.weights[j])
            self.bias -= lr * (grad_b / n)
        self.fitted = True
        return self

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {"weights": self.weights, "bias": self.bias, "features": FEATURE_ORDER},
                handle,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path) -> "LogisticGate":
        with open(path, "r", encoding="utf-8") as handle:
            blob = json.load(handle)
        return cls(weights=blob["weights"], bias=blob["bias"])

    def describe(self) -> str:
        parts = [f"{name}={w:+.3f}" for name, w in zip(FEATURE_ORDER, self.weights)]
        return f"P(correct) = sigmoid({self.bias:+.3f} + " + " + ".join(parts) + ")"


class MeanGate:
    """Unfitted baseline: average the active signals. Report this in the paper
    so the reader can see what the learned fusion actually buys."""

    def predict(self, x: Sequence[float]) -> float:
        active = [v for v in x if v > 0.0]
        return sum(active) / len(active) if active else 0.0

    def describe(self) -> str:
        return "P(correct) = mean of active signals (unfitted baseline)"


def build_gate(cfg: Config, path: str | Path | None = None):
    kind = cfg.get_path("confidence.fusion", "logistic")
    if kind == "mean":
        return MeanGate()
    if path and Path(path).exists():
        return LogisticGate.load(path)
    return LogisticGate()


def signal_switches(cfg: Config) -> dict[str, bool]:
    return {
        "s_retrieval": bool(cfg.get_path("confidence.use_retrieval_sufficiency", True)),
        "s_selfeval": bool(cfg.get_path("confidence.use_self_evaluation", True)),
        "s_dispersion": bool(cfg.get_path("confidence.use_semantic_dispersion", True)),
    }


def decide(cfg: Config, gate, report: ConfidenceReport) -> GateDecision:
    p = gate.predict(report.vector(signal_switches(cfg)))
    tau_low = float(cfg.get_path("gate.tau_low", 0.35))
    tau_high = float(cfg.get_path("gate.tau_high", 0.70))
    if p >= tau_high:
        action = ANSWER
    elif p >= tau_low:
        action = CAVEAT
    else:
        action = REFER
    return GateDecision(action=action, p_correct=float(p), tau_low=tau_low, tau_high=tau_high)


def operational_cost(
    probs: Sequence[float],
    correct: Sequence[int],
    tau_low: float,
    cost_wrong: float,
    cost_refer: float,
) -> float:
    """C = c_wrong * P(answered and wrong) + c_refer * P(referred)."""
    n = max(1, len(probs))
    wrong = sum(1 for p, c in zip(probs, correct) if p >= tau_low and c == 0)
    referred = sum(1 for p in probs if p < tau_low)
    return (cost_wrong * wrong + cost_refer * referred) / n


def solve_thresholds(
    cfg: Config, probs: Sequence[float], correct: Sequence[int]
) -> tuple[float, float]:
    """Grid search tau_low to minimise operational cost, then place tau_high so
    the top band holds the most confident half of the answered questions.

    The search is capped by `gate.max_referral_rate`. Without that cap, a
    large cost_wrong on a small or poorly separated calibration set has a
    degenerate optimum: refer everything, never be wrong. No utility would
    deploy that, so we forbid it and let the cost choose within the cap."""
    cost_wrong = float(cfg.get_path("gate.cost_wrong", 10.0))
    cost_refer = float(cfg.get_path("gate.cost_refer", 1.0))
    max_referral = float(cfg.get_path("gate.max_referral_rate", 0.5))

    def referral_rate(t: float) -> float:
        return sum(1 for p in probs if p < t) / max(1, len(probs))

    grid = [i / 100.0 for i in range(1, 100)]
    feasible = [t for t in grid if referral_rate(t) <= max_referral] or grid
    tau_low = min(
        feasible, key=lambda t: operational_cost(probs, correct, t, cost_wrong, cost_refer)
    )

    answered = sorted(p for p in probs if p >= tau_low)
    tau_high = answered[len(answered) // 2] if answered else min(0.99, tau_low + 0.3)
    return float(tau_low), float(max(tau_high, tau_low + 0.01))


def decision_to_dict(decision: GateDecision) -> dict:
    return asdict(decision)
