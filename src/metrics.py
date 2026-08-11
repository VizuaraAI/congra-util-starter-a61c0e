"""Answer, attribution and selective-prediction metrics.

The selective metrics at the bottom are the ones the paper lives or dies by.
Aggregate accuracy tells you how good the model is; risk-coverage tells you
whether the system is safe to put in a technician's hands.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence


# ---------------------------------------------------------------------------
# Answer quality
# ---------------------------------------------------------------------------

def _normalise_answer(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text.lower())      # strip citation markers
    text = re.sub(r"\b(a|an|the|is|are|was|were|of|to|and)\b", " ", text)
    text = re.sub(r"[^a-z0-9. ]", " ", text)
    return text.split()


def answer_f1(prediction: str, reference: str) -> float:
    """Token-level F1, the standard extractive QA measure."""
    pred, ref = _normalise_answer(prediction), _normalise_answer(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return float(_normalise_answer(prediction) == _normalise_answer(reference))


def is_correct(prediction: str, reference: str, threshold: float = 0.4) -> int:
    """Binary correctness label used to train the gate and to score selective
    metrics. Replace with human judgements on a subsample before you write up;
    report agreement between this proxy and the human labels."""
    return int(answer_f1(prediction, reference) >= threshold)


# ---------------------------------------------------------------------------
# Attribution (ALCE style)
# ---------------------------------------------------------------------------

def citation_precision(cited: Sequence[str], gold: Sequence[str]) -> float:
    """Of the records the answer cited, how many are genuinely supporting."""
    if not cited:
        return 0.0
    gold_roots = {g.split("#")[0] for g in gold}
    hits = sum(1 for c in cited if c.split("#")[0] in gold_roots)
    return hits / len(cited)


def citation_recall(cited: Sequence[str], gold: Sequence[str]) -> float:
    """Of the supporting records, how many did the answer actually cite."""
    if not gold:
        return 1.0 if not cited else 0.0
    cited_roots = {c.split("#")[0] for c in cited}
    hits = sum(1 for g in gold if g.split("#")[0] in cited_roots)
    return hits / len(gold)


def retrieval_recall_at_k(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    """Ceiling on everything downstream: if the evidence was never retrieved,
    no amount of generator quality can recover it."""
    if not gold:
        return 1.0
    retrieved_roots = {r.split("#")[0] for r in retrieved}
    return sum(1 for g in gold if g.split("#")[0] in retrieved_roots) / len(gold)


# ---------------------------------------------------------------------------
# Selective prediction
# ---------------------------------------------------------------------------

def accuracy_at_coverage(
    probs: Sequence[float], correct: Sequence[int], coverage: float
) -> float:
    """Answer only the most confident `coverage` fraction; report accuracy there."""
    if not probs:
        return 0.0
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    n = max(1, int(round(coverage * len(probs))))
    kept = order[:n]
    return sum(correct[i] for i in kept) / n


def risk_coverage_curve(
    probs: Sequence[float], correct: Sequence[int]
) -> list[tuple[float, float]]:
    """Points of (coverage, risk) as the confidence threshold sweeps down."""
    if not probs:
        return []
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    points: list[tuple[float, float]] = []
    errors = 0
    for i, idx in enumerate(order, start=1):
        errors += 1 - correct[idx]
        points.append((i / len(order), errors / i))
    return points


def aurc(probs: Sequence[float], correct: Sequence[int]) -> float:
    """Area under the risk-coverage curve, lower is better. The single number
    that summarises whether the confidence score orders answers usefully."""
    points = risk_coverage_curve(probs, correct)
    if not points:
        return 0.0
    return sum(risk for _, risk in points) / len(points)


def expected_calibration_error(
    probs: Sequence[float], correct: Sequence[int], n_bins: int = 10
) -> float:
    """Weighted gap between stated confidence and observed accuracy per bin."""
    if not probs:
        return 0.0
    total = len(probs)
    error = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        members = [
            i for i, p in enumerate(probs)
            if (p > lo or (b == 0 and p >= lo)) and p <= hi
        ]
        if not members:
            continue
        avg_conf = sum(probs[i] for i in members) / len(members)
        avg_acc = sum(correct[i] for i in members) / len(members)
        error += (len(members) / total) * abs(avg_conf - avg_acc)
    return error


def confidently_wrong(
    probs: Sequence[float], correct: Sequence[int], tau_high: float
) -> int:
    """The number a maintenance manager actually cares about: answers given
    with high confidence that turned out to be wrong."""
    return sum(1 for p, c in zip(probs, correct) if p >= tau_high and c == 0)


def brier_score(probs: Sequence[float], correct: Sequence[int]) -> float:
    if not probs:
        return 0.0
    return sum((p - c) ** 2 for p, c in zip(probs, correct)) / len(probs)


def bootstrap_ci(
    values: Sequence[float], n_samples: int = 1000, alpha: float = 0.05, seed: int = 13
) -> tuple[float, float]:
    """Percentile bootstrap. On a 400 to 600 question set the confidence
    interval is wide; report it rather than a bare mean."""
    import random

    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_samples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(alpha / 2 * n_samples)]
    hi = means[min(n_samples - 1, int((1 - alpha / 2) * n_samples))]
    return (lo, hi)


def summarise(records: Sequence[dict], tau_high: float, coverage: float) -> dict:
    """Turn per-question records into the row that goes in the results table."""
    probs = [r["p_correct"] for r in records]
    correct = [r["correct"] for r in records]
    answered = [r for r in records if r["answered"]]

    f1_values = [r["f1"] for r in records]
    lo, hi = bootstrap_ci(f1_values)

    return {
        "n": len(records),
        "n_answered": len(answered),
        "n_referred": len(records) - len(answered),
        "referral_rate": round((len(records) - len(answered)) / max(1, len(records)), 4),
        "answer_f1": round(100 * sum(f1_values) / max(1, len(f1_values)), 1),
        "answer_f1_ci95": [round(100 * lo, 1), round(100 * hi, 1)],
        "exact_match": round(100 * sum(r["em"] for r in records) / max(1, len(records)), 1),
        "citation_precision": round(100 * sum(r["cite_p"] for r in records) / max(1, len(records)), 1),
        "citation_recall": round(100 * sum(r["cite_r"] for r in records) / max(1, len(records)), 1),
        "retrieval_recall": round(100 * sum(r["ret_recall"] for r in records) / max(1, len(records)), 1),
        "acc_at_coverage": round(100 * accuracy_at_coverage(probs, correct, coverage), 1),
        "aurc": round(100 * aurc(probs, correct), 1),
        "ece": round(100 * expected_calibration_error(probs, correct), 1),
        "brier": round(100 * brier_score(probs, correct), 1),
        "confidently_wrong": confidently_wrong(probs, correct, tau_high),
    }
