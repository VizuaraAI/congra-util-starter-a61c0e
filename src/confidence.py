"""The three confidence signals.

  s_r  retrieval sufficiency   how strong and how separated is the evidence
  s_e  self-evaluation         does the model think its own answer is right
  s_d  semantic dispersion     do repeated samples agree in meaning

Each returns a value in [0, 1] and a dict of raw features. Keep the feature
names stable: they become the columns of the gate's training matrix and the
rows of your ablation table in the paper.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .generator import Generation
from .normalise import normalise
from .retrieval import RetrievalResult

FEATURE_ORDER = ["s_retrieval", "s_selfeval", "s_dispersion"]


@dataclass
class ConfidenceReport:
    s_retrieval: float = 0.0
    s_selfeval: float = 0.0
    s_dispersion: float = 0.0
    features: dict[str, float] = field(default_factory=dict)

    def vector(self, use: dict[str, bool] | None = None) -> list[float]:
        """Feature vector for the gate. `use` switches signals off for ablations."""
        use = use or {}
        return [
            self.s_retrieval if use.get("s_retrieval", True) else 0.0,
            self.s_selfeval if use.get("s_selfeval", True) else 0.0,
            self.s_dispersion if use.get("s_dispersion", True) else 0.0,
        ]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower()))


# ---------------------------------------------------------------------------
# Signal 1: retrieval sufficiency
# ---------------------------------------------------------------------------

def retrieval_sufficiency(retrieval: RetrievalResult) -> tuple[float, dict[str, float]]:
    """Strong top-1 evidence and a clear margin over rank k means the corpus
    probably supports an answer. A flat score profile means it probably does not."""
    passages = retrieval.passages
    if not passages:
        return 0.0, {"ret_top1": 0.0, "ret_mean": 0.0, "ret_margin": 0.0, "ret_qcover": 0.0}

    scores = [p.rerank_score if p.rerank_score is not None else p.score for p in passages]
    top1 = float(scores[0])
    mean = float(sum(scores) / len(scores))
    margin = float(top1 - scores[-1]) if len(scores) > 1 else 0.0
    denom = abs(top1) + 1e-9
    rel_margin = margin / denom

    # Lexical coverage: what fraction of the question's content words appear
    # anywhere in the retrieved evidence. Cheap, and surprisingly discriminative
    # on unanswerables. Both sides are normalised first, otherwise "vibration"
    # in the question never matches "vib" in a work order and every question
    # looks unsupported.
    q_words = _content_words(normalise(retrieval.query))
    p_words: set[str] = set()
    for p in passages:
        p_words |= _content_words(normalise(p.text))
    coverage = len(q_words & p_words) / max(1, len(q_words))

    score = 0.6 * coverage + 0.4 * _sigmoid(8.0 * rel_margin - 2.0)
    return float(min(1.0, max(0.0, score))), {
        "ret_top1": top1,
        "ret_mean": mean,
        "ret_margin": margin,
        "ret_qcover": float(coverage),
    }


# ---------------------------------------------------------------------------
# Signal 2: self-evaluation
# ---------------------------------------------------------------------------

SELF_EVAL_PROMPT = """Question: {question}

Proposed answer: {answer}

Supporting records:
{context}

Is the proposed answer fully supported by the records above? \
Reply with exactly one word, True or False."""


def self_evaluation(
    cfg: Config,
    question: str,
    generation: Generation,
    retrieval: RetrievalResult,
    generator: Any = None,
) -> tuple[float, dict[str, float]]:
    """P(True) in the style of Kadavath et al. If the generator cannot score
    tokens, fall back to a citation-grounded proxy: an answer whose every
    sentence cites a retrieved record is more likely to be supported."""
    refusal = cfg.get_path("generator.refusal_string", "")
    if refusal and refusal.strip().lower() in generation.text.strip().lower():
        return 0.0, {"self_refused": 1.0, "self_ptrue": 0.0, "self_cite_rate": 0.0}

    if generation.self_eval_prob is not None:
        p_true = float(generation.self_eval_prob)
    elif generator is not None and hasattr(generator, "score_true"):
        p_true = float(generator.score_true(
            SELF_EVAL_PROMPT.format(
                question=question, answer=generation.text, context=retrieval.as_context()
            )
        ))
    else:
        p_true = -1.0  # not available, use the proxy below

    sentences = generation.sentences()
    cite_rate = 1.0 - (len(generation.uncited_sentences()) / max(1, len(sentences)))
    retrieved = set(retrieval.doc_ids())
    cited = generation.cited_ids()
    valid_rate = (
        sum(1 for c in cited if c in retrieved) / len(cited) if cited else 0.0
    )

    proxy = 0.5 * cite_rate + 0.5 * valid_rate
    score = proxy if p_true < 0 else 0.5 * p_true + 0.5 * proxy
    return float(min(1.0, max(0.0, score))), {
        "self_refused": 0.0,
        "self_ptrue": max(0.0, p_true),
        "self_cite_rate": float(cite_rate),
        "self_cite_valid": float(valid_rate),
    }


# ---------------------------------------------------------------------------
# Signal 3: semantic dispersion
# ---------------------------------------------------------------------------

def _semantic_key(text: str) -> frozenset[str]:
    """Cheap meaning proxy: the set of content words plus every number.
    Swap for a bidirectional NLI model (Kuhn et al.) once you have a GPU;
    the interface below does not change."""
    words = _content_words(text)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
    return frozenset(words | numbers)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def semantic_dispersion(
    generation: Generation, threshold: float = 0.6
) -> tuple[float, dict[str, float]]:
    """Cluster the sampled generations by meaning, then take entropy over the
    cluster masses. Low entropy (the model says the same thing every time)
    means high confidence. Returns 1 - normalised entropy."""
    texts = [generation.text] + list(generation.samples)
    if len(texts) < 2:
        return 0.5, {"disp_n_samples": float(len(texts)), "disp_n_clusters": 1.0, "disp_entropy": 0.0}

    keys = [_semantic_key(t) for t in texts]
    clusters: list[list[int]] = []
    for i, key in enumerate(keys):
        for cluster in clusters:
            if _jaccard(key, keys[cluster[0]]) >= threshold:
                cluster.append(i)
                break
        else:
            clusters.append([i])

    n = len(texts)
    entropy = -sum((len(c) / n) * math.log(len(c) / n) for c in clusters)
    max_entropy = math.log(n)
    normalised = entropy / max_entropy if max_entropy > 0 else 0.0
    return float(1.0 - normalised), {
        "disp_n_samples": float(n),
        "disp_n_clusters": float(len(clusters)),
        "disp_entropy": float(entropy),
    }


# ---------------------------------------------------------------------------

def compute_confidence(
    cfg: Config,
    question: str,
    retrieval: RetrievalResult,
    generation: Generation,
    generator: Any = None,
) -> ConfidenceReport:
    report = ConfidenceReport()
    features: dict[str, float] = {}

    if cfg.get_path("confidence.use_retrieval_sufficiency", True):
        report.s_retrieval, feats = retrieval_sufficiency(retrieval)
        features.update(feats)

    if cfg.get_path("confidence.use_self_evaluation", True):
        report.s_selfeval, feats = self_evaluation(cfg, question, generation, retrieval, generator)
        features.update(feats)

    if cfg.get_path("confidence.use_semantic_dispersion", True):
        report.s_dispersion, feats = semantic_dispersion(generation)
        features.update(feats)

    report.features = features
    return report
