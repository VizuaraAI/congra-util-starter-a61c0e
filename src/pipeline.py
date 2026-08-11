"""Wiring: question in, cited answer plus gate decision out.

This is the file to read if you want to understand the system in five minutes.
Everything else is a component this module calls in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .confidence import ConfidenceReport, compute_confidence
from .config import Config
from .gate import GateDecision, decide
from .generator import Generation
from .retrieval import HybridRetriever, RetrievalResult


@dataclass
class Response:
    question: str
    retrieval: RetrievalResult
    generation: Generation
    confidence: ConfidenceReport
    decision: GateDecision

    def user_facing_text(self, cfg: Config) -> str:
        """What the technician actually sees. The three actions differ here,
        which is the whole point of the system."""
        if self.decision.action == "refer":
            return (
                "REFERRED TO EXPERT. I could not find sufficient supporting records "
                f"(confidence {self.decision.p_correct:.2f} below {self.decision.tau_low:.2f}).\n"
                f"Closest records retrieved: {', '.join(self.retrieval.doc_ids()) or 'none'}\n"
                "Please route this to a maintenance engineer with the records above attached."
            )
        if self.decision.action == "caveat":
            return (
                f"{self.generation.text}\n\n"
                f"LOW CONFIDENCE ({self.decision.p_correct:.2f}). The supporting evidence is "
                "weak or partial. Verify against the cited records before acting."
            )
        return self.generation.text

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.generation.text,
            "retrieved": self.retrieval.doc_ids(),
            "cited": self.generation.cited_ids(),
            "s_retrieval": round(self.confidence.s_retrieval, 4),
            "s_selfeval": round(self.confidence.s_selfeval, 4),
            "s_dispersion": round(self.confidence.s_dispersion, 4),
            "p_correct": round(self.decision.p_correct, 4),
            "action": self.decision.action,
            "features": {k: round(v, 4) for k, v in self.confidence.features.items()},
        }


class Assistant:
    def __init__(self, cfg: Config, retriever: HybridRetriever, generator: Any, gate: Any):
        self.cfg = cfg
        self.retriever = retriever
        self.generator = generator
        self.gate = gate
        self.n_samples = (
            int(cfg.get_path("confidence.dispersion_samples", 5))
            if cfg.get_path("confidence.use_semantic_dispersion", True)
            else 0
        )

    def answer(self, question: str, asset_class: str | None = None) -> Response:
        retrieval = self.retriever.retrieve(question, asset_class)
        generation = self.generator.generate(question, retrieval, n_samples=self.n_samples)
        confidence = compute_confidence(
            self.cfg, question, retrieval, generation, generator=self.generator
        )
        decision = decide(self.cfg, self.gate, confidence)
        return Response(
            question=question,
            retrieval=retrieval,
            generation=generation,
            confidence=confidence,
            decision=decision,
        )
