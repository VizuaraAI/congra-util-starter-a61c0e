"""Hybrid retrieval: BM25 plus a dense bi-encoder, fused by reciprocal rank fusion.

Both halves are optional at runtime. If rank_bm25 or sentence-transformers is
not installed, that half degrades to a simple fallback and the pipeline still
runs, so you can develop the gate before you have a GPU.

Retrieval sufficiency features computed here are consumed directly by
src/confidence.py, so keep the Retrieved dataclass stable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .config import Config
from .normalise import normalise


@dataclass
class Retrieved:
    """One retrieved passage plus the scores that feed the confidence gate."""
    doc_id: str
    text: str
    source: str
    asset_class: str
    score: float
    rank: int
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    query: str
    passages: list[Retrieved] = field(default_factory=list)

    def as_context(self) -> str:
        """Format passages for the generator prompt, one citation marker each."""
        return "\n\n".join(
            f"[{p.doc_id}] ({p.source}) {p.text}" for p in self.passages
        )

    def doc_ids(self) -> list[str]:
        return [p.doc_id for p in self.passages]


def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9<>:.#/-]+", text.lower())


class LexicalIndex:
    """BM25 over normalised text. Falls back to a compact local BM25 if the
    rank_bm25 package is unavailable, so this module never hard-fails."""

    def __init__(self, passages: Sequence[dict[str, Any]]):
        self.passages = list(passages)
        self.corpus_tokens = [_tokenise(p.get("text_norm") or p["text"]) for p in self.passages]
        self._impl = None
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._impl = BM25Okapi(self.corpus_tokens)
        except ImportError:
            self._df, self._avgdl = self._build_stats()

    def _build_stats(self) -> tuple[dict[str, int], float]:
        df: dict[str, int] = {}
        for tokens in self.corpus_tokens:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        lengths = [len(t) for t in self.corpus_tokens] or [1]
        return df, sum(lengths) / len(lengths)

    def scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_tokens = _tokenise(query)
        if self._impl is not None:
            return list(self._impl.get_scores(q_tokens))

        n_docs = len(self.corpus_tokens) or 1
        out: list[float] = []
        for tokens in self.corpus_tokens:
            length = len(tokens) or 1
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            score = 0.0
            for token in q_tokens:
                freq = counts.get(token, 0)
                if freq == 0:
                    continue
                df = self._df.get(token, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1 - b + b * length / self._avgdl)
                score += idf * freq * (k1 + 1) / denom
            out.append(score)
        return out


class DenseIndex:
    """Sentence-transformers bi-encoder. Returns zeros if unavailable, which
    makes `mode: hybrid` degrade cleanly to BM25 only."""

    def __init__(self, passages: Sequence[dict[str, Any]], model_name: str):
        self.passages = list(passages)
        self.model = None
        self.embeddings = None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self.model = SentenceTransformer(model_name)
            texts = [p.get("text_norm") or p["text"] for p in self.passages]
            self.embeddings = self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
        except Exception as exc:  # missing package, no weights, or offline
            print(f"[retrieval] dense index unavailable ({type(exc).__name__}), using BM25 only")

    def scores(self, query: str) -> list[float]:
        if self.model is None or self.embeddings is None:
            return [0.0] * len(self.passages)
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        return [float(v) for v in (self.embeddings @ q[0])]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], rrf_k: int = 60) -> dict[int, float]:
    """Standard RRF: a document's score is the sum of 1/(k + rank) across lists."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return fused


class HybridRetriever:
    def __init__(self, passages: Sequence[dict[str, Any]], cfg: Config):
        self.cfg = cfg
        self.passages = list(passages)
        self.mode = cfg.get_path("retrieval.mode", "hybrid")
        self.top_k = int(cfg.get_path("retrieval.top_k", 5))
        self.candidate_k = int(cfg.get_path("retrieval.candidate_k", 50))
        self.rrf_k = int(cfg.get_path("retrieval.rrf_k", 60))
        self.filter_by_asset = bool(cfg.get_path("retrieval.filter_by_asset_class", True))

        self.lexical = LexicalIndex(self.passages) if self.mode in ("bm25", "hybrid") else None
        self.dense = (
            DenseIndex(self.passages, cfg.get_path("retrieval.dense_model", ""))
            if self.mode in ("dense", "hybrid")
            else None
        )
        self.reranker = self._load_reranker() if cfg.get_path("retrieval.use_reranker", False) else None

    def _load_reranker(self):
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            return CrossEncoder(self.cfg.get_path("retrieval.reranker_model", ""))
        except Exception as exc:
            print(f"[retrieval] reranker unavailable ({type(exc).__name__}), skipping rerank")
            return None

    def _candidate_indices(self, asset_class: str | None) -> list[int]:
        """Structured pre-filter: a question about a breaker should not be able
        to retrieve pump history. 'generic' passages stay available to all."""
        if not self.filter_by_asset or not asset_class:
            return list(range(len(self.passages)))
        keep = [
            i for i, p in enumerate(self.passages)
            if p["asset_class"] in (asset_class, "generic")
        ]
        return keep or list(range(len(self.passages)))

    def retrieve(self, query: str, asset_class: str | None = None) -> RetrievalResult:
        allowed = self._candidate_indices(asset_class)
        q_norm = normalise(query) if self.cfg.get_path("data.normalise_short_text", True) else query

        bm25 = self.lexical.scores(q_norm) if self.lexical else [0.0] * len(self.passages)
        dense = self.dense.scores(q_norm) if self.dense else [0.0] * len(self.passages)

        rankings = []
        if self.lexical:
            rankings.append(sorted(allowed, key=lambda i: bm25[i], reverse=True)[: self.candidate_k])
        if self.dense:
            rankings.append(sorted(allowed, key=lambda i: dense[i], reverse=True)[: self.candidate_k])

        fused = reciprocal_rank_fusion(rankings, self.rrf_k) if rankings else {i: 0.0 for i in allowed}
        ordered = sorted(fused, key=lambda i: fused[i], reverse=True)[: max(self.top_k, 1)]

        passages = [
            Retrieved(
                doc_id=self.passages[i]["doc_id"],
                text=self.passages[i]["text"],
                source=self.passages[i]["source"],
                asset_class=self.passages[i]["asset_class"],
                score=float(fused[i]),
                rank=rank,
                bm25_score=float(bm25[i]),
                dense_score=float(dense[i]),
            )
            for rank, i in enumerate(ordered, start=1)
        ]

        if self.reranker is not None and passages:
            pairs = [(query, p.text) for p in passages]
            scores = self.reranker.predict(pairs)
            for p, s in zip(passages, scores):
                p.rerank_score = float(s)
            passages.sort(key=lambda p: p.rerank_score or 0.0, reverse=True)
            for rank, p in enumerate(passages, start=1):
                p.rank = rank

        return RetrievalResult(query=query, passages=passages)


def build_retriever(cfg: Config, passages: Sequence[dict[str, Any]]) -> HybridRetriever:
    return HybridRetriever(passages, cfg)
