"""Entry point: ask the assistant a single question and see the gate decide.

    python -m src.ask "Pump P-102 tripped on high vibration again, what now?"
    python -m src.ask --demo

Use this constantly. Reading one full trace (retrieved records, three signals,
P(correct), action) teaches you more about where the system fails than any
aggregate metric.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .config import base_parser, load_config
from .data import read_jsonl
from .eval import ensure_data
from .gate import build_gate
from .generator import build_generator
from .pipeline import Assistant
from .retrieval import build_retriever

DEMO_QUESTIONS = [
    ("Pump P-102 tripped on high vibration again. What did we do last time and what should I check first?", "pump"),
    ("Transformer TX-3 shows 12 ppm acetylene in the latest DGA. What does that mean?", "transformer"),
    ("What is the correct torque setting for the P-102 casing bolts?", "pump"),
]


def show(response, cfg) -> None:
    print("=" * 78)
    print(f"Q: {response.question}")
    print("-" * 78)
    print("retrieved:", ", ".join(response.retrieval.doc_ids()) or "nothing")
    for p in response.retrieval.passages:
        marker = p.rerank_score if p.rerank_score is not None else p.score
        print(f"   [{p.doc_id:16s}] rank {p.rank}  score {marker:.4f}  ({p.source})")
    print("-" * 78)
    print("signals:")
    print(f"   retrieval sufficiency  {response.confidence.s_retrieval:.3f}")
    print(f"   self-evaluation        {response.confidence.s_selfeval:.3f}")
    print(f"   semantic dispersion    {response.confidence.s_dispersion:.3f}")
    print(f"   P(correct)             {response.decision.p_correct:.3f}")
    print(f"   action                 {response.decision.action.upper()} "
          f"(tau_low={response.decision.tau_low}, tau_high={response.decision.tau_high})")
    print("-" * 78)
    print(response.user_facing_text(cfg))
    print("=" * 78)
    print()


def main() -> None:
    parser = base_parser("Ask the maintenance assistant one question.")
    parser.add_argument("question", nargs="*", help="the question to ask")
    parser.add_argument("--asset-class", default=None, help="pump, transformer, breaker, network")
    parser.add_argument("--demo", action="store_true", help="run three built-in questions")
    parser.add_argument("--gate-path", default=None)
    parser.add_argument("--fallback-generator", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    corpus, _ = ensure_data(cfg)

    retriever = build_retriever(cfg, corpus)
    generator = build_generator(cfg, force_fallback=args.fallback_generator)
    gate_path = args.gate_path or Path(cfg.get_path("paths.runs_dir", "runs")) / "gate.json"
    assistant = Assistant(cfg, retriever, generator, build_gate(cfg, gate_path))

    if args.demo or not args.question:
        for question, asset_class in DEMO_QUESTIONS:
            show(assistant.answer(question, asset_class), cfg)
        return

    show(assistant.answer(" ".join(args.question), args.asset_class), cfg)


if __name__ == "__main__":
    main()
