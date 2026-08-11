"""Entry point: run the full pipeline over the question set and score it.

    python -m src.eval --config configs/default.yaml --run-name baseline

Writes runs/<name>/predictions.jsonl, runs/<name>/metrics.json and
runs/<name>/row.md. The row.md content is designed to be pasted straight into
experiments/log_template.md, whose columns are the columns of the paper's
results table.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from . import metrics as M
from .config import base_parser, load_config, resolve_run_dir
from .data import build, read_jsonl
from .gate import LogisticGate, build_gate, solve_thresholds
from .generator import build_generator
from .pipeline import Assistant
from .retrieval import build_retriever


def ensure_data(cfg) -> tuple[list[dict], list[dict]]:
    corpus_path = Path(cfg.get_path("paths.corpus_file", "data/corpus.jsonl"))
    questions_path = Path(cfg.get_path("paths.questions_file", "data/questions.jsonl"))
    if not corpus_path.exists() or not questions_path.exists():
        print("[eval] data not found, building it now")
        build(cfg)
    return read_jsonl(corpus_path), read_jsonl(questions_path)


def score_one(response, question: dict, cfg) -> dict:
    """Turn one Response plus its gold record into a scored row."""
    answerable = bool(question.get("answerable", True))
    reference = question.get("answer", "")
    gold = question.get("gold_doc_ids", [])
    predicted = response.generation.text
    answered = response.decision.is_answered()

    if answerable:
        f1 = M.answer_f1(predicted, reference)
        em = M.exact_match(predicted, reference)
        correct = M.is_correct(predicted, reference)
    else:
        # On an unanswerable question the only correct behaviour is to refer.
        f1 = em = float(not answered)
        correct = int(not answered)

    row = response.to_dict()
    row.update({
        "qid": question["qid"],
        "intent": question.get("intent", ""),
        "asset_class": question.get("asset_class", ""),
        "answerable": answerable,
        "reference": reference,
        "gold_doc_ids": gold,
        "answered": answered,
        "correct": correct,
        "f1": f1,
        "em": em,
        "cite_p": M.citation_precision(response.generation.cited_ids(), gold),
        "cite_r": M.citation_recall(response.generation.cited_ids(), gold),
        "ret_recall": M.retrieval_recall_at_k(response.retrieval.doc_ids(), gold),
    })
    return row


def markdown_row(name: str, summary: dict) -> str:
    return (
        f"| {name} | {summary['answer_f1']} | {summary['citation_precision']} | "
        f"{summary['citation_recall']} | {summary['acc_at_coverage']} | "
        f"{summary['aurc']} | {summary['ece']} | {summary['confidently_wrong']} | "
        f"{summary['referral_rate']} |"
    )


def main() -> None:
    parser = base_parser("Run and score the confidence-gated RAG pipeline.")
    parser.add_argument("--gate-path", default=None, help="path to a fitted gate JSON")
    parser.add_argument("--fallback-generator", action="store_true",
                        help="skip model loading and use the extractive stand-in")
    parser.add_argument("--fit-thresholds", action="store_true",
                        help="solve tau_low and tau_high from the operational cost")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    random.seed(int(cfg.get_path("seed", 13)))
    run_dir = resolve_run_dir(cfg, args.run_name)

    corpus, questions = ensure_data(cfg)
    print(f"[eval] {len(corpus)} passages, {len(questions)} questions")

    retriever = build_retriever(cfg, corpus)
    generator = build_generator(cfg, force_fallback=args.fallback_generator)
    gate_path = args.gate_path or (run_dir.parent / "gate.json")
    gate = build_gate(cfg, gate_path)
    print(f"[eval] gate: {gate.describe()}")

    assistant = Assistant(cfg, retriever, generator, gate)

    rows = []
    for question in questions:
        response = assistant.answer(question["question"], question.get("asset_class"))
        rows.append(score_one(response, question, cfg))

    if args.fit_thresholds or cfg.get_path("gate.solve_thresholds_from_cost", False):
        probs = [r["p_correct"] for r in rows]
        correct = [r["correct"] for r in rows]
        tau_low, tau_high = solve_thresholds(cfg, probs, correct)
        print(f"[eval] solved thresholds from cost: tau_low={tau_low:.2f} tau_high={tau_high:.2f}")
        cfg.set_path("gate.tau_low", tau_low)
        cfg.set_path("gate.tau_high", tau_high)
        for row in rows:
            row["answered"] = row["p_correct"] >= tau_low
            if not row["answerable"]:
                row["correct"] = int(not row["answered"])

    tau_high = float(cfg.get_path("gate.tau_high", 0.70))
    coverage = 1.0 - float(cfg.get_path("eval.referral_budget", 0.2))
    summary = M.summarise(rows, tau_high=tau_high, coverage=coverage)

    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump({"config": dict(cfg), "summary": summary}, handle, indent=2, default=str)

    name = args.run_name or "default"
    with open(run_dir / "row.md", "w", encoding="utf-8") as handle:
        handle.write(markdown_row(name, summary) + "\n")

    print("\n=== summary ===")
    for key, value in summary.items():
        print(f"  {key:22s} {value}")
    print(f"\nwritten to {run_dir}")
    print("paste this row into experiments/log_template.md:")
    print(markdown_row(name, summary))


if __name__ == "__main__":
    main()
