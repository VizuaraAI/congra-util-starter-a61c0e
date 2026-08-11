"""Fast sanity tests. Run before every commit: pytest tests/ -q

These test the plumbing, not the science. If they pass, the pipeline is
intact; they say nothing about whether the results are good.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import metrics as M
from src.config import load_config
from src.confidence import compute_confidence, semantic_dispersion
from src.data import build_corpus
from src.gate import LogisticGate, decide, operational_cost, solve_thresholds
from src.generator import ExtractiveGenerator
from src.normalise import normalise
from src.pipeline import Assistant
from src.retrieval import build_retriever

CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def assistant(cfg):
    corpus = build_corpus(cfg)
    return Assistant(cfg, build_retriever(cfg, corpus), ExtractiveGenerator(cfg), LogisticGate())


# --- normalisation ---------------------------------------------------------

def test_normalise_expands_maintenance_shorthand():
    out = normalise("pmp trppd hi vib")
    assert "pump" in out and "tripped" in out and "vibration" in out


def test_normalise_masks_asset_tags_but_keeps_class():
    assert "<ASSET:P>" in normalise("pump P-102 tripped")


def test_normalise_expands_units():
    assert "degrees celsius" in normalise("bearing temp 85c")


# --- retrieval -------------------------------------------------------------

def test_retrieval_returns_top_k(cfg, assistant):
    result = assistant.retriever.retrieve("pump high vibration", "pump")
    assert 0 < len(result.passages) <= int(cfg.get_path("retrieval.top_k"))
    assert [p.rank for p in result.passages] == list(range(1, len(result.passages) + 1))


def test_asset_filter_excludes_other_classes(assistant):
    result = assistant.retriever.retrieve("what is the trip level", "transformer")
    assert all(p.asset_class in ("transformer", "generic") for p in result.passages)


def test_retrieval_finds_the_gold_record(assistant):
    result = assistant.retriever.retrieve(
        "Pump P-102 tripped on high vibration, what did we do last time?", "pump"
    )
    assert any(p.doc_id.startswith("WO-4471") for p in result.passages)


# --- generation ------------------------------------------------------------

def test_generated_answer_carries_citations(assistant):
    response = assistant.answer("At what vibration level is the pump tripped?", "pump")
    assert response.generation.cited_ids(), "answer must cite at least one record"


def test_cited_ids_are_actually_retrieved(assistant):
    response = assistant.answer("At what vibration level is the pump tripped?", "pump")
    retrieved = set(response.retrieval.doc_ids())
    assert all(c in retrieved for c in response.generation.cited_ids())


# --- confidence ------------------------------------------------------------

def test_all_three_signals_are_in_range(cfg, assistant):
    response = assistant.answer("How often should the bearings be regreased?", "pump")
    report = response.confidence
    for value in (report.s_retrieval, report.s_selfeval, report.s_dispersion):
        assert 0.0 <= value <= 1.0


def test_dispersion_is_high_when_samples_agree():
    from src.generator import Generation

    agreeing = Generation(text="bearing replaced", samples=["bearing replaced"] * 4)
    disagreeing = Generation(
        text="bearing replaced",
        samples=["coupling insert worn", "pipe strain suspected",
                 "impeller unbalanced", "seal leaking"],
    )
    assert semantic_dispersion(agreeing)[0] > semantic_dispersion(disagreeing)[0]


def test_signals_can_be_switched_off_for_ablation(cfg, assistant):
    cfg.set_path("confidence.use_semantic_dispersion", False)
    response = assistant.answer("How often should the bearings be regreased?", "pump")
    assert response.confidence.s_dispersion == 0.0
    cfg.set_path("confidence.use_semantic_dispersion", True)


# --- gate ------------------------------------------------------------------

def test_gate_fits_and_separates_a_clean_signal():
    X = [[0.9, 0.9, 0.9]] * 20 + [[0.1, 0.1, 0.1]] * 20
    y = [1] * 20 + [0] * 20
    gate = LogisticGate().fit(X, y, epochs=400)
    assert gate.predict([0.9, 0.9, 0.9]) > gate.predict([0.1, 0.1, 0.1])


def test_gate_picks_the_three_actions(cfg):
    from src.confidence import ConfidenceReport

    cfg.set_path("gate.tau_low", 0.35)
    cfg.set_path("gate.tau_high", 0.70)

    class Fixed:
        def __init__(self, p):
            self.p = p

        def predict(self, _x):
            return self.p

    assert decide(cfg, Fixed(0.95), ConfidenceReport()).action == "answer"
    assert decide(cfg, Fixed(0.50), ConfidenceReport()).action == "caveat"
    assert decide(cfg, Fixed(0.10), ConfidenceReport()).action == "refer"


def test_expensive_wrong_answers_push_the_threshold_up(cfg):
    probs = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    correct = [1, 1, 0, 0, 0, 0]

    cfg.set_path("gate.cost_wrong", 1.0)
    cheap_low, _ = solve_thresholds(cfg, probs, correct)
    cfg.set_path("gate.cost_wrong", 50.0)
    expensive_low, _ = solve_thresholds(cfg, probs, correct)
    cfg.set_path("gate.cost_wrong", 10.0)

    assert expensive_low >= cheap_low


def test_operational_cost_counts_both_terms():
    probs, correct = [0.9, 0.1], [0, 1]
    # tau=0.5: the 0.9 answer is wrong (cost_wrong), the 0.1 is referred (cost_refer)
    assert operational_cost(probs, correct, 0.5, 10.0, 1.0) == pytest.approx(5.5)


# --- metrics ---------------------------------------------------------------

def test_answer_f1_ignores_citation_markers():
    assert M.answer_f1("the trip level is 7.1 mm/s [MAN-PUMP-5.3]",
                       "the trip level is 7.1 mm/s") == pytest.approx(1.0)


def test_citation_precision_and_recall():
    assert M.citation_precision(["A", "B"], ["A"]) == pytest.approx(0.5)
    assert M.citation_recall(["A"], ["A", "B"]) == pytest.approx(0.5)


def test_citation_metrics_match_chunked_doc_ids():
    assert M.citation_recall(["MAN-PUMP-5.3#0"], ["MAN-PUMP-5.3"]) == pytest.approx(1.0)


def test_accuracy_at_coverage_prefers_confident_answers():
    probs = [0.9, 0.8, 0.2, 0.1]
    correct = [1, 1, 0, 0]
    assert M.accuracy_at_coverage(probs, correct, 0.5) == pytest.approx(1.0)
    assert M.accuracy_at_coverage(probs, correct, 1.0) == pytest.approx(0.5)


def test_aurc_rewards_a_useful_confidence_ordering():
    correct = [1, 1, 0, 0]
    good = [0.9, 0.8, 0.2, 0.1]   # confident exactly when correct
    bad = [0.1, 0.2, 0.8, 0.9]    # confident exactly when wrong
    assert M.aurc(good, correct) < M.aurc(bad, correct)


def test_ece_is_zero_for_a_perfectly_calibrated_predictor():
    assert M.expected_calibration_error([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.0)


def test_confidently_wrong_counts_only_high_confidence_errors():
    assert M.confidently_wrong([0.9, 0.9, 0.2], [0, 1, 0], tau_high=0.7) == 1


# --- end to end ------------------------------------------------------------

def test_unanswerable_question_scores_lower_than_answerable(assistant):
    answerable = assistant.answer("How often should the bearings be regreased?", "pump")
    unanswerable = assistant.answer(
        "What is the correct torque setting for the casing bolts?", "pump"
    )
    assert unanswerable.confidence.s_retrieval <= answerable.confidence.s_retrieval


def test_response_serialises_with_every_reported_field(assistant):
    row = assistant.answer("How often should the bearings be regreased?", "pump").to_dict()
    for key in ("question", "answer", "retrieved", "cited",
                "s_retrieval", "s_selfeval", "s_dispersion", "p_correct", "action"):
        assert key in row
