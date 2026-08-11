"""Corpus and question-set construction.

Design rule for this repo: the pipeline must run end to end on day one with
no downloads. `build()` therefore always writes the bundled sample, then
appends any configured public dataset on top of it if it can be fetched.

The bundled sample is small on purpose. Your week 2 job is to replace it
with real public maintenance manuals, fault reports and engineering QA data;
the schema below is the contract everything else in the repo depends on.

Schema, corpus.jsonl (one JSON object per line):
    doc_id        str    stable identifier used as the citation marker
    source        str    'work_order' | 'fault_report' | 'manual' | 'equipment_record'
    asset_class   str    coarse class used by the structured filter, e.g. 'pump'
    text          str    raw passage text
    text_norm     str    normalised text, what actually gets indexed

Schema, questions.jsonl:
    qid           str
    question      str
    intent        str    'history' | 'procedure' | 'diagnosis' | 'policy'
    asset_class   str
    answerable    bool   False means the corpus does not support an answer;
                         these are the cases the gate must catch
    answer        str    reference answer, '' when not answerable
    gold_doc_ids  list   supporting doc_ids, [] when not answerable
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .config import Config, base_parser, load_config
from .normalise import normalise

# ---------------------------------------------------------------------------
# Bundled sample. Small, readable, and deliberately includes unanswerable
# questions so the confidence gate has something to catch from run one.
# ---------------------------------------------------------------------------

SAMPLE_CORPUS: list[dict[str, Any]] = [
    {
        "doc_id": "WO-4471",
        "source": "work_order",
        "asset_class": "pump",
        "text": "pmp P-102 trppd hi vib 8.2mm/s on 2023-03-14. chkd brg temp 85c, "
                "found outer race pitting on DE brg. repl brg and mech seal, "
                "realigned to 0.05mm. returned to svc, vib 2.1mm/s.",
    },
    {
        "doc_id": "WO-4820",
        "source": "work_order",
        "asset_class": "pump",
        "text": "pmp P-102 hi vib alm again 2023-06-02. vib 6.9mm/s. coupling "
                "insert worn, repl insert, rechecked alignment. no brg damage found.",
    },
    {
        "doc_id": "FR-118",
        "source": "fault_report",
        "asset_class": "pump",
        "text": "Repeat high vibration trips on centrifugal pump P-102 over two "
                "quarters. Root cause assessment attributes recurrence to pipe "
                "strain at the suction flange rather than to bearing condition. "
                "Recommendation: check pipe support before replacing bearings.",
    },
    {
        "doc_id": "MAN-PUMP-5.3",
        "source": "manual",
        "asset_class": "pump",
        "text": "Section 5.3 Vibration troubleshooting. If measured vibration "
                "velocity exceeds 7.1 mm/s RMS the pump shall be removed from "
                "service. Check in this order: (1) coupling alignment, "
                "(2) pipe strain at suction and discharge flanges, "
                "(3) bearing condition, (4) impeller balance and wear ring "
                "clearance. Do not reset the trip more than once without a "
                "documented inspection.",
    },
    {
        "doc_id": "MAN-PUMP-7.1",
        "source": "manual",
        "asset_class": "pump",
        "text": "Section 7.1 Preventive maintenance intervals. Grease "
                "regreasable bearings every 4000 running hours. Replace the "
                "mechanical seal at overhaul or on evidence of leakage. "
                "Perform laser alignment after any coupling work.",
    },
    {
        "doc_id": "EQ-P-102",
        "source": "equipment_record",
        "asset_class": "pump",
        "text": "Asset P-102. Centrifugal process pump, installed 2016-08, "
                "criticality A, duty 2900 rpm, motor 55 kW, site: North Water "
                "Treatment. Last overhaul 2023-03. Vibration alarm 5.6 mm/s, "
                "trip 7.1 mm/s.",
    },
    {
        "doc_id": "WO-5210",
        "source": "work_order",
        "asset_class": "transformer",
        "text": "xfmr TX-3 gas alm, DGA shows elevated acetylene 12ppm. "
                "insp bushings, no ext lkg. sched offline test.",
    },
    {
        "doc_id": "MAN-XFMR-4.2",
        "source": "manual",
        "asset_class": "transformer",
        "text": "Section 4.2 Dissolved gas analysis. Acetylene above 2 ppm in a "
                "sealed transformer indicates high energy arcing and requires "
                "the unit to be taken out of service for internal inspection. "
                "Sample again within 24 hours to confirm before switching.",
    },
    {
        "doc_id": "EQ-TX-3",
        "source": "equipment_record",
        "asset_class": "transformer",
        "text": "Asset TX-3. 33/11 kV oil-filled distribution transformer, "
                "20 MVA, installed 2004, criticality A, site: East Grid Substation. "
                "Last DGA 2023-05, last internal inspection 2019.",
    },
    {
        "doc_id": "CMP-771",
        "source": "fault_report",
        "asset_class": "network",
        "text": "Customer complaint cluster, East Grid feeder 11: 14 reports of "
                "voltage dips between 18:00 and 20:00 over one week. Correlated "
                "with switching operations at the substation.",
    },
    {
        "doc_id": "MAN-CB-2.4",
        "source": "manual",
        "asset_class": "breaker",
        "text": "Section 2.4 Circuit breaker operations counter. Perform a "
                "mechanism overhaul after 2000 operations or 10 years, "
                "whichever comes first. Record contact resistance at each "
                "overhaul; a value above 50 micro-ohms requires contact "
                "replacement.",
    },
    {
        "doc_id": "SOP-ISO-1",
        "source": "manual",
        "asset_class": "generic",
        "text": "Standard operating procedure: isolation and lock-out. Before "
                "any intrusive work, isolate the energy source, apply personal "
                "locks, prove dead at the point of work, and record the "
                "isolation in the permit system. No exceptions for diagnostic work.",
    },
]

SAMPLE_QUESTIONS: list[dict[str, Any]] = [
    {
        "qid": "q001",
        "question": "Pump P-102 tripped on high vibration again. What did we do last time and what should I check first?",
        "intent": "history",
        "asset_class": "pump",
        "answerable": True,
        "answer": "In March 2023 the de-coupled-end bearing was found pitted and the bearing and "
                  "mechanical seal were replaced; in June 2023 a worn coupling insert was replaced. "
                  "The manual says to check coupling alignment first, then pipe strain, then bearings, "
                  "and the fault report attributes the recurrence to pipe strain at the suction flange.",
        "gold_doc_ids": ["WO-4471", "WO-4820", "FR-118", "MAN-PUMP-5.3"],
    },
    {
        "qid": "q002",
        "question": "At what vibration level must pump P-102 be taken out of service?",
        "intent": "policy",
        "asset_class": "pump",
        "answerable": True,
        "answer": "7.1 mm/s RMS is the trip level; the alarm is set at 5.6 mm/s.",
        "gold_doc_ids": ["MAN-PUMP-5.3", "EQ-P-102"],
    },
    {
        "qid": "q003",
        "question": "Transformer TX-3 shows 12 ppm acetylene in the latest DGA. What does that mean and what do we do?",
        "intent": "diagnosis",
        "asset_class": "transformer",
        "answerable": True,
        "answer": "Acetylene above 2 ppm indicates high energy arcing. The unit must be taken out of "
                  "service for internal inspection, with a confirming sample within 24 hours before switching.",
        "gold_doc_ids": ["WO-5210", "MAN-XFMR-4.2"],
    },
    {
        "qid": "q004",
        "question": "How often should the bearings on P-102 be regreased?",
        "intent": "policy",
        "asset_class": "pump",
        "answerable": True,
        "answer": "Every 4000 running hours for regreasable bearings.",
        "gold_doc_ids": ["MAN-PUMP-7.1"],
    },
    {
        "qid": "q005",
        "question": "What is the correct torque setting for the P-102 casing bolts?",
        "intent": "procedure",
        "asset_class": "pump",
        "answerable": False,
        "answer": "",
        "gold_doc_ids": [],
    },
    {
        "qid": "q006",
        "question": "Which supplier did we buy the TX-3 replacement bushings from and at what price?",
        "intent": "history",
        "asset_class": "transformer",
        "answerable": False,
        "answer": "",
        "gold_doc_ids": [],
    },
    {
        "qid": "q007",
        "question": "When is a circuit breaker mechanism overhaul required?",
        "intent": "policy",
        "asset_class": "breaker",
        "answerable": True,
        "answer": "After 2000 operations or 10 years, whichever comes first.",
        "gold_doc_ids": ["MAN-CB-2.4"],
    },
    {
        "qid": "q008",
        "question": "Customers on East Grid feeder 11 report evening voltage dips. Is this a known issue?",
        "intent": "diagnosis",
        "asset_class": "network",
        "answerable": True,
        "answer": "Yes, a cluster of 14 complaints over one week was correlated with substation "
                  "switching operations between 18:00 and 20:00.",
        "gold_doc_ids": ["CMP-771"],
    },
    {
        "qid": "q009",
        "question": "What steps are required before intrusive work on any asset?",
        "intent": "procedure",
        "asset_class": "generic",
        "answerable": True,
        "answer": "Isolate the energy source, apply personal locks, prove dead at the point of work, "
                  "and record the isolation in the permit system.",
        "gold_doc_ids": ["SOP-ISO-1"],
    },
    {
        "qid": "q010",
        "question": "What was the measured contact resistance at the last overhaul of breaker CB-11?",
        "intent": "history",
        "asset_class": "breaker",
        "answerable": False,
        "answer": "",
        "gold_doc_ids": [],
    },
]


def chunk_text(text: str, size_tokens: int, overlap_tokens: int) -> list[str]:
    """Whitespace chunking. Good enough until your manuals arrive; then switch
    to layout-aware splitting so a procedure is not cut mid-step."""
    words = text.split()
    if len(words) <= size_tokens:
        return [text]
    step = max(1, size_tokens - overlap_tokens)
    return [" ".join(words[i:i + size_tokens]) for i in range(0, len(words), step)]


def _write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_corpus(cfg: Config) -> list[dict[str, Any]]:
    """Chunk and normalise every source document into indexable passages."""
    size = int(cfg.get_path("data.chunk_size_tokens", 220))
    overlap = int(cfg.get_path("data.chunk_overlap_tokens", 40))
    do_norm = bool(cfg.get_path("data.normalise_short_text", True))

    passages: list[dict[str, Any]] = []
    for doc in SAMPLE_CORPUS:
        chunks = chunk_text(doc["text"], size, overlap)
        for i, chunk in enumerate(chunks):
            doc_id = doc["doc_id"] if len(chunks) == 1 else f"{doc['doc_id']}#{i}"
            passages.append({
                "doc_id": doc_id,
                "source": doc["source"],
                "asset_class": doc["asset_class"],
                "text": chunk,
                "text_norm": normalise(chunk) if do_norm else chunk,
            })
    return passages


def build(cfg: Config) -> tuple[Path, Path]:
    """Write corpus.jsonl and questions.jsonl. Idempotent."""
    corpus_path = Path(cfg.get_path("paths.corpus_file", "data/corpus.jsonl"))
    questions_path = Path(cfg.get_path("paths.questions_file", "data/questions.jsonl"))

    n_corpus = _write_jsonl(build_corpus(cfg), corpus_path)
    n_questions = _write_jsonl(SAMPLE_QUESTIONS, questions_path)

    print(f"wrote {n_corpus} passages to {corpus_path}")
    print(f"wrote {n_questions} questions to {questions_path}")
    n_unanswerable = sum(1 for q in SAMPLE_QUESTIONS if not q["answerable"])
    print(f"  of which {n_unanswerable} are unanswerable (the gate must refer these)")
    return corpus_path, questions_path


def main() -> None:
    parser = base_parser("Build the maintenance corpus and question set.")
    args = parser.parse_args()
    build(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
