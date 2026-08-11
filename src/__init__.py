"""congra-util: a confidence-gated SLM-RAG assistant for utility maintenance.

Module map (read in this order):
    config      loading configs/default.yaml with command line overrides
    normalise   maintenance short-text cleanup (abbreviations, units, tags)
    data        building corpus.jsonl and questions.jsonl from public sources
    retrieval   BM25 + dense hybrid retriever with reciprocal rank fusion
    generator   the small language model, prompted to cite every claim
    confidence  the three confidence signals
    gate        fusing signals into P(correct) and deciding the action
    metrics     answer, attribution and selective-prediction metrics
    train_gate  entry point: fit the gate on a calibration split
    eval        entry point: run the full pipeline and score it
"""

__version__ = "0.1.0"
