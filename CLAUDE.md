# CLAUDE.md

Instructions for the coding agent working in this repository with Manisankar.

## Project goal

Build and evaluate **ConGRA-Util**: a confidence-gated retrieval-augmented
assistant for utility maintenance questions, running on a small language
model (1.5B to 7B) that could be deployed inside a utility's own network.

The research claim is not "RAG works on maintenance data". It is:

> A small model with a calibrated confidence gate is more useful in a
> high-consequence domain than a larger ungated model, because it refers the
> cases it cannot support to a human expert instead of answering them.

The target output is a 4 to 8 page workshop paper in about 8 weeks. The
placeholder draft lives in `../paper/main.tex` and its results table is the
contract this repo fulfils.

## Where things are

Read `README.md` first, then `src/pipeline.py`, which is the whole system in
one file. `configs/default.yaml` holds every tunable knob.

Signal names are load-bearing and appear in three places that must stay in
sync: `src/confidence.py` (`FEATURE_ORDER`), the config keys under
`confidence:`, and the ablation rows in `scripts/run_ablations.sh` and the
paper. If you rename a signal, change all of them together.

## Conventions

- **Python 3.10+, no frameworks.** Plain functions, dataclasses, argparse.
  No LangChain, no LlamaIndex. Manisankar needs to be able to explain every
  line to a reviewer.
- **Everything is configurable, nothing is hard-coded.** New knob goes in
  `configs/default.yaml` and is read via `cfg.get_path("section.key",
  default)`. Never read an env var for an experimental setting.
- **Graceful degradation is deliberate.** `retrieval.py` and `generator.py`
  fall back when a package or model is unavailable, so the pipeline always
  runs. Preserve this. Fallbacks must print a clear warning saying the
  output is not a reportable result.
- **Every run writes a config.** `runs/<name>/metrics.json` contains the
  full config that produced it. Do not add a code path that reports a
  number without saving the config beside it.
- **Type hints on public functions**, `from __future__ import annotations`
  at the top of every module.
- **No em dashes in prose or comments**, in this repo or in the paper.
  Use commas, colons, parentheses or semicolons.

## Working agreements

- **Do not invent results.** If asked to fill in the paper's table, run the
  experiment. If it cannot be run, say so and leave `XX.X` in place.
- **Change one thing per run.** Give it a `--run-name` that says what
  changed (`k10_reranked`, not `test3`), and append the printed row to
  `experiments/log_template.md` with a one-line note on what you expected
  and what actually happened.
- **Negative results are kept, not deleted.** "Semantic dispersion did not
  help on policy questions" is a finding and belongs in the paper's
  analysis section. Reviewers reward it.
- **Prefer reading one full trace over reading an aggregate.** When
  something looks wrong, run `python -m src.ask "<the question>"` and look
  at the retrieved records before touching the code.
- **Before any commit**: `pytest tests/ -q` and
  `python -m src.eval --run-name smoke --fallback-generator`.

## Current state

Working end to end on the bundled 12-passage sample corpus with the
extractive stand-in generator. Retrieval, all three confidence signals, gate
fitting, threshold solving from operational cost, and the full metric suite
are implemented and tested.

## Next steps, in order

1. **Replace the bundled sample with real public data** (`src/data.py`).
   Public maintenance and OEM manuals, public fault and incident reports,
   maintenance short-text corpora, an engineering QA set. Keep the schema in
   the module docstring exactly. This is the highest-value task in the
   project and the one reviewers will scrutinise most.
2. **Grow the question set to 400 to 600** across the four intents
   (history, procedure, diagnosis, policy), with an honest answerable /
   unanswerable split. Log inter-annotator agreement on a subsample; the
   paper's Limitations section already promises this.
3. **Swap in a real backbone.** Qwen2.5-1.5B-Instruct first, then 7B and
   Phi-3-mini. Report latency and peak VRAM, not just accuracy.
4. **Implement true P(True)** in `HFGenerator` (add a `score_true` method
   returning the probability of the "True" token). `confidence.py` already
   calls it if present and falls back to a citation-based proxy if not.
5. **Replace the meaning-cluster proxy** in `confidence.semantic_dispersion`
   with a bidirectional NLI model. The function signature does not change.
6. **Turn on the cross-encoder reranker** and re-fit the gate; retrieval
   sufficiency features get much sharper when scores are calibrated.
7. **Run the full ablation grid** (`scripts/run_ablations.sh`) and regenerate
   `../paper/figures/make_figures.py` with the measured arrays.
8. **Fill the paper's table**, replacing every `XX.X`, and write the error
   analysis section from 50 hand-coded gate failures.

## Things that will go wrong, and what they mean

- **Everything gets referred.** The gate is too conservative, usually
  because retrieval sufficiency is near zero. Check that normalisation is on
  and that the question and passages are compared in the same normalised
  space.
- **Nothing gets referred.** The calibration split is too small or too easy.
  Confirm the unanswerable questions are actually unanswerable from the
  current corpus.
- **Citation precision is high but recall is low.** The model is citing one
  safe record and ignoring the rest. Raise `retrieval.top_k` and check the
  prompt is still demanding a citation per sentence.
- **Retrieval recall is the ceiling.** If `retrieval_recall` in the metrics
  is low, no generator or gate change can help. Fix retrieval first.
