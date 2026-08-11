# congra-util

**Confidence-Gated SLM-RAG Assistant for Utility Maintenance**

Starter repository for Manisankar, Vizuara SLM Bootcamp research track.

This is the code half of your Research Starter Kit. The other half is the
placeholder paper draft in `../paper/`. The two are wired together on
purpose: the rows this repo prints go straight into the paper's results
table, and the ablations here are the panels of the paper's figure 2.

---

## What you are building

A maintenance assistant that a technician can actually trust, built on a
small language model that runs inside the utility's own network.

Ask it "pump P-102 tripped on high vibration again, what do I check first?"
and it will:

1. **Retrieve** supporting records (work orders, fault reports, manual
   sections, equipment records) with a hybrid BM25 plus dense retriever
   tuned for maintenance shorthand.
2. **Answer** with a citation marker after every sentence, so each claim is
   traceable to a specific record.
3. **Score its own confidence** from three signals: how sufficient the
   retrieved evidence is, what the model itself says about its answer, and
   how much repeated samples disagree in meaning.
4. **Decide what to do**: answer, answer with a caveat, or refer the case to
   a human expert.

Step 4 is the research contribution. Anyone can build steps 1 to 3. The
question your paper answers is whether a small model plus a good gate beats
a bigger model with no gate, at the operating point a real utility cares
about.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You do **not** need a GPU to get started. The pipeline runs end to end on a
laptop using a dependency-free extractive stand-in for the generator, so you
can build and debug the gate before you have model weights.

---

## First three things to run

**1. Build the data and look at it.** Takes seconds.

```bash
python -m src.data
head -3 data/corpus.jsonl
```

Twelve bundled passages and ten questions, three of which are deliberately
**unanswerable** from the corpus. Those three are the whole point: they are
what the gate must catch.

**2. Ask it something and read the full trace.**

```bash
python -m src.ask --demo --fallback-generator
```

You will see the retrieved records, all three confidence signals,
P(correct), and the action taken. Read this output carefully. It teaches you
more about where the system fails than any aggregate number will.

**3. Run the baseline, then the gated system, and compare.**

```bash
bash scripts/run_baseline.sh --fallback-generator   # ungated RAG
bash scripts/run_gated.sh    --fallback-generator   # fit gate, then evaluate
cat runs/*/row.md
```

Those two rows are the first and last rows of Table 1 in your paper.

---

## Repository layout

```
configs/default.yaml        every knob, one file. Start here when confused.
src/
  config.py                 YAML loading plus --set key=value overrides
  normalise.py              "pmp trppd hi vib" -> "pump tripped high vibration"
  data.py                   corpus.jsonl and questions.jsonl, plus the schema
  retrieval.py              BM25 + dense, reciprocal rank fusion, reranker
  generator.py              the SLM, prompted to cite every sentence
  confidence.py             the three signals (s_r, s_e, s_d)
  gate.py                   logistic fusion, thresholds, operational cost
  metrics.py                answer, attribution and selective metrics
  pipeline.py               the whole system in one readable file
  ask.py                    entry point: one question, full trace
  train_gate.py             entry point: fit the gate on a calibration split
  eval.py                   entry point: run and score everything
scripts/
  run_baseline.sh           ungated RAG (paper Table 1, row 2)
  run_gated.sh              the full method (paper Table 1, "ours")
  run_ablations.sh          every signal subset (paper Figure 2, right panel)
experiments/log_template.md your experiment log; rows map to the paper table
tests/                      fast sanity tests, run them before every commit
```

Nothing here is pseudo-code. Every file runs.

---

## Moving from the stand-in to a real model

When you have a GPU (week 3 of the roadmap):

```bash
# drop --fallback-generator and the real model loads
python -m src.ask --demo
python -m src.eval --run-name qwen15b

# try a bigger backbone
python -m src.eval --run-name qwen7b --set generator.model=Qwen/Qwen2.5-7B-Instruct
```

Turn on the pieces you deferred, one at a time, and log each change:

```bash
python -m src.eval --run-name reranked --set retrieval.use_reranker=true
python -m src.eval --run-name k10      --set retrieval.top_k=10
python -m src.eval --run-name norm_off --set data.normalise_short_text=false
```

---

## Replacing the bundled sample with real data

The bundled corpus is a scaffold, not a dataset. In week 2 you replace it
with real public sources: maintenance and OEM manuals, public fault and
incident reports, maintenance short-text corpora, and an engineering QA set.

Keep the schema in the docstring at the top of `src/data.py` exactly as it
is and everything downstream keeps working. Add a loader function per
source, have it emit the same fields, and append to `SAMPLE_CORPUS` or
replace `build_corpus`. Do not commit data files; loaders download.

Aim for 400 to 600 questions with an honest answerable / unanswerable split.
This is the single highest-value thing you will build, and it is the part
reviewers will scrutinise most.

---

## Tests

```bash
pytest tests/ -q
```

Fast and dependency-light. If these pass, the plumbing is intact.

---

## A note on honesty

`--fallback-generator` exists so you can develop without weights. Numbers
produced with it are **plumbing checks, not results**, and must never appear
in the paper. Every number you report should come from a named model, with
the config saved in `runs/<name>/metrics.json` alongside it.
