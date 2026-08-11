# Experiment log: ConGRA-Util

One row per run. `python -m src.eval` prints the row for you; paste it in and
add the note by hand. The columns are the columns of Table 1 in
`../paper/main.tex`, so a finished log is a finished results table.

Rule: **change one thing per run**, and write down what you expected
*before* you look at the number. Runs where the result surprised you are the
ones worth writing about in the paper.

---

## Table 1: main comparison

Paste rows here. Replace the `XX.X` in the paper with these values.

| Run | Ans. F1 | Cit. P | Cit. R | Acc.@80% cov. | AURC $\downarrow$ | ECE $\downarrow$ | Conf. wrong $\downarrow$ | Referral rate |
|---|---|---|---|---|---|---|---|---|
| closed_book | | | | | | | | |
| baseline_ungated | | | | | | | | |
| logprob_threshold | | | | | | | | |
| verbalized_conf | | | | | | | | |
| rtuning_refusal | | | | | | | | |
| crag_evaluator | | | | | | | | |
| **congra_util (ours)** | | | | | | | | |
| frontier_reference | | | | | | | | |

## Table 2: signal ablation (paper Figure 2, right panel)

| Run | $s_r$ | $s_e$ | $s_d$ | Acc.@80% cov. | AURC $\downarrow$ | Note |
|---|---|---|---|---|---|---|
| ablate_retrieval_only | yes | no | no | | | |
| ablate_selfeval_only | no | yes | no | | | |
| ablate_dispersion_only | no | no | yes | | | |
| ablate_retrieval_selfeval | yes | yes | no | | | |
| ablate_retrieval_disp | yes | no | yes | | | |
| ablate_selfeval_disp | no | yes | yes | | | |
| **ablate_all_three** | yes | yes | yes | | | |

## Table 3: model scale

| Run | Backbone | Params | Ans. F1 | Acc.@80% cov. | Latency (s) | Peak VRAM (GB) |
|---|---|---|---|---|---|---|
| qwen05b | Qwen2.5-0.5B-Instruct | 0.5B | | | | |
| qwen15b | Qwen2.5-1.5B-Instruct | 1.5B | | | | |
| qwen3b | Qwen2.5-3B-Instruct | 3B | | | | |
| qwen7b | Qwen2.5-7B-Instruct | 7B | | | | |
| phi3mini | Phi-3-mini-4k-instruct | 3.8B | | | | |

## Table 4: retrieval and normalisation

| Run | top-$k$ | Reranker | Normalisation | Retrieval recall | Ans. F1 | Acc.@80% cov. |
|---|---|---|---|---|---|---|
| topk_3 | 3 | no | yes | | | |
| topk_5 | 5 | no | yes | | | |
| topk_10 | 10 | no | yes | | | |
| reranked | 5 | yes | yes | | | |
| norm_off | 5 | no | **no** | | | |

---

# Run journal

Copy this block for every run.

---

### Run: `<run-name>`

- **Date**:
- **Command**:
  ```bash
  python -m src.eval --run-name <run-name> --set <what.changed>=<value>
  ```
- **Changed since last run**: (exactly one thing)
- **Hypothesis before running**: (write this first, do not skip it)
- **Result row**:
  ```
  | <run-name> | | | | | | | | |
  ```
- **What actually happened**:
- **Surprised me?** yes / no. If yes, what does it imply?
- **Goes in the paper?** which section:
- **Next run this suggests**:

---

### Run: `baseline_ungated`

- **Date**:
- **Command**:
  ```bash
  bash scripts/run_baseline.sh
  ```
- **Changed since last run**: first run, this is the reference point.
- **Hypothesis before running**: answer F1 will look acceptable and
  confidently-wrong will be high, because an ungated system has no way to
  tell the technician which answers to distrust. This is the gap the whole
  paper is about.
- **Result row**:
  ```
  | baseline_ungated | | | | | | | | |
  ```
- **What actually happened**:
- **Surprised me?**
- **Goes in the paper?** Results, Table 1, row 2.
- **Next run this suggests**: `congra_util`, same corpus and backbone, gate on.

---

## Error analysis tally

The paper promises 50 hand-coded gate failures. Keep the count here as you
go; it is much easier than doing all 50 in one sitting at the end.

| Failure category | Count | Example qid | Notes |
|---|---|---|---|
| Retrieval found the wrong asset | | | |
| Manual passage outdated or superseded | | | |
| Answer correct but uncited | | | |
| Answer correct, gate referred anyway (over-caution) | | | |
| Answer wrong, gate answered anyway (the dangerous one) | | | |
| Question underspecified / ambiguous | | | |
| Evidence genuinely absent, correctly referred | | | |
