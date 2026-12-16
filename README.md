# Uncertainty-Aware LoRA Selection — v2 results, v3 design

Research repository for a paired comparison of LoRA adapter-selection policies
on `google/flan-t5-large` and BIG-Bench Hard (BBH).

**Suggested GitHub repository name:** `uncertainty-aware-lora-selection`

## Status (2026-12-16)

| Artifact | Status |
|---|---|
| v1 T4 archive (`result.zip`, `drive-download-...zip`) | **Obsolete pilot**; produced by the old notebook (relaxed metric, 8 support examples, reused test sets, no raw predictions). Not final evidence. |
| v2 (`notebooks/colab_experiment.ipynb`) | **Complete and frozen.** Run signature `ed3b757ab0bd7b32`, 80 main rows + 40 baseline rows + 6 OFAT rows, verified from `results_v2-20261215T212648Z-1-001.zip`. |
| v2 analysis | `docs/results-v2-analysis.md` (verified numbers, hypothesis tests, limitations). |
| v3 (`notebooks/colab_experiment_v3.ipynb`) | **Implemented; GPU run pending.** BACS design in `docs/v3-design.md`; CPU pure-function and analysis/export smoke tests pass. |
| v3 results | None yet. Must be run on Colab T4 into a separate `results_v3/`. |

The RTX 5050 two-seed pilot numbers in `docs/research-portfolio.md` are prior
exploratory results supplied separately. They are not rerun or validated here.

## Verified v2 results (frozen)

Run `ed3b757ab0bd7b32`, Colab T4, `google/flan-t5-large` commit
`0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`, `lukaemon/bbh` revision
`982bb89fd79532a8ac676a61fc42eb1aeec63f99`. Means over 20 task-seed pairs:

| Policy | Selection evals | Total evals | Total time | Strict EM |
|---|---:|---:|---:|---:|
| Full Evaluation | 2,048 | 4,096 | 109.22 s | 42.81% |
| Uncertainty Staged (v2 proposal) | 1,514.8 | 3,562.8 | 114.22 s | 44.58% |
| Successive Halving | 640 | 2,688 | 84.62 s | 43.44% |
| Random Subset | 0 | 2,048 | 56.61 s | 41.56% |

Primary tests: H1 (time reduction) **not supported** (`p = 0.973`); H2 strict-EM
non-inferiority **supported** (Holm `p = 0.00045`) but superiority not
established (McNemar `p = 0.229`); H3 (elimination error) **supported**
(Holm `p = 0.0066`) but the v2 criterion was conservative. Full CMA optimization
accounted for 50% of total evaluations and 52% of total time. Staged saved 13.0%
of evaluations but was 4.6% **slower** than Full. These negative/mixed results
motivated v3. Full details and caveats are in `docs/results-v2-analysis.md`.

## v3: Budget-Aware Composition Selection (BACS)

v3 attacks **total adaptation cost** (selection + warm-start + CMA), not just
selection evaluation count. The pre-registered design is in
`docs/v3-design.md`; the executable notebook is
`notebooks/colab_experiment_v3.ipynb`.

Core changes:

- Bootstrap top-$k$ retention racing: keep candidate $i$ if
  $P(i \in \text{top-}k) \ge \tau$ (default $\tau = 0.05$), always keeping the
  mean top-$k$. Schedule `[8, 16, 32]`, 200 resamples, 75% selection cost guard.
- Joint cost accounting: baselines use the v2 fixed CMA budget (64 iterations);
  BACS may use the remaining budget but is capped at 64, so BACS total cost is
  bounded by Full. Warm-start evaluations and time are counted explicitly.
- CMA warm-start (uniform vs best one-hot support loss) and early stopping
  (patience 8, $\epsilon = 10^{-3}$).
- Pre-tokenized support and larger batches (`EVAL_BATCH_SIZE=32`,
  `TEST_BATCH_SIZE=16`, OOM fallback).
- 6 BBH tasks × 6 seeds (`42, 100, 2025, 777, 999, 1234`), 40 disjoint test
  items per seed (240 ≤ 250), randomized policy order per task-seed.
- Method ablation: full BACS, no warm-start, no early-stop, $\tau = 0.20$, and an
  exploratory iso-cost variant ($b_{\max}=128$); budget ablation
  $b \in \{8, 16, 32\}$.

Primary hypotheses (Holm, $\alpha = 0.05$): **H1** BACS total adaptation time <
Full; **H2** strict EM BACS non-inferior to Full ($\delta = 5$ points, 90% CI
lower bound > $-\delta$); **H3** elimination error BACS < Successive Halving.
H4–H6 are secondary/exploratory. Negative results will be reported as designed.

## Repository layout

```text
.
├── README.md
├── requirements-colab.txt
├── docs/
│   ├── research-audit.md
│   ├── research-portfolio.md
│   ├── results-v2-analysis.md
│   ├── v3-design.md
│   └── v3-preregistration.md
├── notebooks/
│   ├── colab_experiment.ipynb     # v2, frozen
│   ├── colab_experiment_v3.ipynb  # v3, run pending
│   └── v3_cells/                  # authoritative v3 cell sources
├── scripts/
│   ├── build_v3_notebook.py       # assemble v3 notebook from cell sources
│   ├── check_v3_pure.py           # CPU tests for BACS pure functions
│   ├── check_v3_analysis.py       # CPU smoke test of analysis/export cells
│   └── select_tasks_v3.py         # zero-shot pilot for 2 extra BBH tasks
├── result.zip                     # legacy v1 artifacts (not final)
└── .gitignore
```

## Run v2 (frozen reference)

Open `notebooks/colab_experiment.ipynb` on a Colab T4 runtime and run top to
bottom; artifacts go to `MyDrive/uncertainty-aware-lora-selection/results_v2`
(override with `LORA_RESULTS_DIR`). The frozen v2 results are already archived;
do not overwrite them when running v3.

## Run v3 (pending)

1. Open `notebooks/colab_experiment_v3.ipynb` on a **fresh** Colab T4 runtime.
   Restart the session after the setup cell installs packages.
2. Run `scripts/select_tasks_v3.py` on a GPU runtime to pilot all 27 BBH configs.
   A task is eligible only if it has at least 240 items (6 seeds × 40 disjoint
   test items); `penguins_in_a_table`, `snarks`, and `causal_judgement` are
   excluded by size. Record the two extra tasks in
   `docs/v3-preregistration.md` and set them in `BBH_TASKS_V3_EXTRA` **before**
   the main run; do not change them after seeing v3 results. To re-rank an
   existing pilot JSON without a GPU, use
   `python3 scripts/select_tasks_v3.py --rerank task_selection_pilot.json`.
3. Set `EXECUTION_MODE = 'PILOT_VERIFY'` first (2 tasks × 2 seeds: one v2 task
   plus one extra task, no ablations) to validate the pipeline and memory, then
   switch to `FULL_BENCHMARK` (6 × 6, including ablations).
4. Artifacts and checkpoints go to a separate
   `MyDrive/uncertainty-aware-lora-selection/results_v3` (override with
   `LORA_RESULTS_DIR`). The notebook checkpoints every row and rejects rows
   with a different `run_signature` or GPU name; rerunning skips completed rows.
5. Expect roughly 6–8 h of T4 time across sessions. Run the main block first,
   then the ablations.

## What v3 saves

- `main_experiment_v3.csv`, `summary_table_v3.csv`, `per_task_summary_v3.csv`
- `budget_ablation_v3.csv`, `method_ablation_v3.csv`
- `hypothesis_tests_v3.json`, `secondary_tests_v3.csv`
- `predictions_v3/` (raw per-item predictions), `traces_v3/` (optimizer traces,
  stage diagnostics, weights)
- `splits_v3.json`, `run_config.json`, `summary_v3.json`, candidate
  manifest/checksums, baseline checkpoint

Every main row records `sel_evals`, `warmstart_evals`, `opt_evals`,
`total_evals`, `budgeted_evals`, `selection_time_sec`, `warmstart_time_sec`,
`opt_time_sec`, `total_adapt_time_sec`, `cma_budget_allocated`,
`cma_budget_used`, `early_stop_step`, selected adapters, weights, and strict/
relaxed EM.

## Local CPU checks (no GPU)

```bash
python3 scripts/build_v3_notebook.py
python3 scripts/check_v3_pure.py
python3 scripts/check_v3_analysis.py
```

The authoritative v3 cell sources live in `notebooks/v3_cells/`; the build
script assembles the committed notebook from them. Edit the cell sources and
rebuild rather than editing the `.ipynb` JSON by hand.

## Literature and framing

The portfolio's original 10-paper literature matrix was checked against full
texts. Several bibliographic/model/dataset claims were corrected (e.g., BBH did
**not** evaluate FLAN-T5; Ponti et al. is EACL 2023, not ICLR; LoRA-Flow arXiv
ID is `2402.11455`; LoraRetriever uses Flan-v2, not Super-NI; Transformer² and
LoraHub do not perform candidate-library pruning in the way previously
described). Missing foundational PEFT, best-arm identification/racing, and
statistical-evaluation references were added. The closest recent work, LoRAuter
(Dhasade et al., 2026, arXiv:2601.21795 preprint), routes queries via task
representations, uses validation sets of up to 200 examples and Successive
Halving to find one best adapter per task, and fuses adapters in output space.
This study instead tests top-8 subset selection for CMA-ES composition under
16–32 support examples; its parameter-space composition (with cross terms) is a
documented limitation, not equivalent to LoRAuter's output-space fusion.

## Push to GitHub

```bash
git add .gitignore README.md requirements-colab.txt docs/ notebooks/ scripts/
git commit -m "Complete v2 analysis and add v3 BACS experiment"
git remote add origin https://github.com/<your-username>/uncertainty-aware-lora-selection.git
git push -u origin main
```

Replace `<your-username>` with your GitHub account. Before making the repository
public, confirm that every listed co-author is comfortable publishing their
names and student IDs in `docs/research-portfolio.md`. Do not redistribute
model/adapter weights or dataset copies unless their licenses permit it; see the
portfolio's licensing section.
