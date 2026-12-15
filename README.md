# Uncertainty-Aware Staged LoRA Selection (v2 refactor)

Research repository for a paired comparison of four LoRA adapter-selection policies on `google/flan-t5-large` and BIG-Bench Hard (BBH).

**Suggested GitHub repository name:** `uncertainty-aware-lora-selection`

## Important status

- `notebooks/colab_experiment.ipynb` is the **v2 refactored experiment** and the executable source of truth.
- The archived `result.zip` (and `drive-download-20261201T074204Z-1-001.zip`) is a **legacy v1 T4 run**. It was produced by the older notebook that used a relaxed match metric, optimized composition weights on only 8 support examples, reused test sets across seeds, pooled 20 task-seed observations as independent, did not save raw predictions, and had checkpoint/provenance gaps. **Do not treat v1 numbers as final results for the v2 design.**
- The RTX 5050 two-seed pilot numbers in `docs/research-portfolio.md` are prior exploratory results supplied separately. They are not rerun or validated by this repository.
- Because the v2 design changes the metric, optimizer, splits, candidate sampling, baselines, and statistics, **the experiment must be rerun on Colab T4 before reporting confirmatory results.**

See `docs/research-audit.md` for the full audit, full-text literature verification, and the list of fixes.

## Repository layout

```text
.
├── README.md
├── requirements-colab.txt
├── docs/
│   ├── research-audit.md
│   └── research-portfolio.md
├── notebooks/
│   └── colab_experiment.ipynb     # v2 executable experiment
├── result.zip                     # legacy v1 T4 artifacts (not final)
└── .gitignore
```

## Run on Google Colab (v2)

1. Push this repository to GitHub, then open `notebooks/colab_experiment.ipynb` in Colab (File → Open notebook → GitHub), or clone and open it.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run cells from top to bottom. The setup cell installs dependencies (`transformers`, `datasets`, `peft`, `huggingface_hub`, `nevergrad`, `cma`, `pandas`, `scipy`, `matplotlib`, `psutil`), mounts Google Drive, and writes to:
   `MyDrive/uncertainty-aware-lora-selection/results_v2`
   Override with the `LORA_RESULTS_DIR` environment variable if needed.
4. Default `EXECUTION_MODE = FULL_BENCHMARK`: 4 BBH tasks × 5 seeds × 4 policies, then an exploratory OFAT sensitivity block (1 task × 2 seeds). The main block can require multiple Colab sessions; `PILOT_VERIFY` (1 task × 2 seeds) is available for a technical smoke test only.
5. If Colab disconnects, reconnect to the same Drive and rerun from the top. Completed main-policy rows and baselines are loaded from checkpoint and skipped; the incomplete row reruns. Checkpoints reject rows with a different `run_signature` or GPU name.

## What v2 measures and saves

- Selection evaluation count ($C_{\mathrm{eval}}$), selection time, CMA-ES optimization time, test-generation time, and total adaptation time (selection + optimization).
- **Strict EM** (primary) and **relaxed EM** (secondary) on the held-out BBH test fold, plus raw per-item predictions and correctness flags.
- Top-8 elimination error against Full Evaluation.
- Additional baselines: base model with zero adapter weights, best single adapter from Full support ranking, and uniform composition weights for every policy.
- Peak allocated VRAM separately for selection and optimization, reported against an 8 GiB reporting threshold (not enforced; T4 has ~14.56 GiB).
- Paired effect estimates with task-cluster bootstrap CIs, sign-flip randomization tests, Holm correction for three primary tests, per-task summaries, secondary pairwise comparisons, and item-level exact McNemar tests for strict EM.
- Provenance: `run_signature` (config + dataset fingerprint + candidate manifest hash), candidate revisions/checksums, split IDs, optimizer trace, selected adapters/weights, package versions, and model/dataset commit hashes where available.

## Artifacts

The notebook writes under `results_v2/`:

- `main_experiment_v2.csv`, `ofat_results_v2.csv`, `summary_table_v2.csv`, `per_task_summary_v2.csv`
- `hypothesis_tests_v2.json`, `secondary_tests_v2.csv`
- `predictions_v2/` (raw predictions per task/seed/policy/mode)
- `traces_v2/` (optimizer traces, stage diagnostics, weights)
- `splits_v2.json`, `run_config.json`, `summary_v2.json`, candidate manifest/checksums, baseline checkpoint

Generated outputs are not committed unless intentionally archived. Preserve the notebook commit, `summary_v2.json`, split manifest, candidate manifest, predictions, traces, and CSVs together for reproducibility.

## Literature and framing

The portfolio's original 10-paper literature matrix was checked against full texts. Several bibliographic/model/dataset claims were corrected (e.g., BBH did **not** evaluate FLAN-T5; Ponti et al. is EACL 2023, not ICLR; LoRA-Flow arXiv ID is `2402.11455`; LoraRetriever uses Flan-v2, not Super-NI; Transformer² and LoraHub do not perform candidate-library pruning in the way previously described). Missing foundational PEFT, best-arm identification/racing, and statistical-evaluation references were added to the portfolio.

## Push to GitHub

```bash
git add .gitignore README.md requirements-colab.txt docs/ notebooks/
git commit -m "Refactor experiment v2 after audit"
git remote add origin https://github.com/<your-username>/uncertainty-aware-lora-selection.git
git push -u origin main
```

Replace `<your-username>` with your GitHub account. Before making the repository public, confirm that every listed co-author is comfortable publishing their names and student IDs in `docs/research-portfolio.md`. Do not redistribute model/adapter weights or dataset copies unless their licenses permit it; see the portfolio's licensing section.
