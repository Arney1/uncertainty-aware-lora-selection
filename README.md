# Uncertainty-Aware LoRA Selection — v2 and v3

Research materials for comparing LoRA adapter-selection policies on `google/flan-t5-large` and BIG-Bench Hard (BBH).

## Current status — 16 December 2026

| Artifact | Status |
|---|---|
| v1 T4 archive | Obsolete pilot; relaxed metric, reused test sets and no raw predictions. Not final evidence. |
| v2 | Complete and frozen; run `ed3b757ab0bd7b32`. Results and limitations: `docs/results-v2-analysis.md`. |
| v3 main benchmark | Run complete; signature `8aaf2580bbf314c0`, Tesla T4, 6 tasks × 6 seeds, 180 main rows. Original archive is in `v3-results/`. |
| v3 analysis | `docs/results-v3-analysis.md` and machine-readable `docs/results-v3-reanalysis.json`. Primary inference uses six task clusters, not 36 seed rows. |
| Portfolio | `docs/research-portfolio.md` covers Modules 01–14 and a clearly marked supplementary Module 15. |
| SINTA readiness | A useful course result and manuscript draft, but not yet ready to claim SINTA 2. See the v3 analysis and provenance gaps. |

## v2 reference results

Run `ed3b757ab0bd7b32`, Colab T4, `google/flan-t5-large` commit `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`, BBH revision `982bb89fd79532a8ac676a61fc42eb1aeec63f99`. Means over 20 task-seed pairs:

| Policy | Selection evals | Total evals | Total time | Strict EM |
|---|---:|---:|---:|---:|
| Full Evaluation | 2,048 | 4,096 | 109.22 s | 42.81% |
| Uncertainty Staged | 1,514.8 | 3,562.8 | 114.22 s | 44.58% |
| Successive Halving | 640 | 2,688 | 84.62 s | 43.44% |
| Random Subset | 0 | 2,048 | 56.61 s | 41.56% |

Staged saved selection evaluations but was 4.6% slower than Full. Optimizer work made up about half the Full time and motivated v3's joint cost accounting.

## v3 results at a glance

Means over 36 task-seed pairs:

| Policy | Total evals | Adaptation time | Strict EM | Top-8 elimination error |
|---|---:|---:|---:|---:|
| Full Evaluation | 2,656.0 | 44.35 s | 45.49% | 0.0000 |
| BACS | 1,476.4 | 36.19 s | 47.71% | 0.0347 |
| Successive Halving | 1,613.3 | 40.73 s | 46.81% | 0.0313 |
| Random Subset | 631.1 | 11.42 s | 44.86% | 0.8819 |
| Staged v2 | 2,096.9 | 65.90 s | 47.92% | 0.0000 |

BACS used 44.4% fewer total evaluations and was 18.4% faster than Full in this run. Cluster-aware reanalysis: H1 is not significant after Holm (`p = 0.125`); H2 non-inferiority is narrowly supported at six-task scope (`Holm p = 0.046875`, 90% CI raw `[+0.69, +3.89]` points); H3 is not supported (`Holm p = 0.6875`). Random Subset was fastest, while Staged v2 had the highest mean strict EM. Interpret this as a trade-off, not a universal ranking.

The original v3 export applied Holm to 36 seed-pair p-values even though seeds are nested within six tasks. `scripts/reanalyze_v3_clusters.py` re-reads the original ZIP, uses the six task means for exact sign-flip inference, and writes `docs/results-v3-reanalysis.json`. The ZIP itself is left unchanged. The notebook source at `notebooks/v3_cells/21.py` has also been corrected so future exports use task-level Holm tests.

## Reproducibility and remaining gaps

- Run signature: `8aaf2580bbf314c0`; GPU: Tesla T4; peak allocated VRAM maximum: 4,401.9 MB, below the 8,192 MB reporting threshold (not an enforced limit).
- Main configuration: FLAN-T5-large FP16; 64 LoRA candidates, `k=8`, 32 support items, 40 test items, 6 tasks × 6 seeds.
- The 4,096 forward-pass figure is a ceiling, not matched realized spending; CMA early-stopping means observed total costs differ by policy.
- One timing measurement per task-seed, six task clusters, one base model/GPU/adapter pool, and cross-seed support overlap limit inference.
- Run metadata records `git_commit: null`; the task-selection pilot JSON is absent from the reviewed archive; the preregistration template has blank date/signature fields. Do not describe the record as a fully verifiable time-stamped preregistration.
- Adapter and dataset licenses need rechecking before redistribution. Do not publish weights/data if their terms are unclear.

## Useful files

- `docs/research-portfolio.md` — full course portfolio and UAS checklist.
- `docs/results-v2-analysis.md` — v2 analysis.
- `docs/results-v3-analysis.md` — v3 results and corrected interpretation.
- `docs/results-v3-reanalysis.json` — machine-readable task-cluster reanalysis.
- `docs/v3-design.md` — method design and updated post-run assessment.
- `docs/v3-preregistration.md` — protocol record; incomplete signature/date fields are explicitly noted.
- `scripts/reanalyze_v3_clusters.py` — rerun corrected inference from the original v3 ZIP.
- `notebooks/v3_cells/` — authoritative v3 notebook cell sources.
- `scripts/check_v3_pure.py`, `scripts/check_v3_analysis.py` — CPU checks; they do not rerun the GPU experiment.

## Local checks

```bash
python scripts/build_v3_notebook.py
python scripts/check_v3_pure.py
python scripts/check_v3_analysis.py
python scripts/reanalyze_v3_clusters.py v3-results/uncertainty-aware-lora-selection-20261216T063229Z-1-001.zip
```

The checks use synthetic logs or archived outputs and do not constitute a fresh Colab/T4 experiment.
