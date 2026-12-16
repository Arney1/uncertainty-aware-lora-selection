# Budget-Aware LoRA Composition Selection

Research materials for the v3 benchmark comparing LoRA adapter-selection policies on `google/flan-t5-large` and BIG-Bench Hard (BBH).

## Current status — 16 December 2026

| Artifact | Status |
|---|---|
| Main benchmark | Completed on a Tesla T4; signature `8aaf2580bbf314c0`, six tasks × six seeds. The archive is in `v3-results/`. |
| Cluster-aware analysis | Primary inference uses six task clusters rather than treating 36 task–seed pairs as independent. See `docs/results-v3-analysis.md` and `docs/results-v3-reanalysis.json`. |
| Course portfolio | `docs/research-portfolio.md` contains Modules 01–14 and Module 15 (UAS). |
| Research paper | Draft source and compiled PDF are in `paper/`. |
| SINTA readiness | A course-ready portfolio and research draft, but not yet ready to claim SINTA 2 or submission readiness. See the limitations and provenance gaps below. |

## Benchmark results at a glance

Descriptive means over 36 task–seed pairs:

| Policy | Total evals | Adaptation time | Strict EM | Top-8 elimination error |
|---|---:|---:|---:|---:|
| Full Evaluation | 2,656.0 | 44.35 s | 45.49% | 0.0000 |
| BACS | 1,476.4 | 36.19 s | 47.71% | 0.0347 |
| Successive Halving | 1,613.3 | 40.73 s | 46.81% | 0.0313 |
| Random Subset | 631.1 | 11.42 s | 44.86% | 0.8819 |
| Staged confidence-bound | 2,096.9 | 65.90 s | 47.92% | 0.0000 |

BACS used 44.4% fewer reported total evaluation units and was 18.4% faster than Full on average in this run. These are descriptive differences, not by themselves confirmatory evidence. Task-cluster reanalysis does not support H1 (time reduction) after Holm correction (`p = 0.125`); H2 non-inferiority is narrowly supported for these six tasks (`Holm p = 0.046875`, 90% raw CI `[+0.69, +3.89]` points); H3 is not supported (`Holm p = 0.6875`). Random Subset was fastest; the Staged confidence-bound policy had the highest mean strict EM. Read the result as a limited cost–quality trade-off, not a universal ranking.

## Reproducibility and limitations

- Run signature: `8aaf2580bbf314c0`; GPU: Tesla T4; maximum allocated VRAM: 4,401.9 MB, below the 8,192 MB reporting threshold (not an enforced limit).
- Configuration: FLAN-T5-large FP16; 64 LoRA candidates, `k=8`, 32 support items, 40 test items, six tasks × six seeds.
- The 4,096 forward-pass figure is a ceiling, not matched realized spending; early stopping means observed total costs differ by policy.
- One timing measurement per task–seed, six task clusters, one base model/GPU/adapter pool, and cross-seed support overlap limit inference.
- Run metadata has `git_commit: null`; the task-selection pilot JSON is absent from the reviewed archive; the protocol template has blank date/signature fields. Do not describe the record as a fully verifiable timestamped preregistration.
- Adapter and dataset licenses need rechecking before redistribution. Do not publish weights/data if their terms are unclear.

## Useful files

- `docs/research-portfolio.md` — full course portfolio and UAS checklist.
- `docs/module-pdfs/` — one PDF per module.
- `docs/canvas/Research-Canvas-1-Halaman.pdf` — one-page research canvas.
- `docs/results-v3-analysis.md` — results and corrected interpretation.
- `docs/results-v3-reanalysis.json` — machine-readable task-cluster reanalysis.

- `docs/v3-preregistration.md` — protocol template; missing date/signature fields are explicitly noted.
- `paper/main.tex` and `paper/main.pdf` — LaTeX paper draft and compiled PDF.
- `scripts/reanalyze_v3_clusters.py` — rerun corrected inference from the original benchmark archive.
- `scripts/check_v3_pure.py`, `scripts/check_v3_analysis.py` — CPU checks; they do not rerun the GPU experiment.

## Local checks

```bash
python scripts/build_v3_notebook.py
python scripts/check_v3_pure.py
python scripts/check_v3_analysis.py
python scripts/reanalyze_v3_clusters.py v3-results/uncertainty-aware-lora-selection-20261216T063229Z-1-001.zip
```

The checks use synthetic logs or archived outputs and do not constitute a fresh Colab/T4 experiment.
