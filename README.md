# Uncertainty-Aware LoRA Selection (`v2` & `v3`)

Research materials, notebooks, archived experiment outputs, module deliverables, and reference papers for comparing staged LoRA adapter-selection policies (`BACS`, `Staged v2 Bonferroni`, `Successive Halving`, `Random Subset`, and `Full Evaluation`) on `google/flan-t5-large` (FP16) across six BIG-Bench Hard (BBH) tasks.

**Authors:** Arkan Ramadhan Nugraha (`241524033`) & Ihsan Fauzi (`241524048`), Kelas `3B-D4` Teknik Informatika, JTK Politeknik Negeri Bandung.

---

## Repository Structure

```text
uncertainty-aware-lora-selection/
├── requirements.txt          # Pip dependencies + tested Colab T4 package versions
├── environment.yml           # Conda environment specification (Python 3.11)
├── v2/                       # Protocol v2 notebook & frozen output archive
│   ├── colab_experiment_v2.ipynb
│   └── results_v2-20261215T212648Z-1-001.zip
├── v3/                       # Protocol v3 executed notebook & frozen output archive
│   ├── colab_experiment_v3.ipynb
│   └── results_v3-20261216T063229Z-1-001.zip
├── docs/                     # Result analyses & final coursework outputs
│   ├── results-v2-analysis.md
│   ├── results-v3-analysis.md
│   ├── results-v3-reanalysis.json
│   ├── figures/              # 4 colorblind-safe publication figures (600 DPI PNG)
│   ├── modules/              # 15 standalone worksheet PDFs (Modul 1–15; Modul 15 = UAS)
│   └── final-bundle/         # Final consolidated report, Mini Proposal, Canvas, & Revision Log (.docx)
├── references/               # 17 reference PDFs organized by category (01_Primary .. 05_Additional_Web)
├── paper/                    # LaTeX manuscript sources & compiled PDF
└── friends/                  # Multi-algorithm reference notebook & outputs
```

---

## Environment Setup

Using `pip`:

```bash
pip install -r requirements.txt
```

Or using Conda:

```bash
conda env create -f environment.yml
conda activate uncertainty-aware-lora-selection
```

Pinned run configuration recorded in `v3` (`run_config.json`, signature `8aaf2580bbf314c0` on Google Colab Tesla T4): `torch==2.14.1+cu130`, `transformers==5.24.1`, `datasets==4.8.5`, `peft==0.22.0`, `huggingface-hub==1.33.0`, `nevergrad==1.0.12`, `cma==3.4.0`, `scipy==1.18.1`, `numpy==2.4.6`, `pandas==2.2.3`.

---

## v2 Reference Results

Run `ed3b757ab0bd7b32` (Colab Tesla T4, `google/flan-t5-large` commit `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`, BBH revision `982bb89fd79532a8ac676a61fc42eb1aeec63f99`). Means over 20 task-seed pairs (details in [`docs/results-v2-analysis.md`](docs/results-v2-analysis.md)):

| Policy | Selection evals | Total evals | Total time | Strict EM |
|---|---:|---:|---:|---:|
| Full Evaluation | 2,048.0 | 4,096.0 | 109.22 s | 42.81% |
| Uncertainty Staged | 1,514.8 | 3,562.8 | 114.22 s | 44.58% |
| Successive Halving | 640.0 | 2,688.0 | 84.62 s | 43.44% |
| Random Subset | 0.0 | 2,048.0 | 56.61 s | 41.56% |

`Uncertainty Staged` reduced selection evaluations relative to `Full`, but was 4.6% slower due to switching/optimizer overhead, motivating `v3`'s joint end-to-end cost accounting.

---

## v3 Main Benchmark Results

Run signature `8aaf2580bbf314c0` (Colab Tesla T4, 6 BBH tasks × 6 seeds = 36 paired experiments, 180 main rows; details in [`docs/results-v3-analysis.md`](docs/results-v3-analysis.md) and [`docs/results-v3-reanalysis.json`](docs/results-v3-reanalysis.json)):

| Policy | Total evals | Adaptation time | Strict EM | Top-8 elimination error |
|---|---:|---:|---:|---:|
| Full Evaluation | 2,656.0 | 44.35 s | 45.49% | 0.0000 |
| **BACS (v3)** | **1,476.4** | **36.19 s** | **47.71%** | **0.0347** |
| Successive Halving | 1,613.3 | 40.73 s | 46.81% | 0.0313 |
| Random Subset | 631.1 | 11.42 s | 44.86% | 0.8819 |
| Staged v2 (Bonferroni) | 2,096.9 | 65.90 s | 47.92% | 0.0000 |

- **Trade-off interpretation:** BACS reduced total evaluations by 44.4% and mean adaptation time by 18.41% vs `Full` (`-45.1%` vs `Staged v2`). However, `Random Subset` remains fastest (`11.42 s`, `0.8819` elimination error) and `Staged v2` has the highest raw mean Strict EM (`47.92%`, albeit `65.90 s` due to slower pruning/switching cost).
- **Cluster-level Holm inference (`N = 6` task means, `2^6 = 64` exact sign-flip permutations):**
  - **H1** (BACS time < `Full`): mean diff `-8.16 s`, 95% cluster bootstrap CI `[-14.48, -1.54] s`, exact task `p = 0.0625`, **Holm `p = 0.1250`** (**not supported** after Holm correction; BACS slowed by `+4.67 s` on short-prompt `boolean_expressions`).
  - **H2** (Strict EM non-inferiority vs `Full`, `δ = 5.0` pp): mean diff `+2.22` pp, 90% CI `[+0.69, +3.89]` pp (`> -5.0` pp), exact `p = 0.015625`, **Holm `p = 0.046875`** (**narrowly supported** at six-task scope).
  - **H3** (Elimination error BACS < `SH`): mean diff `+0.00347` (`0.0347` vs `0.0313`), 95% CI `[-0.02431, +0.02431]`, **Holm `p = 0.6875`** (**not supported**).

---

## Reproducibility, Privacy (PII), and Known Limitations

- **Compute & VRAM:** Peak allocated GPU memory reached `4,401.88 MB` (below the `8,192 MB` reporting threshold on a `14.56 GiB` Tesla T4; `4,096` forward-passes is an upper budget ceiling, not matched realized spend).
- **Provenance caveats:** `run_config.json` records `git_commit: null`; the task-selection pilot log JSON is absent from the reviewed archive; and the original preregistration template left date/signature fields blank. Adapter and dataset redistribution licenses should be re-verified before external weight/data publication.
- **Data Privacy (PII):** Both `lukaemon/bbh` (synthetic logic/temporal/movie reasoning) and `lorahub/flan_t5_large-*` contain no Personally Identifiable Information (PII) or human subjects, and selection requires no access to upstream adapter training data.
