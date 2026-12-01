# Uncertainty-Aware Staged LoRA Selection

Research repository for a paired comparison of four adapter-selection policies on FLAN-T5 and BIG-Bench Hard (BBH).

**Suggested GitHub repository name:** `uncertainty-aware-lora-selection`

## Repository layout

```text
.
├── README.md
├── .gitignore
├── requirements-colab.txt
├── docs/
│   └── research-portfolio.md
└── notebooks/
    └── colab_experiment.ipynb
```

The notebook is the executable source of truth. The portfolio is the research plan and reported pilot context; it is not a substitute for result files from a fresh run.

## Run on Google Colab

1. Push this repository to GitHub.
2. In Colab, choose **File → Open notebook → GitHub**, find the repository, and open `notebooks/colab_experiment.ipynb`. Alternatively, clone the repository in a Colab cell and open the notebook.
3. Choose **Runtime → Change runtime type → T4 GPU**. Colab's displayed system RAM (for example, around 15 GB) and GPU VRAM are separate resources. The T4 has more than 8 GB of physical VRAM; this experiment applies and records an **8 GiB allocated-memory budget**, while logging the GPU's actual capacity separately.
4. Run cells from top to bottom. The setup cell installs dependencies, mounts Google Drive, and creates `MyDrive/uncertainty-aware-lora-selection/results` for durable results and checkpoints.
5. The default `EXECUTION_MODE` is `FULL_BENCHMARK`: four BBH tasks × five locked seeds (20 paired task-seed observations), four selection policies, then OFAT sensitivity runs. This can take several sessions. If you only want to validate that the pipeline starts, set it to `PILOT_VERIFY`; pilot output is exploratory, not confirmatory.
6. If Colab disconnects, reconnect to the same Google account and rerun the notebook from the top. Completed main-experiment policy rows are loaded from Drive and skipped. The incomplete policy currently in progress will run again.
7. Retrieve results from the Drive `results/` folder. The notebook writes a JSONL checkpoint after each completed policy, a CSV table, and a JSON run manifest. Do not commit result files unless you intentionally want to publish them; generated outputs are ignored by Git.

## What is measured

- Selection evaluation count and wall-clock adaptation time.
- Exact Match on the held-out BBH test partition.
- Top-8 elimination error against Full Evaluation.
- Peak allocated GPU memory.
- Paired hypothesis tests and bootstrap intervals, plus OFAT sensitivity results.

The notebook records dynamically discovered Hugging Face adapter repository IDs and Python package versions in `summary.json`. The Hugging Face model/dataset downloads and Colab GPU availability are external runtime requirements; first-run downloads are large and require internet access.

## Evidence and interpretation

The two-seed RTX 5050 numbers described in the portfolio were supplied as prior pilot results. This repository does not claim to have rerun or independently validated them. With only two paired observations, inferential conclusions are highly fragile and normality cannot be usefully assessed. Report the pilot descriptively, and base confirmatory conclusions on the completed benchmark outputs. A Colab T4 is a different device, so do not pool its timing measurements with RTX 5050 timing results.

The first run freezes discovered adapter IDs in a Drive manifest; the code still downloads model/adapter weights from Hugging Face and records package/runtime versions. For strict archival reproducibility, preserve the generated `summary.json`, candidate manifest, notebook, and CSV together, including hardware details.

## Push to GitHub

This folder is initialized as a Git repository on `main`. After creating an empty GitHub repository named `uncertainty-aware-lora-selection`, connect it and push:

```bash
git add .gitignore README.md requirements-colab.txt docs/ notebooks/
git commit -m "Prepare Colab research experiment"
git remote add origin https://github.com/<your-username>/uncertainty-aware-lora-selection.git
git push -u origin main
```

Replace `<your-username>` with your GitHub account. Before making the repository public, confirm that every listed co-author is comfortable publishing their names and student IDs in `docs/research-portfolio.md`.
