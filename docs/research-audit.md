# Research Audit — Uncertainty-Aware Staged LoRA Selection

**Audit date:** 2026-12-15  
**Scope:** `README.md`, `docs/research-portfolio.md`, `notebooks/colab_experiment.ipynb`, `requirements-colab.txt`, and the result archive (`result.zip` / `drive-download-20261201T074204Z-1-001.zip`).  
**Overall verdict:** The project is a reasonable course pilot/portfolio and contains a real full-benchmark run (80 main rows, 3 OFAT rows), but it is **not publishable as-is** and would likely be desk-rejected or require major revision at a SINTA 2 journal. The core idea and data are salvageable; several issues are fixable, but a few are fundamental validity/positioning issues that require rerunning or reanalysis.

---

## 1. What was done well

- Clear domain, research questions, variables, and a pre-written analysis plan in the portfolio.
- Paired design across four policies on identical task-seed splits.
- Disjoint support/test assertion and padding masking (`ignore_index=-100`).
- Real GPU experiment on 4 BBH tasks × 5 seeds × 4 policies = 80 rows, not just toy numbers.
- Checkpointing and a summary manifest (`summary.json`) with environment/package/GPU metadata.
- Explicit caveats about the RTX 5050 two-seed pilot and separation from T4 timing.
- Willingness to report negative/non-significant findings in the plan.

---

## 2. Critical issues (fix before any submission)

### 2.1 Code–paper mismatch in composition optimization
In `notebooks/colab_experiment.ipynb` cell 15:
- `opt_eval_subset = support_set[:min(8, len(support_set))]` means CMA/NGOpt optimization uses only the **first 8 support examples**, even though the design and formulas say it optimizes on all $N_s=32$ (or $N_s=16$ in OFAT). This changes the manipulated variable and weakens the claim that the full support set is used for adaptation.
- `CMA_ES_BUDGET = 25` evaluations for an 8-dimensional weight vector is very small. There is no convergence check, no restarts, and no validation split.
- `ng.optimizers.NGOpt` is a Nevergrad meta/portfolio optimizer, not necessarily CMA-ES at budget 25. The manuscript repeatedly calls it “CMA-ES”; record `optimizer.selected_optimizer` or use an explicit CMA-ES optimizer and report its settings.
- Code uses `l1_lambda * sum(abs(w))`, while LoraHub's code uses a mean-normalized L1 penalty (`sum(abs(w))/len(w)`) — check the intended formula and be consistent.
- There is no baseline for base model (no adapter), best single adapter, uniform average, or random weights. Without these, composition quality cannot be attributed to the selection policy.

### 2.2 Evaluation metric is not true Exact Match and raw predictions are missing
In cell 15 `evaluate_bbh_exact_match_gpu`:
```python
if p_clean == t_clean or (t_clean in p_clean and len(p_clean) <= len(t_clean) + 4):
```
This is a **relaxed containment accuracy**, not exact match. It can accept e.g. an answer containing the target as a substring. Standard BBH exact match requires normalization/equality rules. Generate and save raw predictions and per-item correctness; report the exact protocol and, if using relaxed matching, report it honestly as relaxed accuracy and compare with strict EM.

No raw predictions, per-sample losses, selected weights, or test outputs are included in `result.zip`. Therefore the reported EM, elimination error, and hypothesis tests cannot be independently checked.

### 2.3 Reproducibility / provenance gaps
- `result.zip` timestamps (Nov 30) precede the first notebook commit (Dec 1), and the notebook changed afterward (`torch_dtype` → `dtype`, pip/package changes, pandas pin). No code commit hash is stored with results.
- `summary.json` records package versions but not Hugging Face dataset/model/adapter **revision hashes**, notebook/code hash, seeds used for the optimizer, or per-run environment. Requirements are mostly unpinned ranges.
- Checkpoint resume only checks GPU name; it does not check code version, config ($M$, $N_s$, schedule), or dataset/adapter manifest hash. Resumed sessions could silently mix runs.
- No code/data availability statement or archival DOI/Zenodo link; git state has a deleted tracked archive (`drive-download-...zip`) and an untracked `result.zip`.
- The notebook’s own generated artifacts are not in the portfolio; the portfolio still says the full benchmark has not run.

### 2.4 Memory-budget claim is not actually tested
- T4 reported VRAM is ~14.56 GiB, not an 8 GiB device. The “8 GiB budget” is only a post-hoc `peak <= 8192 MB` check, not an enforced limit.
- Peak VRAM is measured after `reset_peak_memory_stats` placed **inside the optimization loop**, not consistently across selection + optimization. Selection-time peak is not what is reported.
- All rows report essentially constant VRAM (~1.99–2.00 GB), dominated by the frozen base model. The selection policy does not manage GPU memory; the 8 GB constraint is non-binding and provides no discrimination between methods. Reframe this as “runs within 8 GB” rather than a memory-efficiency contribution, or enforce/measure memory properly (and measure CPU RAM for the adapter bank too).

### 2.5 Statistical design treats dependent observations as independent
- 20 observations = 4 tasks × 5 seeds. They are **not 20 independent observations**:
  - seeds reuse the same finite 250-item task pool; support/test partitions overlap across seeds;
  - an item that is in the support set for one seed can be in the test set for another seed (not leakage within a run, but violates independence/generalization claims);
  - the random-subset baseline selects the **same 8 adapters for every task at a given seed** because `random.Random(seed)` is independent of task, and uses only one random draw per seed;
  - test items within a task-seed are also clustered (64 items per test set).
- Pooling all task-seed pairs into one paired t-test/Wilcoxon ignores repeated task/seed structure and task heterogeneity. Use a hierarchical/mixed-effects model or cluster bootstrap (cluster by task and/or seed; item-level paired tests for EM), report per-task results/CIs, and avoid treating 20 task-seed pairs as 20 independent draws.
- H1 tests staged vs Full Evaluation. This is almost guaranteed to be significant because staged evaluates a subset; it does **not** establish the proposed method's value over Successive Halving or Random Subset (both faster, and Random Subset has higher mean EM).
- H2's `hypothesis_tests.json` reports `mean_diff = 2.078125`, which is the **shifted** difference (raw EM diff + 0.078125 plus the 2.0 margin). Report the raw difference and the margin explicitly. The non-inferiority test uses Wilcoxon signed-rank on shifted differences with `zero_method="zsplit"`; this is unconventional, and a 2.0 percentage-point margin is smaller than one test item ($1/64 = 1.5625$ points) and much smaller than the interval width. If retained, use a proper paired non-inferiority analysis (item-level paired bootstrap/McNemar or a justified hierarchical model) and justify the margin clinically/substantively.
- Discreteness/zero-inflation: EM differences are multiples of 1.5625 points and many differences are exactly zero (16/20 for staggered vs full). Shapiro-Wilk → Wilcoxon switching on n=20 is fragile and method-selection post hoc.
- Three primary hypotheses have no multiplicity strategy; report an explicit primary endpoint or corrections (H3's nominal p=0.0297 does not survive Bonferroni, though it survives Holm).
- Timing is measured once per policy/task-seed, without repeated timing trials, warm-up, or randomized order (Full runs first, then SH, Random, Proposed in the selection block). Report medians/IQR over repeated trials and isolate selection, optimization, and test-generation time.

### 2.6 Baselines and result interpretation
The actual T4 results (`summary_table.csv`) are:

| Policy | Eval count (ratio) | Total time (saving vs full) | Top-8 elimination error | Test EM (%) |
|---|---:|---:|---:|---:|
| Full Evaluation | 2048 (100%) | 95.62 (0%) | 0.000 | 39.84 |
| Uncertainty Staged | 688.6 (33.6%) | 49.38 (48.4%) | 0.04375 | 39.92 |
| Successive Halving | 640 (31.25%) | 46.84 (51.0%) | 0.100 | 40.78 |
| Random Subset | 0 (0%) | 12.29 (87.2%) | 0.8875 | 41.17 |

Key reading:
- The method saves time/evaluation vs Full, but it is **slower than Successive Halving** overall (49.38s vs 46.84s; per-task staged is faster on reasoning/date but much slower on logical deduction) and has only a small nominal elimination-error advantage over SH (0.04375 vs 0.100; raw diff −0.05625, nominal Wilcoxon p=0.0297, many ties and heterogeneity). It does not improve test EM over SH (39.92 vs 40.78; paired diff −0.86 points, p≈0.285).
- **Random Subset has the highest mean test EM (41.17%)**, higher than Full (39.84%) and Staged (39.92%); it wins or ties on 12/20 task-seed pairs vs Full, and is dramatically faster. This is a major negative result against the premise that individual-adapter loss ranking selects better compositions.
- Elimination error is defined against Full's top-8 by individual adapter loss. If Full's top-8 is not composition-optimal (and random outperforming it suggests it may not be), this metric measures agreement with a questionable reference, not composition quality. There is no oracle/composition-level selection baseline.
- OFAT results are from only one task and one seed (three points; no replication). They are descriptive case studies only; RQ2 cannot support general claims about effects of $M$ and $N_s$.
- Candidate library is the first 64 alphabetical `lorahub/flan_t5_large-*` repos out of ~196; OFAT $M=32$ is the first 32 of those. This is not a representative or task-relevant candidate sample, and alphabetical ordering creates systematic composition bias. Report/justify candidate sampling and test robustness across candidate pools.

### 2.7 Statistical/empirical claims that are overstated
- Portfolio line ~297 says the 2,048-evaluation measurement (80.84s on RTX 5050) is “sangat konkret dan bebas asumsi”; it is a single pilot device/task measurement and is not reproduced in the repository.
- Line ~300 says leakage has been “dimitigasi sepenuhnya”; cross-seed reuse and support/test overlap across seeds mean independence/generalization are not fully guaranteed.
- The claim of “methodological gap: no one has used paired bounds” is too strong without a systematic literature search; statistical racing, sequential halving with confidence intervals, LUCB/best-arm identification, Hyperband/ASHA/BOHB, and statistical early stopping are directly relevant and should be compared/cited.
- The portfolio still presents RTX 5050 pilot tables as the main empirical results while the T4 full benchmark exists only in a zip; this is inconsistent, and the new T4 results should replace/supplement the pilot with clear exploratory vs confirmatory labels.

### 2.8 Notebook/artifact defects
- Broken image reference in the portfolio: `./assets/flowchart_desain_eksperimen.png` does not exist in the repository.
- License claims conflict: one section asserts Apache-2.0/MIT, another says licenses need verification. Verify actual model/adapter/dataset licenses and state them accurately.
- Result artifacts are despite `.gitignore`/README policy partially committed/renamed; clean up artifact policy (release raw artifacts in an archival repository or keep out of Git consistently).
- Summary `candidate_repositories` has 64 IDs and matches the manifest, but there is no checksum/revision for those adapters or the dataset.
- `opt_time_sec` is ~12s for every policy; `total_time_sec` excludes test-set generation (fine if stated, but define total adaptation time precisely). The `selection_time_sec` for Full Evaluation includes adapter injection overhead; fair to all policies only if all include comparable setup.
- `select_uncertainty_staged` applies a t-based lower confidence bound per candidate/stage with `alpha_sel=0.10` and no multiple-comparison correction across candidates/stages, assumes approximately normal paired loss differences (losses are bounded/skewed; $n=4$ at first stage), and uses a moving benchmark (current rank-$k$ candidate) rather than a fixed reference. No sensitivity analysis for `alpha_sel`, schedule, or bound construction is reported. There is no theoretical guarantee of false-elimination control or accuracy preservation.

---

## 3. Publication target assessment

**As-is:** No. A SINTA 2 journal (or any reputable peer-reviewed venue) would likely desk-reject or demand major revision because:
1. paper claims and code disagree (support set size, optimizer, metric);
2. results are not independently verifiable (no raw predictions/logs/code hash; results predate committed code);
3. key conclusions are not supported/are undermined by the missing comparisons (Random Subset higher EM and much faster; Staged slower than SH);
4. statistical analysis ignores hierarchical/overlapping data structure;
5. novelty is incremental relative to statistical racing/confidence-bound elimination and is not positioned against that literature.

**Can it become SINTA 2 after revision?** Plausibly yes, if reframed as a careful, honest empirical/methodological study and rerun with fixes. It needs a corrected implementation, full artifact release, stronger baselines, hierarchical/item-level statistics, more representative candidate/task coverage, and a focused contribution. SINTA 2 is realistic as a stretch target after substantial work; SINTA 3/4 or a local/national conference/workshop is a more realistic first submission while fixing the science.

**Should you aim higher (SINTA 1 / Scopus Q1 / ACL)?** Not with the current scope and findings. Higher-tier venues would require a genuinely new methodological contribution (e.g., composition-aware uncertainty selection with calibrated guarantees, theoretical/empirical analysis of why individual loss ranking fails, multiple base models and adapter libraries, large-scale reproducible benchmark) and stronger results. Do not aim higher until the P0/P1 issues are resolved; a well-executed negative/empirical paper is more publishable than an overstated positive one.

---

## 4. Prioritized action plan

**P0 — integrity and reproducibility**
1. Freeze notebook/code; record commit hash, exact environment (lockfile or container), HF model/dataset/adapter revisions, seeds, and raw artifacts (predictions, per-sample losses, selected sets, weights, timings, logs) with checksums.
2. Fix composition optimization to use the intended support set (or explicitly redefine it), use a justified optimizer/budget, and verify `NGOpt`/CMA-ES behavior. Save optimizer traces.
3. Fix EM to standard BBH exact match (plus optional relaxed metric reported separately); save predictions and per-item correctness.
4. Fix memory/timing measurement: reset peak before each policy/stage, measure selection+optimization+test separately, record reserved memory and CPU RAM; do not call T4 an 8 GB device.
5. Integrate the T4 results into the portfolio/manuscript; label pilot as exploratory; fix broken flowchart, licensing, and artifact policy.

**P1 — design and statistics**
6. Add baselines: base model, best single adapter, uniform average, composition with validation/tuning; compare against SH, random (multiple draws, task-specific seeds), racing/CI-based methods.
7. Rerun with independent/repeated splits (or nested CV) that do not reuse test items across seeds; use multiple tasks (and ideally another base model/adapter library); sample candidate adapters non-alphabetically and justify.
8. Replace pooled 20-row tests with hierarchical/mixed-effects or cluster-bootstrap analyses; add item-level paired EM analysis; report per-task/per-seed effects, CIs, effect sizes, multiplicity, and a pre-specified primary endpoint. Correctly report H2 raw diff + CI vs margin.
9. Add ablations: alpha_sel, schedule, bound type (t vs bootstrap/nonparametric), multiple-testing correction, candidate pool size, support size, and optimizer budget.
10. Reframe conclusions around the actual finding: staged selection trades some speed vs SH for lower top-8 mismatch, but does not beat SH/random on test EM; test whether individual loss ranking predicts composition quality at all.

**P2 — positioning and manuscript**
11. Expand literature review (~30–50 refs) including statistical racing, LUCB/best-arm identification, Hyperband/ASHA/BOHB, sequential testing, LoRA composition/merging, and benchmark methodology; verify every quoted number and citation. Remove absolute “first/no one has...” claims unless supported by a systematic search.
12. Add proper tables (per task, CIs, raw results), discussion of negative findings, limitations, ethics/licensing, data/code availability, author contributions, and a reproducibility appendix.
13. Consider targeting a SINTA 3/4 journal or national conference/workshop first; submit to SINTA 2 only after the rerun and rewrite, and check a specific journal’s scope and accreditation rather than treating SINTA as a generic label.

---

## 5. Portfolio-specific audit (`docs/research-portfolio.md`)

Yes — the full 482-line portfolio was read and audited, including Modules 01–14, the mini-proposal, references, and defense slides. Specific line-reference findings:

| Location | Issue |
|---|---|
| L34–36, L42–43, L92–93, L318 | Pilot/design numbers and literature claims are stated strongly; verify the exact Transformer² and LoraHub numbers against the papers and label the 2,048-evaluation/80.84s figure as a single RTX 5050 pilot, not a general measurement. |
| L47–54, L114–124, L137–141, L150–157 | Planned design says optimization uses all $N_s$ support examples and CMA-ES; actual notebook uses only the first 8 support examples and `NGOpt` budget 25. The portfolio does not disclose this deviation. |
| L119 | Eval ratio formula counts only screening forward passes; composition optimization evaluations (~25 × 8 per policy) and test generation are excluded from $C_{\text{eval}}$, so cost ratios are not total compute ratios. |
| L128–146 | Random Subset is defined as one random draw; notebook derives it from the seed without task-specific RNG, so it is identical across all four tasks for a given seed. OFAT has only 1 task × 1 seed; the portfolio presents RQ2 as if replicated. |
| L150–158 | H1 tests only vs Full (trivial cost advantage); no hypothesis tests proposed vs SH or Random Subset. H2 margin 2.0 points is smaller than one test item (1/64 = 1.5625 points); H3 has no multiplicity correction; pooled 20 task-seed pairs ignore repeated-measures/cross-seed overlap. |
| L163 | Broken image path `./assets/flowchart_desain_eksperimen.png` — the `docs/assets/` directory does not exist. Mermaid diagram remains, but the referenced figure is missing. |
| L212–224 | Sampling says 64 adapters taken deterministically but does not justify alphabetical first-64 selection or representative candidate sampling; 154 unused items per seed are described as excluded “agar ukuran batch evaluasi seragam,” which is not a clear scientific exclusion criterion. Cross-seed reuse of the same 250 items is not discussed. |
| L226–238 | “Mitigasi leakage” and “bebas asumsi” overclaims; `assert` only checks within-seed disjointness. Calibration section refers to RTX 5050 although the confirmatory run is T4; timing/VRAM measurement method does not match actual notebook placement of `reset_peak_memory_stats`. |
| L242–248 | Analysis plan does not match implementation: pooled paired tests vs hierarchical/cluster analysis, Wilcoxon selection after Shapiro, no item-level EM tests, no per-task CIs, no multiplicity plan, no H2 shift clarification. |
| L252–266 | Ethical/reproducibility section claims Apache-2.0/MIT compliance while L282 says licenses still need verification; fix with actual verified license metadata and data/code availability statement. |
| L270–286 | Research Canvas is well structured for the course, but status/expected-result entries are stale relative to the completed T4 artifacts; expected values (L283) must not be confused with results; reproduction caveat at L282/285 is appropriate but incomplete (no code hash/adapter/dataset revisions). |
| L290–300 | Peer-review log contains overclaims: “sangat konkret dan bebas asumsi” (L297), “paired t-test” only (L298), novelty claim without systematic search (L299), “leakage sudah dimitigasi sepenuhnya” (L300). |
| L315–319 | Background states “Berdasarkan pengukuran aktual ... 80,84 detik” without immediate pilot/N=2 caveat; the caveat appears only later at L392. Pilot is not reproducible from the repo. |
| L320–358 | RQ/objective and conceptual formulation are coherent, but L354–358 promises optimization over all support examples and repeated “CMA-ES” naming; actual notebook contradicts both. |
| L362–391 | Methodology and analysis plan need updating to the actual notebook and actual T4 results; current version says full T4 run is still planned (L392) despite `result.zip` containing it. |
| L391–425 | Pilot Tables 3.1–3.2 are the only numerical results in the document even though a full T4 benchmark exists; T4 results are not integrated. Pilot H1 p=0.0346 with N=2 is appropriately caveated later, but should not be a headline result. |
| L429–440 | Only 10 references; lacks statistical racing/confidence-bound selection, LUCB/best-arm identification, Hyperband/ASHA/BOHB, statistical early stopping, and recent LoRA composition/merging literature. Reference details should be verified (e.g., L436 lacks URL/pages; L78 title differs from L438 reference title). |
| L444–482 | Defense slides still describe the full T4 run as planned and report only pilot numbers; update with actual T4 results and the negative/mixed findings. |

## 6. Bottom line

You did a real experiment and the core question is interesting, but the current package mixes a solid course-level pipeline with publication-level gaps: the code does not fully match the claimed method, the “Exact Match” metric is relaxed, results are not raw-auditable, memory/timing measurements are weak, the statistics treat dependent observations as independent, and the actual results point to a negative/complex finding (Random Subset is fastest and has the highest mean EM; Staged is only modestly better than SH on top-8 mismatch and slower). Treat this as a strong pilot/seed, fix the P0/P1 items, reframe honestly, and then decide whether SINTA 2 is worth the extra benchmark scope.

---

## 7. Full-text verification of the 10 cited papers

All ten cited works were checked against their full arXiv texts (not abstracts/snippets), and bibliographic details were checked against ACL Anthology, PMLR, and OpenAlex where available.

### 7.1 Paper-by-paper findings

| Paper | Verified as correct | Errors / overstatements in the portfolio |
|---|---|---|
| **LoraHub** (Huang et al., COLM 2024, arXiv:2307.13269) | FLAN-T5-large; 27 BBH task splits; exact match; 5-shot; CMA-ES via Nevergrad over 20 LoRA candidates; Table 7 loss-based pre-filter: average 34.7 → 35.4 and *Reasoning about Colored Objects* 40.0 → 33.3. | Main pipeline prunes candidates **randomly** (Sec. 3.3); loss-based pre-filtering is an Appendix E robustness experiment, not the default method. The paper reports EM and discusses efficiency via inference tokens, ~5 GB memory, and <1 minute on an A100; it does **not** provide a controlled adaptation-wall-clock evaluation. Portfolio’s “metrik EM dan waktu adaptasi” and the framing of loss-based filtering as the main candidate-selection procedure are misleading. |
| **Transformer²** (Sun, Cetin & Tang, ICLR 2025, arXiv:2501.06252) | SVF expert vectors trained with RL; layer-wise gates/expert mixing; Llama3-8B-Instruct, Mistral-7B-Instruct-v0.3, Llama3-70B-Instruct; training tasks GSM8K, MBPP-Pro, ARC-Easy; unseen tasks MATH, Humaneval, ARC-Challenge; ARC-Challenge Llama3-8B 80.63, CEM 10-shot 82.61, CEM-light 82.08; CEM-light = 3-shot/10 generations, 3% of samples, ~11 min. | There is **no library of 64 adapter candidates and no candidate pruning/elimination** in Transformer². CEM optimizes mixing coefficients of SVF expert vectors; CEM-light reduces the number of few-shot prompts/generations, not a static subset of evaluation examples used to eliminate candidates. Framing CEM-light as “static sub-sampling with risk of wrong candidate elimination” mischaracterizes the method. Model/task description is also incomplete (omits Llama3-70B and lists training tasks as if all were target tasks). |
| **LoraRetriever** (Zhao et al., Findings of ACL 2024, arXiv:2402.09997, pp. 4447–4462) | Llama-2-7B/13B; sentence-embedding retriever (Instructor-xl instruction-tuned on 40% of tasks); Selection/Mixture/Fusion over top-k retrieved LoRAs (k=3); OOD setting masks the correct LoRA; no target-task support-loss evaluation. | Trains 48 LoRAs on a subset of **Flan-v2** covering **NLU and NLG** across 10 task clusters; there is **no Super-NI** benchmark. Metrics: Rouge-1/2/L for Struct-to-Text, BLEU for Translation, exact match for NLU. Portfolio says “benchmark NLU dari Super-NI dan FLAN” and “Rouge-L dan Exact Match” — wrong dataset and incomplete metrics. Table title omits “for Mixed Tasks in the Wild”. |
| **Ostapenko et al.** (ICML 2024, PMLR 235, arXiv:2405.11157) | Model-based clustering (MBC) of LoRA parameters; Arrow zero-shot routing using SVD-derived adapter directions; Phi-2 and Mistral-7B; 256 Flan-v2 tasks to build the library; zero-shot evaluation on 10 held-out tasks including BBH; supervised routing on 12 held-out SNI tasks. | Description is too vague: zero-shot evaluation uses 10 held-out tasks beyond BBH (common-sense reasoning, NLI, QA, etc.) with mean accuracy, while the supervised SNI experiments use Rouge-L. Portfolio’s “benchmark penalaran BBH dan multi-task; metrik akurasi rata-rata” should be made precise. |
| **LoRA-Flow** (Wang et al., ACL 2024 long, pp. 12871–12882, **arXiv:2402.11455**) | Dynamic layer-wise fusion gates producing token/step-specific weights; 200 training examples; six tasks: Zh/Ru/Es math and Zh/Ru/Es code; combines a target-language chat LoRA with an English task LoRA; Llama-2-7b default and Llama-2-13b subset; MGSM accuracy and multilingual HumanEval pass@1. Author list in the portfolio actually matches the paper. | Table title omits “for Large Language Models”; both table and reference give wrong arXiv ID **2402.13908** instead of **2402.11455**. Metrics are accuracy and pass@1, **not Rouge**. |
| **AdapterSoup** (Chronopoulou et al., **Findings of EACL 2023**, pp. 2054–2063, arXiv:2302.07027) | Weight-space averaging of domain LoRA adapters; selection by sentence similarity (up to 5 adapters) or text clustering (best); GPT-2; 21 training domains; 10 novel evaluation domains; perplexity; uniform soup of all adapters performs worse due to negative interference; inference cost same as one adapter. | Portfolio cites main EACL proceedings instead of **Findings of EACL 2023**; title shortened; “top-k via clustering” is imprecise (clustering selects via validation-text cluster mapping). Also not strictly zero-shot: it uses a small amount of **unlabeled held-out text from the novel domain** for adapter selection (though no task loss/labels). |
| **TIES-Merging** (Yadav et al., NeurIPS 2023, vol. 36, arXiv:2306.01708) | Trim / Elect Sign / Disjoint Merge; T5-base and T5-large; ViT-B/32 and ViT-L/14; +3.6% on T5-large with validation set (full fine-tuning, over 7 NLP tasks, vs strongest baseline); method/gap description is fair. | “7–8 tugas NLP” is wrong: T5 NLP experiments use **7 tasks** (QASC, WikiQA, QuaRTz, PAWS, Story Cloze, Winogrande, WSC); the **8 tasks are vision** (ViT). Separately, PEFT experiments use (IA)³ on T0-3B across 11 NLP tasks. The +3.6% claim needs the “with validation, full fine-tuning, over 7 tasks” context. |
| **Ponti et al.** (EACL 2023 main, pp. 687–702, arXiv:2202.13914) | Jointly learns a task–skill allocation matrix and LoRA skill parameters, with an Indian Buffet Process prior and Gumbel-sigmoid relaxation; requires joint training / gradient-based adaptation rather than cheap screening of an existing adapter pool. | **Venue and title are wrong**: published at **EACL 2023** as “Combining Parameter-efficient Modules for Task-level Generalisation” (pp. 687–702), not ICLR 2023; “Combining Modular Skills in Multitask Learning” is the arXiv title and “Polytropon” is the codebase name. Method is a **continuous relaxation trained end-to-end**, not clearly “variational inference” as phrased. Model/data wrong: **BART Large** on **CrossFit** (160 NLP tasks; 120 seen, 20 held-out evaluation) plus **BabyAI** (8 levels), with 7 task-specific metrics — not “T5 / FLAN-T5”. |
| **BBH** (Suzgun et al., Findings of ACL 2023, pp. 13003–13051, arXiv:2210.09261) | 23 tasks (27 subtasks); 3-shot answer-only vs CoT prompting; PaLM (8B/62B/540B), InstructGPT, and Codex; accuracy/EM and rank classification; gap description is fair. | **FLAN-T5 is not evaluated in the BBH paper**; there is no FLAN-T5-large baseline. The three model families are PaLM, InstructGPT, and Codex. Portfolio’s claim that BBH evaluates PaLM, Codex, “dan FLAN-T5” is false. Table title is also shortened (full title includes “and Whether Chain-of-Thought Can Solve Them”). |
| **Jamieson & Talwalkar** (AISTATS 2016, PMLR 51:240–248, arXiv:1502.07943) | Citation details correct; formulates non-stochastic best-arm identification and analyzes Successive Halving for hyperparameter optimization; the algorithm is deterministic and does not use statistical confidence bounds; the paper explicitly argues fixed-confidence statistical-bound methods are ill-suited to the non-stochastic setting. | Attribution is imprecise: Successive Halving was originally proposed by **Karnin, Koren & Somekh (2013)**; Jamieson & Talwalkar adopt and analyze it in the non-stochastic setting. The portfolio’s SH baseline (fixed support schedule 4→8→16→32, stop at k=8) is a simplified variant, not canonical budget-halving SH. |

### 7.2 Key bibliographic corrections

- **Ponti et al.**: EACL 2023 main, pp. 687–702, title “Combining Parameter-efficient Modules for Task-level Generalisation” (not ICLR 2023 / “Combining Modular Skills in Multitask Learning”).
- **AdapterSoup**: Findings of EACL 2023, pp. 2054–2063 (not main EACL proceedings).
- **LoRA-Flow**: arXiv:2402.11455 (not 2402.13908); full title includes “for Large Language Models”.
- **LoraRetriever**: full title includes “for Mixed Tasks in the Wild”; Findings of ACL 2024, pp. 4447–4462.
- **BBH**: full title includes “and Whether Chain-of-Thought Can Solve Them”; remove the nonexistent FLAN-T5 baseline claim.

### 7.3 Important missing literature

1. **Foundations of PEFT / the base model**: Hu et al. (2022) LoRA; Houlsby et al. (2019) adapters; Pfeiffer et al. (2021) AdapterFusion; Pfeiffer et al. (2020) MAD-X; Chung et al. (2022) FLAN-T5 / instruction tuning; Longpre et al. (2023) Flan Collection (relevant to Flan-v2); Wei et al. (2022) FLAN.
2. **Best-arm identification, racing, and successive halving**: Karnin et al. (2013) origin of Successive Halving; Jamieson et al. (2014) lil’UCB; Kalyanakrishnan et al. (2012) LUCB/PAC subset selection; Even-Dar et al. (2006) action elimination; Li et al. (2018) Hyperband; Li et al. (2020) ASHA; Falkner et al. (2018) BOHB. Also anytime-valid confidence sequences / sequential testing (e.g., Howard et al. 2021; Johari et al. 2017) for optional stopping and adaptive evaluation.
3. **Statistical evaluation methodology**: Dror et al. (2018) significance testing in NLP; Dietterich (1998) approximate statistical tests; Bouthillier et al. (2021) variance in ML benchmarks (seeds/splits), plus multiplicity and hierarchical/cluster analysis.
4. **LoRA merging/composition and multi-adapter serving**: Ilharco et al. (2023) Task Arithmetic; Yu et al. (2024) DARE; Prabhakar et al. (2024) LoRA Soups; recent model-merging surveys; and multi-LoRA serving systems such as S-LoRA / Punica if wall-clock evaluation of many adapters is part of the claim.

These references directly affect the novelty claim: uncertainty-aware sequential elimination with paired confidence bounds is a well-studied bandit/racing idea, and LoraHub/Transformer² are not doing the same candidate-library screening that the portfolio attributes to them. The literature review needs a rewrite, not just added citations.

### 7.4 Post-audit addition: LoRAuter (arXiv:2601.21795, Jan 2026)

- **Citation verified:** Dhasade, A., Kermarrec, A.-M., Pavlovic, I., Petrescu, D., Pires, R., Randl, M., & de Vos, M. (2026). *Effective LoRA Adapter Routing using Task Representations* (LoRAuter). arXiv:2601.21795v2, submitted 29 Jan 2026, revised 30 Jan 2026. No peer-reviewed venue or journal reference is listed in the arXiv API as of this audit; cite it as a preprint, not as a peer-reviewed paper.
- **Why relevant:** This is the closest recent work combining LoRA selection and composition at scale. It is training-free routing at the *task* level: task representations average sentence embeddings of a small set of validation queries; a task-to-adapter mapping is built by evaluating every adapter on each task's validation set (up to 200 examples/task), optionally using Successive Halving (SH) to find the best adapter per task; queries retrieve top-$K$ tasks by cosine similarity and top-$K$ adapters are fused in **output space**, $h' = Wx + \sum_i w_i B_i A_i x$.
- **Verified empirical claims:** 48 Flan-v2 tasks with 50 held-out test samples per task, LLaMA-2-7B/13B, 48 curated adapters and a pool of public Hugging Face adapters reported as 1,567 in the main text (§4.2) and 1,615 in the Table 15 caption (an internal inconsistency to avoid quoting one number as definitive); baselines LoraHub, LoraRetriever, Arrow, SpectR; normalized performance against oracle. SH is compared with uniform evaluation at fixed compute budget over 100 runs and reduces evaluation cost by more than 2× to reach near-peak performance (Sections 4.5 and B.5). The paper explicitly notes output-space composition outperforms parameter-space composition for poorly aligned adapters (citing Stoica et al., 2025).
- **Why it does not replace or invalidate the study, but must be cited and contrasted:** LoRAuter performs routing across tasks and selects one best adapter per task using relatively large validation sets and task embeddings; it does not compare controlled selection policies for a top-8 subset under 16–32 support examples, does not use paired confidence-bound elimination, and does not evaluate FLAN-T5-large/BBH or CMA-ES composition weights on support. Its SH result makes clear that SH itself is established prior art and that our SH baseline is appropriate, not a strawman. Its output-space fusion is also direct evidence for the residual limitation that this study's parameter-space weighted composition (weights applied separately to `lora_A` and `lora_B`, creating cross terms) is not equivalent to summing per-adapter function deltas.
- **Portfolio changes:** added to the literature matrix as a preprint, to the search queries, weaknesses/gap/novelty distinctions, canvas rows, proposal Sections 1.1/2.1–2.3/3.5, slide 4–7 notes, and reference list.

---

---

## 8. Refactor log (v2, 2026-12-15)

The refactor implemented the P0/P1 items that can be fixed in code and documents; it does **not** manufacture new results. The v2 notebook must be rerun on a fresh Colab T4 runtime, writing to a new `results_v2/` directory.

### 8.1 Changed in `notebooks/colab_experiment.ipynb`

- **Metrics:** primary metric is now strict Exact Match (lowercase, whitespace cleanup, trailing-period removal); relaxed containment match is reported only as a secondary metric. Raw per-item predictions and strict/relaxed correctness flags are saved in `predictions_v2/`.
- **Composition optimization:** uses explicit Nevergrad `ng.optimizers.CMA` with budget 64 on **all** $N_s$ support examples (not the first 8), bounds $[-1.5, 1.5]$, and LoraHub-style normalized L1 penalty `0.05 * mean(|w|)`. Optimizer metadata, class, objective, and per-step trace are saved in `traces_v2/`.
- **Data splits:** test folds are disjoint across the 5 seeds (48 items/seed; 240 unique items/task out of 250). Within each run support (32) is drawn from items outside that seed's test fold and asserted disjoint. Cross-seed overlap between support and other seeds' test folds is explicitly documented as a limitation, not claimed absent.
- **Candidate library:** deterministic random sample of 64 `lorahub/flan_t5_large-*` repositories seeded by `ADAPTER_SAMPLING_SEED` (instead of first-64 alphabetical), with manifest recording available count, selected IDs, Hugging Face revisions, and weight-file SHA-256 checksums. Downloads use the pinned revisions. Base model and dataset revisions are recorded and used for loading; dataset content fingerprint is hashed.
- **Random Subset:** RNG now depends on `(task, seed)` via SHA-256-derived deterministic seed, rather than reusing the same draw across tasks at a fixed seed.
- **Proposed method:** paired lower confidence bound relative to the current rank-$k$ candidate with per-stage Bonferroni correction over comparisons against that benchmark; stage diagnostics record $m$, effective alpha, $t$ critical value, and eliminations. Top-$k$ is always retained.
- **Baselines:** added base model with zero adapter weights, best single adapter from Full Evaluation support ranking, and uniform-weight composition for every policy, in addition to Full, SH, Random, and Staged.
- **Statistics:** replaced pooled t-test/Wilcoxon/Shapiro-driven selection with paired effects on `(task, seed)`, task-cluster bootstrap 95%/90% CIs, exact/Monte-Carlo sign-flip randomization tests, Holm correction for three primary hypotheses, per-task summaries, secondary pairwise comparisons, and item-level exact McNemar tests for strict EM. H2 reports raw EM difference, margin $\delta=5.0$ points, and 90% cluster-bootstrap lower bound rather than a shifted difference. Outputs are saved as `hypothesis_tests_v2.json` and `secondary_tests_v2.csv`.
- **Timing and memory:** selection, CMA optimization, and test generation times are recorded separately; total adaptation time is selection + optimization. Peak allocated VRAM is reset and measured separately for selection and optimization. The 8 GiB figure is documented as a reporting threshold, not T4's physical capacity and not enforced.
- **Provenance/checkpointing:** `run_signature` is computed from config (including package versions, dataset fingerprint/revision, candidate manifest hash, task/seed set, budgets, L1), and checkpoints reject mismatched signature or GPU name. `run_config.json`, `summary_v2.json`, split manifest, candidate manifest, predictions, traces, and CSVs form the v2 artifact set.

### 8.2 Changed in portfolio / README / dependencies

- `docs/research-portfolio.md` now reflects the v2 design (all support optimized, explicit CMA budget 64, normalized L1, strict/relaxed EM, 48-item disjoint test folds, candidate sampling, Bonferroni, cluster/sign-flip/Holm analysis, $\delta=5.0$), corrects the bibliographic/literature errors found in Section 7, expands references with foundational PEFT/LoRA, BAI/racing, and statistical-evaluation works, removes the broken flowchart image, and corrects licensing statements (Apache-2.0 metadata for FLAN-T5; unclear/undeclared licenses for `lorahub` adapters and `lukaemon/bbh`).
- Legacy v1 `result.zip` results are explicitly marked obsolete/exploratory rather than omitted or presented as v2; the RTX 5050 two-seed pilot remains labeled exploratory. Overclaims such as “bebas asumsi”, “leakage dimitigasi sepenuhnya”, and absolute novelty claims were removed/qualified.
- `README.md` describes the v2 method, artifacts, rerun instructions, and legacy artifact status. `requirements-colab.txt` adds `cma>=3.4,<4`. After the main refactor, LoRAuter (arXiv:2601.21795, 2026 preprint) was verified and integrated as the closest related work (literature matrix, gap/novelty, proposal, slides, references, and the notebook's composition caveat).

### 8.3 What still requires a rerun / residual limitations

- **Rerun required (historical):** at the time of the v2 refactor, no v2 GPU results existed. `result.zip` is v1 and cannot be used as final v2 evidence. That rerun has since been completed and frozen (Section 9); this environment still has no GPU, so v2 verification is artifact-based and v3 remains CPU-tested only.
- **Residual design limitations:** only 4 tasks and 5 seeds; task-cluster bootstrap has just 4 clusters and low power; cross-seed support/test overlap remains; OFAT is 1 task × 2 seeds exploratory; single base model and one candidate library; elimination error measures agreement with Full top-8, not composition-oracle quality; parameter-space weighted combination of both LoRA A and B matrices introduces cross terms and is not the same as summing per-adapter function-space updates, whereas LoRAuter (2026 preprint) explicitly uses output-space fusion and cites evidence that parameter-space merging can be hindered by poor adapter alignment; no sensitivity analysis over selection alpha/schedule/bound type; timing is one run per task-seed in fixed policy order without repeated-trial medians or randomized order; no theoretical false-elimination guarantee under normal-approximation assumptions at $n=4$; adapter/dataset licenses remain to be verified before publishing derived artifacts.
- **Publication implication (updated 2026-12-16):** the v2 rerun is complete, but its primary efficiency hypothesis failed (Staged was slower than Full). SINTA 2 now depends on the v3 BACS run and its Pareto result; if v3 does not dominate, the honest fallback is a benchmark/negative-result paper or SINTA 3/4.

---

## 9. v2 completion and v3 implementation (2026-12-16)

### 9.1 v2 artifact verification

- Archive `results_v2-20261215T212648Z-1-001.zip` was extracted and checked: **80 main rows** (4 tasks × 5 seeds × 4 policies), **40 baseline rows** (base and best-single), and **6 OFAT rows**. The frozen run signature is `ed3b757ab0bd7b32`.
- Provenance: Colab T4, `google/flan-t5-large` commit `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`, `lukaemon/bbh` revision `982bb89fd79532a8ac676a61fc42eb1aeec63f99`. `git_commit` is `null` in the v2 artifact and is recorded as a reproducibility gap.
- Verified means over 20 task-seed pairs: Full 109.22 s / 4,096 evals / strict EM 42.81%; Staged 114.22 s / 3,562.8 / 44.58%; SH 84.62 s / 2,688 / 43.44%; Random 56.61 s / 2,048 / 41.56%. Baselines: base 29.38%, best single 40.21%, uniform composition 36.67% (Full/Staged), 36.35% (SH), 30.21% (Random).
- Hypothesis tests: H1 time **not supported** (`p = 0.973`); H2 non-inferiority **supported** (Holm `p = 0.00045`) but superiority not (McNemar `p = 0.229`); H3 elimination error **supported** (Holm `p = 0.0066`) but the Bonferroni criterion was conservative. Full analysis in `docs/results-v2-analysis.md`.
- Cost decomposition: CMA optimization accounts for 2,048 evaluations, i.e. 50% of Full total evaluations and 52% of Full total time. Staged saves 13.0% of evaluations but is 4.6% slower. This is the empirical basis for v3.

### 9.2 v3 implementation

- New notebook `notebooks/colab_experiment_v3.ipynb` (25 cells), separate from the frozen v2 notebook, writing to `results_v3/` with a distinct `run_signature` and checkpoint.
- BACS: bootstrap top-$k$ retention (`tau = 0.05`, 200 resamples, schedule `[8,16,32]`, 75% selection cost guard), CMA warm-start (uniform vs best one-hot), early stopping (patience 8, `epsilon = 1e-3`), and explicit cost accounting for selection, warm-start, and optimization.
- Pre-tokenized support, `EVAL_BATCH_SIZE=32` with OOM fallback, `TEST_BATCH_SIZE=16`, randomized policy order per task-seed, and checkpointing per row.
- Scope: 6 BBH tasks × 6 seeds (`42, 100, 2025, 777, 999, 1234`), 40 disjoint test items/seed. The four v2 tasks are fixed; two extra tasks must be chosen by the zero-shot pilot (`scripts/select_tasks_v3.py`) over all 27 BBH configs and pre-registered before the main run.
- Primary hypotheses (Holm, `alpha = 0.05`): H1 BACS total time < Full; H2 strict EM non-inferiority (`delta = 5` points); H3 elimination error < SH. H4-H6 are secondary/exploratory.
- Local verification (no GPU at design time): notebook JSON and AST parse all code cells; `scripts/check_v3_pure.py` passes bootstrap top-$k$, survivor, budget-allocation, warm-start, and Pareto checks; `scripts/check_v3_analysis.py` runs the analysis/summary/export cells on synthetic logs. The GPU run was subsequently completed; see Section 10.

### 9.3 v3 residual risks

- Six tasks still give only six task clusters; task-level sign-flip tests are discrete and low-power. Seed-level inference is conditional on these data. The original export applied Holm to seed-pair p-values; this was corrected after the run in Section 10.
- Baselines use the fixed v2 CMA budget (64 iterations); BACS may use the remaining budget but is capped at 64. This bounds BACS total cost by Full but means the experiment tests cost reduction, not iso-cost accuracy at an identical spend.
- Early stopping trades optimization spend for potential accuracy loss; the method ablation (no warm-start, no early-stop, `tau = 0.20`, and an iso-cost `b_max = 128` variant) is exploratory and not multiplicity-corrected.
- Parameter-space composition of `lora_A` and `lora_B` includes cross terms and is not equivalent to LoRAuter's output-space fusion; output-space fusion remains an optional ablation.
- Timing is single-run per task-seed; the design calls for repeated timing on a subset, which is not yet implemented.
- The run includes the two documented extra tasks (`web_of_lies`, `movie_recommendation`), but the pilot JSON is absent from the reviewed archive and the preregistration's timestamp/signature fields are blank. The selection chronology is therefore not fully verifiable.

### 9.4 Publication implication

v2 supplies a defensible negative/mixed result about selection-only efficiency. v3 now shows a promising descriptive cost–EM trade-off, but cluster-aware reanalysis does not support H1 or H3 after Holm; H2 is narrowly supported at the six-task scope. This is a basis for a cautious benchmark manuscript, not evidence that SINTA 2 readiness is established. See Section 10 and `docs/results-v3-analysis.md`.

---

## 10. v3 run audit and cluster-aware correction (2026-12-16)

### 10.1 Artifact verification

- The supplied ZIP contains 180 main rows (5 policies × 6 tasks × 6 seeds), 72 baseline rows, 72 budget-ablation rows, and 30 method-ablation rows. Run signature: `8aaf2580bbf314c0`; GPU: Tesla T4. The archive also contains split/configuration files, prediction JSONL, and summary exports.
- Main-policy means from `summary_table_v3.csv`: Full 2,656.0 total evaluations / 44.35 s / 45.49% strict EM; BACS 1,476.4 / 36.19 s / 47.71%; SH 1,613.3 / 40.73 s / 46.81%; Random 631.1 / 11.42 s / 44.86%; Staged v2 2,096.9 / 65.90 s / 47.92%.
- These are realized costs under a 4,096-evaluation ceiling, not equal realized spending. CMA early stopping produces different observed costs.

### 10.2 Statistical issue and correction

The v3 analysis cell computed both sign-flip tests on 36 task-seed differences and exact tests on six task means, but the exported primary Holm family used the 36 seed-pair p-values. Because seeds are nested within tasks, this risks pseudoreplication. The design itself names task clustering and only has six tasks. I therefore retain the seed-pair values as sensitivity output and use the six task means for primary reanalysis.

The corrected exact task-level tests and Holm results are: H1 time `p=0.0625`, Holm `p=0.125` (not supported); H2 non-inferiority `p=0.015625`, Holm `p=0.046875`, 90% cluster-bootstrap raw CI `[+0.69, +3.89]` points (narrowly supported on these six tasks); H3 elimination error `p=0.6875`, Holm `p=0.6875` (not supported; BACS mean error is slightly higher than SH). Reanalysis is reproducible with `scripts/reanalyze_v3_clusters.py` and is recorded in `docs/results-v3-reanalysis.json`.

The source cell `notebooks/v3_cells/21.py` and generated notebook were updated so future analysis exports Holm based on task means. The supplied run archive is intentionally unchanged. `scripts/check_v3_analysis.py` exercises the analysis/export code with synthetic logs; it does not recreate the actual experiment.

### 10.3 Remaining publication gaps

- Only six task clusters, one model/base adapter library, one GPU, and one timing measurement per task-seed; no repeated timing medians or independent hardware replication.
- The expected hierarchical bootstrap was not found in the executed analysis. Report only the cluster bootstrap actually computed.
- `git_commit` is null; the task-selection pilot JSON is absent from the archive; preregistration date/signature fields are blank. Do not claim a fully time-stamped preregistration.
- The Literature search's per-database retrieval counts and reference-manager export are not retained; peer-review identity/log is not verified. Complete these before journal submission rather than backfill invented details.
- Licenses of the adapter repositories and dataset need rechecking before redistribution.
