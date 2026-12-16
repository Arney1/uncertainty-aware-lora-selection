RUN_CONFIG = {
    'run_version': RUN_VERSION,
    'base_model_id': BASE_MODEL_ID,
    'base_model_commit': BASE_MODEL_COMMIT,
    'precision': str(PRECISION_DTYPE),
    'tasks': ACTIVE_TASKS,
    'seeds': ACTIVE_SEEDS,
    'M': M_CANDIDATES_MAIN,
    'k': K_COMPOSE,
    'Ns': N_SUPPORT_MAIN,
    'Ntest': N_TEST_EVAL,
    'staged_schedule_32': STAGED_SCHEDULE_32,
    'sh_schedule': SH_SCHEDULE,
    'bacs_schedule': BACS_SCHEDULE,
    'alpha_stat': ALPHA_STAT,
    'confidence_alpha': CONFIDENCE_ALPHA,
    'selection_multiplicity': SELECTION_MULTIPLICITY,
    'non_inferiority_delta': NON_INFERIORITY_DELTA,
    'cma_es_budget_full': CMA_ES_BUDGET,
    'cma_b_min': CMA_B_MIN,
    'cma_b_max': CMA_B_MAX,
    'cma_patience': CMA_PATIENCE,
    'cma_epsilon': CMA_EPSILON,
    'l1_reg_lambda': L1_REG_LAMBDA,
    'bacs_tau': BACS_TAU,
    'bacs_bootstrap': BACS_BOOTSTRAP,
    'bacs_sel_cost_guard': BACS_SEL_COST_GUARD,
    'total_budget_forward_passes': TOTAL_BUDGET_FORWARD_PASSES,
    'eval_batch_size': EVAL_BATCH_SIZE,
    'test_batch_size': TEST_BATCH_SIZE,
    'max_new_tokens': MAX_NEW_TOKENS,
    'adapter_sampling_seed': ADAPTER_SAMPLING_SEED,
    'dataset_fingerprint': DATASET_FINGERPRINT,
    'dataset_revision': BBH_DATASET_REVISION,
    'candidate_manifest_hash': CANDIDATE_MANIFEST_HASH,
    'packages': PACKAGE_VERSIONS,
    'torch_version': torch.__version__,
    'git_commit': GIT_COMMIT,
}
RUN_SIGNATURE = hashlib.sha256(
    json.dumps(RUN_CONFIG, sort_keys=True, ensure_ascii=False).encode('utf-8')
).hexdigest()[:16]
(OUTPUT_DIR / 'run_config.json').write_text(
    json.dumps(
        {'run_signature': RUN_SIGNATURE, 'run_config': RUN_CONFIG},
        ensure_ascii=False,
        indent=2,
    ),
    encoding='utf-8',
)
print(f'RUN_SIGNATURE: {RUN_SIGNATURE}')

CHECKPOINT_PATH = OUTPUT_DIR / f'main_experiment_{EXECUTION_MODE.lower()}_{RUN_SIGNATURE}.jsonl'
TRACES_DIR = OUTPUT_DIR / 'traces_v3'
PREDICTIONS_DIR = OUTPUT_DIR / 'predictions_v3'
TRACES_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
BASELINE_PATH = OUTPUT_DIR / f'baselines_v3_{RUN_SIGNATURE}.jsonl'

MAIN_EXPERIMENT_LOGS: List[Dict[str, Any]] = []
if CHECKPOINT_PATH.exists():
    with CHECKPOINT_PATH.open('r', encoding='utf-8') as f:
        MAIN_EXPERIMENT_LOGS = [json.loads(line) for line in f if line.strip()]
    for row in MAIN_EXPERIMENT_LOGS:
        if row.get('run_signature') != RUN_SIGNATURE:
            raise RuntimeError('Checkpoint memakai run_signature berbeda; gunakan folder results baru.')
        if row.get('gpu_name') != GPU_NAME:
            raise RuntimeError('Checkpoint memakai GPU berbeda; jangan campur timing lintas GPU.')
completed_keys = {
    (r['task'], int(r['seed']), r['policy']) for r in MAIN_EXPERIMENT_LOGS
}
print(f'Checkpoint ditemukan: {len(MAIN_EXPERIMENT_LOGS)} hasil selesai dipertahankan.')

BASELINE_LOGS: List[Dict[str, Any]] = []
if BASELINE_PATH.exists():
    with BASELINE_PATH.open('r', encoding='utf-8') as f:
        BASELINE_LOGS = [json.loads(line) for line in f if line.strip()]
    for row in BASELINE_LOGS:
        if row.get('run_signature') != RUN_SIGNATURE:
            raise RuntimeError('Checkpoint baseline memakai run_signature berbeda.')
baseline_keys = {(r['task'], int(r['seed']), r['baseline_type']) for r in BASELINE_LOGS}


def save_main_checkpoint() -> None:
    temp_path = CHECKPOINT_PATH.with_suffix('.jsonl.tmp')
    with temp_path.open('w', encoding='utf-8') as f:
        for row in MAIN_EXPERIMENT_LOGS:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp_path.replace(CHECKPOINT_PATH)


def save_baseline_checkpoint() -> None:
    temp_path = BASELINE_PATH.with_suffix('.jsonl.tmp')
    with temp_path.open('w', encoding='utf-8') as f:
        for row in BASELINE_LOGS:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp_path.replace(BASELINE_PATH)


def run_selection_with_peak(selection_fn):
    reset_peak_vram()
    torch.cuda.synchronize(DEVICE)
    result = selection_fn()
    torch.cuda.synchronize(DEVICE)
    result['peak_vram_selection_mb'] = cuda_peak_vram_mb()
    return result


def prepare_warm_start(
    selected: Sequence[int],
    support_tokens: Dict[str, torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray, float, float, float, int]:
    '''Hitung loss support untuk uniform dan satu kandidat one-hot; pilih titik awal.

    Untuk kebijakan berperingkat (Full/SH/BACS/Staged), posisi 0 adalah kandidat
    terbaik menurut support. Untuk Random Subset, posisi 0 hanya satu adapter
    acak karena tidak ada informasi peringkat. Waktu dan evaluasi warm-start
    dihitung sebagai biaya optimasi agar total biaya tidak under-count.
    '''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    k = len(selected)
    w_uniform = np.full(k, 1.0 / k, dtype=np.float64)
    uniform_loss = compute_support_loss_for_weights(
        PEFT_MODEL, ADAPTER_WEIGHT_BANK, selected, w_uniform, support_tokens,
    )
    w_single = np.zeros(k, dtype=np.float64)
    w_single[0] = 1.0
    single_loss = compute_support_loss_for_weights(
        PEFT_MODEL, ADAPTER_WEIGHT_BANK, selected, w_single, support_tokens,
    )
    w0 = pick_warm_start_weights(k, 0, uniform_loss, single_loss)
    torch.cuda.synchronize(DEVICE)
    warm_time = time.perf_counter() - t_start
    warm_evals = 2 * int(support_tokens['input_ids'].shape[0])
    return w0, w_uniform, uniform_loss, single_loss, warm_time, warm_evals


def ensure_baselines(
    task_name: str,
    seed: int,
    test_set: List[Dict[str, str]],
    full_selected: Sequence[int],
) -> None:
    '''Mengukur baseline tanpa adapter dan single adapter terbaik Full pada support.'''
    if not EVALUATE_BASE_AND_BEST_SINGLE:
        return
    k = len(full_selected)

    base_key = (task_name, int(seed), 'base_no_adapter')
    if base_key not in baseline_keys:
        inject_composed_adapters(PEFT_MODEL, full_selected, np.zeros(k), ADAPTER_WEIGHT_BANK)
        pred_path = PREDICTIONS_DIR / f'{safe_slug(task_name)}__seed{seed}__base_no_adapter.jsonl'
        meta = {
            'task': task_name, 'seed': seed, 'baseline_type': 'base_no_adapter',
            'composition_mode': 'zero_weights', 'selected_adapters': list(full_selected),
        }
        metrics, gen_time = evaluate_and_save(
            PEFT_MODEL, TOKENIZER, test_set, meta, pred_path
        )
        BASELINE_LOGS.append({
            'task': task_name, 'seed': seed, 'baseline_type': 'base_no_adapter',
            'adapter_id': None, 'strict_em': metrics['strict_em'],
            'relaxed_em': metrics['relaxed_em'], 'n_test': metrics['n_test'],
            'test_generation_time_sec': gen_time,
            'prediction_file': str(pred_path.relative_to(OUTPUT_DIR)),
            'gpu_name': GPU_NAME, 'run_signature': RUN_SIGNATURE,
        })
        baseline_keys.add(base_key)
        save_baseline_checkpoint()

    best_key = (task_name, int(seed), 'best_single_full_support')
    if best_key not in baseline_keys:
        adapter_id = int(full_selected[0])
        inject_single_adapter(PEFT_MODEL, adapter_id, ADAPTER_WEIGHT_BANK)
        pred_path = PREDICTIONS_DIR / f'{safe_slug(task_name)}__seed{seed}__best_single.jsonl'
        meta = {
            'task': task_name, 'seed': seed, 'baseline_type': 'best_single_full_support',
            'composition_mode': 'single_adapter', 'selected_adapters': [adapter_id],
        }
        metrics, gen_time = evaluate_and_save(
            PEFT_MODEL, TOKENIZER, test_set, meta, pred_path
        )
        BASELINE_LOGS.append({
            'task': task_name, 'seed': seed, 'baseline_type': 'best_single_full_support',
            'adapter_id': adapter_id, 'strict_em': metrics['strict_em'],
            'relaxed_em': metrics['relaxed_em'], 'n_test': metrics['n_test'],
            'test_generation_time_sec': gen_time,
            'prediction_file': str(pred_path.relative_to(OUTPUT_DIR)),
            'gpu_name': GPU_NAME, 'run_signature': RUN_SIGNATURE,
        })
        baseline_keys.add(best_key)
        save_baseline_checkpoint()


# Warm-up GPU sekali sebelum pengukuran utama (tidak dicatat sebagai hasil).
set_all_seeds(LOCKED_SEEDS[0])
_warm_task = ACTIVE_TASKS[0]
_warm_support, _ = SPLIT_DATA[_warm_task][ACTIVE_SEEDS[0]]
_warm_tokens = tokenize_samples(TOKENIZER, _warm_support)
inject_single_adapter(PEFT_MODEL, 0, ADAPTER_WEIGHT_BANK)
_ = compute_losses_from_tokens(PEFT_MODEL, _warm_tokens, 0, min(EVAL_BATCH_SIZE, len(_warm_support)))
torch.cuda.synchronize(DEVICE)
print('Warm-up GPU selesai.')

print('=' * 95)
print(
    f'MEMULAI EKSPERIMEN UTAMA v3 (M={M_CANDIDATES_MAIN}, k={K_COMPOSE}, '
    f'Ns={N_SUPPORT_MAIN}, Ntest={N_TEST_EVAL}, budget={TOTAL_BUDGET_FORWARD_PASSES})'
)
print('=' * 95)

candidate_pool_main = list(range(M_CANDIDATES_MAIN))
full_budget_evals = M_CANDIDATES_MAIN * N_SUPPORT_MAIN
# Referensi total = seleksi Full + warm-start (2 x Ns) + CMA 64 iterasi.
reference_total_evals = (
    full_budget_evals + 2 * N_SUPPORT_MAIN + CMA_ES_BUDGET * N_SUPPORT_MAIN
)
POLICY_BASE_ORDER = [
    'Full Evaluation',
    'BACS (Usulan v3)',
    'Successive Halving',
    'Random Subset',
    'Staged v2 (Bonferroni)',
]

for task_name in ACTIVE_TASKS:
    for seed in ACTIVE_SEEDS:
        set_all_seeds(seed)
        support_set, test_set = SPLIT_DATA[task_name][seed]
        support_tokens = tokenize_samples(TOKENIZER, support_set)
        print(f'\n>>> Tugas BBH: {task_name} | Random Seed: {seed}')

        # Urutan kebijakan diacak per (task, seed) untuk mengurangi bias urutan.
        order_rng = random.Random(stable_seed(RUN_VERSION, 'policy_order', task_name, seed))
        policy_order = list(POLICY_BASE_ORDER)
        order_rng.shuffle(policy_order)
        print(f'    Urutan kebijakan: {policy_order}')

        # Referensi Full selalu dihitung lebih dulu untuk elimination error.
        full_saved = next(
            (
                r for r in MAIN_EXPERIMENT_LOGS
                if r['task'] == task_name and int(r['seed']) == int(seed)
                and r['policy'] == 'Full Evaluation'
            ),
            None,
        )
        if full_saved is not None:
            res_full_ref = {
                'policy': 'Full Evaluation',
                'selected': full_saved['selected_adapters'],
                'eval_count': full_saved['eval_count'],
                'selection_time_sec': full_saved['selection_time_sec'],
                'stage_survivors': full_saved['stage_survivors'],
                'peak_vram_selection_mb': full_saved['peak_vram_selection_mb'],
                'candidate_mean_losses': full_saved.get('candidate_mean_losses'),
            }
        else:
            res_full_ref = run_selection_with_peak(
                lambda: select_full_evaluation(
                    PEFT_MODEL, ADAPTER_WEIGHT_BANK,
                    support_tokens, candidate_pool_main,
                )
            )
        s_full_ref = res_full_ref['selected']

        for policy_name in policy_order:
            result_key = (task_name, int(seed), policy_name)
            if result_key in completed_keys:
                print(f'  [{policy_name:<27}] sudah ada di checkpoint; dilewati.')
                continue

            if policy_name == 'Full Evaluation':
                p_run = res_full_ref
            elif policy_name == 'BACS (Usulan v3)':
                p_run = run_selection_with_peak(
                    lambda: select_bacs(
                        PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens,
                        candidate_pool_main, BACS_SCHEDULE,
                        total_budget=TOTAL_BUDGET_FORWARD_PASSES,
                        seed=stable_seed(RUN_VERSION, task_name, seed, 'bacs'),
                    )
                )
            elif policy_name == 'Successive Halving':
                p_run = run_selection_with_peak(
                    lambda: select_successive_halving(
                        PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens,
                        candidate_pool_main, SH_SCHEDULE,
                    )
                )
            elif policy_name == 'Random Subset':
                p_run = run_selection_with_peak(
                    lambda: select_random_subset(
                        candidate_pool_main, task_name, seed
                    )
                )
            elif policy_name == 'Staged v2 (Bonferroni)':
                p_run = run_selection_with_peak(
                    lambda: select_uncertainty_staged(
                        PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens,
                        candidate_pool_main, STAGED_SCHEDULE_32,
                    )
                )
            else:
                raise ValueError(policy_name)

            selected = list(p_run['selected'])

            # Titik awal CMA: uniform vs one-hot terbaik pada support.
            reset_peak_vram()
            (
                w0, w_uniform, uniform_support_loss, single_support_loss,
                warmstart_time, warmstart_evals,
            ) = prepare_warm_start(selected, support_tokens)

            # Baseline memakai anggaran CMA tetap 64 (protokol v2). BACS boleh
            # memakai sisa anggaran, tetapi tidak melebihi 64, sehingga total
            # biaya BACS tidak pernah lebih besar dari Full.
            if policy_name == 'BACS (Usulan v3)':
                cma_budget = allocate_cma_budget(
                    TOTAL_BUDGET_FORWARD_PASSES,
                    p_run['eval_count'],
                    N_SUPPORT_MAIN,
                    CMA_B_MIN,
                    CMA_B_MAX,
                )
            else:
                cma_budget = int(CMA_ES_BUDGET)

            (
                w_opt, best_obj, best_ce, opt_time, opt_meta, opt_trace
            ) = optimize_composition_cma_gpu(
                PEFT_MODEL, ADAPTER_WEIGHT_BANK,
                selected, support_tokens,
                budget=cma_budget,
                seed=stable_seed(RUN_VERSION, task_name, seed, policy_name),
                init_weights=w0,
                early_stop=True,
            )
            peak_vram_opt_mb = cuda_peak_vram_mb()

            trace_path = TRACES_DIR / (
                f'{safe_slug(task_name)}__seed{seed}__{safe_slug(policy_name)}.json'
            )
            trace_path.write_text(
                json.dumps(
                    {
                        'task': task_name, 'seed': seed, 'policy': policy_name,
                        'selected_adapters': selected,
                        'stage_survivors': p_run.get('stage_survivors'),
                        'stage_diagnostics': p_run.get('stage_diagnostics'),
                        'optimizer_meta': opt_meta,
                        'trace': opt_trace,
                        'best_weights': w_opt.tolist(),
                        'best_objective': best_obj,
                        'best_ce_loss': best_ce,
                        'warm_start': {
                            'uniform_support_loss': uniform_support_loss,
                            'single_support_loss': single_support_loss,
                            'init_weights': w0.tolist(),
                            'warmstart_time_sec': warmstart_time,
                            'warmstart_evals': int(warmstart_evals),
                            'one_hot_mode': (
                                'random_single' if policy_name == 'Random Subset'
                                else 'best_single_from_selection'
                            ),
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding='utf-8',
            )

            # Evaluasi test terkunci dengan bobot optimal.
            inject_composed_adapters(PEFT_MODEL, selected, w_opt, ADAPTER_WEIGHT_BANK)
            pred_path = PREDICTIONS_DIR / (
                f'{safe_slug(task_name)}__seed{seed}__{safe_slug(policy_name)}__cma.jsonl'
            )
            pred_meta = {
                'task': task_name, 'seed': seed, 'policy': policy_name,
                'composition_mode': 'cma_optimized', 'selected_adapters': selected,
                'weights': w_opt.tolist(),
            }
            em_metrics, test_gen_time = evaluate_and_save(
                PEFT_MODEL, TOKENIZER, test_set, pred_meta, pred_path
            )

            # Baseline komposisi rata-rata seragam (reuse loss support).
            uniform_strict_em = None
            uniform_relaxed_em = None
            uniform_test_time = None
            uniform_pred_file = None
            if EVALUATE_UNIFORM_BASELINE:
                inject_composed_adapters(PEFT_MODEL, selected, w_uniform, ADAPTER_WEIGHT_BANK)
                uniform_path = PREDICTIONS_DIR / (
                    f'{safe_slug(task_name)}__seed{seed}__{safe_slug(policy_name)}__uniform.jsonl'
                )
                uniform_meta = {
                    'task': task_name, 'seed': seed, 'policy': policy_name,
                    'composition_mode': 'uniform_weights', 'selected_adapters': selected,
                    'weights': w_uniform.tolist(),
                }
                uniform_metrics, uniform_test_time = evaluate_and_save(
                    PEFT_MODEL, TOKENIZER, test_set, uniform_meta, uniform_path
                )
                uniform_strict_em = uniform_metrics['strict_em']
                uniform_relaxed_em = uniform_metrics['relaxed_em']
                uniform_pred_file = str(uniform_path.relative_to(OUTPUT_DIR))

            opt_eval_count = int(opt_meta['eval_count_optimizer'])
            total_evals = int(p_run['eval_count']) + int(warmstart_evals) + opt_eval_count
            total_adapt_time = p_run['selection_time_sec'] + warmstart_time + opt_time
            sel_eval_ratio_pct = p_run['eval_count'] / float(full_budget_evals) * 100.0
            total_eval_ratio_pct = total_evals / float(reference_total_evals) * 100.0
            # B = 4096 membatasi seleksi + CMA; warm-start dicatat terpisah.
            budgeted_evals = int(p_run['eval_count']) + opt_eval_count
            budget_utilization_pct = budgeted_evals / float(TOTAL_BUDGET_FORWARD_PASSES) * 100.0
            elim_err = compute_elimination_error(selected, s_full_ref, k=K_COMPOSE)
            peak_vram_overall_mb = max(
                float(p_run['peak_vram_selection_mb']), float(peak_vram_opt_mb)
            )

            record = {
                'task': task_name,
                'seed': seed,
                'policy': policy_name,
                'M': M_CANDIDATES_MAIN,
                'Ns': N_SUPPORT_MAIN,
                'Ntest': N_TEST_EVAL,
                'k': K_COMPOSE,
                'sel_evals': int(p_run['eval_count']),
                'opt_evals': opt_eval_count,
                'total_evals': total_evals,
                'budgeted_evals': budgeted_evals,
                'eval_count': int(p_run['eval_count']),
                'eval_ratio_pct': sel_eval_ratio_pct,
                'total_eval_ratio_pct': total_eval_ratio_pct,
                'budget_utilization_pct': budget_utilization_pct,
                'selection_time_sec': p_run['selection_time_sec'],
                'warmstart_time_sec': warmstart_time,
                'warmstart_evals': int(warmstart_evals),
                'warm_start_one_hot_mode': (
                    'random_single' if policy_name == 'Random Subset'
                    else 'best_single_from_selection'
                ),
                'opt_time_sec': opt_time,
                'total_adapt_time_sec': total_adapt_time,
                'test_generation_time_sec': test_gen_time,
                'cma_budget_allocated': int(cma_budget),
                'cma_budget_used': int(opt_meta['b_used']),
                'cma_early_stopped': bool(opt_meta['early_stopped']),
                'early_stop_step': int(opt_meta.get('early_stop_step', opt_meta['b_used'])),
                'strict_em': em_metrics['strict_em'],
                'relaxed_em': em_metrics['relaxed_em'],
                'uniform_strict_em': uniform_strict_em,
                'uniform_relaxed_em': uniform_relaxed_em,
                'uniform_support_loss': uniform_support_loss,
                'single_support_loss': single_support_loss,
                'uniform_test_time_sec': uniform_test_time,
                'support_loss_best_ce': best_ce,
                'best_objective': best_obj,
                'elim_error': elim_err,
                'peak_vram_selection_mb': float(p_run['peak_vram_selection_mb']),
                'peak_vram_opt_mb': float(peak_vram_opt_mb),
                'peak_vram_overall_mb': float(peak_vram_overall_mb),
                'within_8gb_report_budget': bool(peak_vram_overall_mb <= VRAM_REPORT_BUDGET_MB),
                'stage_survivors': p_run.get('stage_survivors'),
                'stage_diagnostics': p_run.get('stage_diagnostics'),
                'selected_adapters': selected,
                'best_weights': w_opt.tolist(),
                'optimizer_requested': opt_meta['optimizer_requested'],
                'optimizer_class': opt_meta['optimizer_class'],
                'opt_budget': int(opt_meta['budget']),
                'n_support_used_optimizer': opt_meta['n_support_used'],
                'l1_lambda': opt_meta['l1_lambda'],
                'prediction_file': str(pred_path.relative_to(OUTPUT_DIR)),
                'uniform_prediction_file': uniform_pred_file,
                'trace_file': str(trace_path.relative_to(OUTPUT_DIR)),
                'gpu_name': GPU_NAME,
                'run_signature': RUN_SIGNATURE,
            }
            MAIN_EXPERIMENT_LOGS.append(record)
            completed_keys.add(result_key)
            save_main_checkpoint()
            print(
                f'  [{policy_name:<27}] SelEval: {p_run["eval_count"]:>4} | '
                f'CMA: {opt_meta["b_used"]:>3}/{cma_budget:<3} | '
                f'TotalEval: {total_evals:>4} ({total_eval_ratio_pct:>5.1f}%) | '
                f'Adapt: {total_adapt_time:>6.2f}s '
                f'(sel {p_run["selection_time_sec"]:.2f} + opt {opt_time:.2f}) | '
                f'Err: {elim_err:>5.3f} | StrictEM: {em_metrics["strict_em"]:>5.2f}% '
                f'| RelaxedEM: {em_metrics["relaxed_em"]:>5.2f}% | '
                f'VRAM: {peak_vram_overall_mb:>7.1f} MB'
            )

        # Baseline per task-seed (setelah baris utama task-seed selesai).
        ensure_baselines(task_name, seed, test_set, s_full_ref)

print('\nEksperimen utama v3 selesai/dipulihkan dari checkpoint.')
