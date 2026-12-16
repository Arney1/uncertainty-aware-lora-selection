# ==============================================================================
# ABLATION ANGGARAN CMA (eksploratif) — kurva Pareto biaya-akurasi
# 2 tugas x 3 seed x 4 kebijakan x 3 anggaran. Tidak untuk inferensi konfirmatori.
# ==============================================================================
if not RUN_ABLATIONS:
    ABLATION_CMA_BUDGETS = []
    print('PILOT_VERIFY: ablation anggaran CMA dilewati.')
BUDGET_ABLATION_PATH = OUTPUT_DIR / f'budget_ablation_v3_{RUN_SIGNATURE}.jsonl'
BUDGET_ABLATION_LOGS: List[Dict[str, Any]] = []
if BUDGET_ABLATION_PATH.exists():
    with BUDGET_ABLATION_PATH.open('r', encoding='utf-8') as f:
        BUDGET_ABLATION_LOGS = [json.loads(line) for line in f if line.strip()]
    for row in BUDGET_ABLATION_LOGS:
        if row.get('run_signature') != RUN_SIGNATURE:
            raise RuntimeError('Checkpoint ablation memakai run_signature berbeda.')
ablation_keys = {
    (r['task'], int(r['seed']), r['policy'], int(r['cma_budget_allocated']))
    for r in BUDGET_ABLATION_LOGS
}


def save_ablation_checkpoint() -> None:
    temp_path = BUDGET_ABLATION_PATH.with_suffix('.jsonl.tmp')
    with temp_path.open('w', encoding='utf-8') as f:
        for row in BUDGET_ABLATION_LOGS:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp_path.replace(BUDGET_ABLATION_PATH)


ABLATION_POLICIES = ['Full Evaluation', 'Successive Halving', 'Random Subset', 'BACS (Usulan v3)']
candidate_pool_ablation = list(range(M_CANDIDATES_MAIN))

print('=' * 95)
print(
    f'MEMULAI ABLATION ANGGARAN CMA v3: {len(ABLATION_TASKS)} tugas x '
    f'{len(ABLATION_SEEDS)} seed x {len(ABLATION_POLICIES)} kebijakan x '
    f'{len(ABLATION_CMA_BUDGETS)} anggaran'
)
print('=' * 95)

for task_name in ABLATION_TASKS:
    for seed in ABLATION_SEEDS:
        set_all_seeds(seed)
        support_set, test_set = SPLIT_DATA[task_name][seed]
        support_tokens = tokenize_samples(TOKENIZER, support_set)
        print(f'\n>>> [Ablation] {task_name} | seed={seed}')

        for policy_name in ABLATION_POLICIES:
            # Seleksi tidak bergantung pada anggaran CMA; lakukan sekali.
            if policy_name == 'Full Evaluation':
                p_run = run_selection_with_peak(
                    lambda: select_full_evaluation(
                        PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens, candidate_pool_ablation,
                    )
                )
            elif policy_name == 'Successive Halving':
                p_run = run_selection_with_peak(
                    lambda: select_successive_halving(
                        PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens,
                        candidate_pool_ablation, SH_SCHEDULE,
                    )
                )
            elif policy_name == 'Random Subset':
                p_run = run_selection_with_peak(
                    lambda: select_random_subset(candidate_pool_ablation, task_name, seed)
                )
            elif policy_name == 'BACS (Usulan v3)':
                p_run = run_selection_with_peak(
                    lambda: select_bacs(
                        PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens,
                        candidate_pool_ablation, BACS_SCHEDULE,
                        total_budget=TOTAL_BUDGET_FORWARD_PASSES,
                        seed=stable_seed(RUN_VERSION, task_name, seed, 'bacs'),
                    )
                )
            else:
                raise ValueError(policy_name)

            selected = list(p_run['selected'])
            (
                w0, w_uniform, uniform_loss, single_loss,
                warmstart_time, warmstart_evals,
            ) = prepare_warm_start(selected, support_tokens)

            for cma_budget in ABLATION_CMA_BUDGETS:
                key = (task_name, int(seed), policy_name, int(cma_budget))
                if key in ablation_keys:
                    print(f'  [{policy_name:<22} b={cma_budget:<3}] checkpoint; dilewati.')
                    continue

                (
                    w_opt, best_obj, best_ce, opt_time, opt_meta, opt_trace
                ) = optimize_composition_cma_gpu(
                    PEFT_MODEL, ADAPTER_WEIGHT_BANK,
                    selected, support_tokens,
                    budget=int(cma_budget),
                    seed=stable_seed(RUN_VERSION, task_name, seed, policy_name, cma_budget),
                    init_weights=w0,
                    early_stop=False,   # ablation mengukur anggaran tetap
                )
                inject_composed_adapters(PEFT_MODEL, selected, w_opt, ADAPTER_WEIGHT_BANK)
                pred_path = PREDICTIONS_DIR / (
                    f'ablation__{safe_slug(task_name)}__seed{seed}__'
                    f'{safe_slug(policy_name)}__b{cma_budget}.jsonl'
                )
                em_metrics, test_gen_time = evaluate_and_save(
                    PEFT_MODEL, TOKENIZER, test_set,
                    {
                        'task': task_name, 'seed': seed, 'policy': policy_name,
                        'composition_mode': 'cma_optimized', 'cma_budget': int(cma_budget),
                        'selected_adapters': selected, 'weights': w_opt.tolist(),
                    },
                    pred_path,
                )

                opt_evals = int(opt_meta['eval_count_optimizer'])
                total_evals = int(p_run['eval_count']) + int(warmstart_evals) + opt_evals
                record = {
                    'task': task_name, 'seed': seed, 'policy': policy_name,
                    'cma_budget_allocated': int(cma_budget),
                    'cma_budget_used': int(opt_meta['b_used']),
                    'sel_evals': int(p_run['eval_count']),
                    'warmstart_evals': int(warmstart_evals),
                    'opt_evals': opt_evals,
                    'total_evals': total_evals,
                    'selection_time_sec': p_run['selection_time_sec'],
                    'warmstart_time_sec': warmstart_time,
                    'opt_time_sec': opt_time,
                    'total_adapt_time_sec': p_run['selection_time_sec'] + warmstart_time + opt_time,
                    'strict_em': em_metrics['strict_em'],
                    'relaxed_em': em_metrics['relaxed_em'],
                    'uniform_support_loss': uniform_loss,
                    'single_support_loss': single_loss,
                    'support_loss_best_ce': best_ce,
                    'best_objective': best_obj,
                    'selected_adapters': selected,
                    'best_weights': w_opt.tolist(),
                    'prediction_file': str(pred_path.relative_to(OUTPUT_DIR)),
                    'gpu_name': GPU_NAME,
                    'run_signature': RUN_SIGNATURE,
                }
                BUDGET_ABLATION_LOGS.append(record)
                ablation_keys.add(key)
                save_ablation_checkpoint()
                print(
                    f'  [{policy_name:<22} b={cma_budget:<3}] '
                    f'TotalEval={total_evals:>4} | Adapt={record["total_adapt_time_sec"]:>6.2f}s '
                    f'| StrictEM={em_metrics["strict_em"]:>5.2f}%'
                )

print('\nAblation anggaran CMA selesai/dipulihkan dari checkpoint.')

# ==============================================================================
# ABLATION METODE (eksploratif) — isolasi kontribusi komponen BACS
# 2 tugas x 3 seed x 4 varian. Tidak untuk inferensi konfirmatori.
# ==============================================================================
METHOD_ABLATION_PATH = OUTPUT_DIR / f'method_ablation_v3_{RUN_SIGNATURE}.jsonl'
METHOD_ABLATION_LOGS: List[Dict[str, Any]] = []
if METHOD_ABLATION_PATH.exists():
    with METHOD_ABLATION_PATH.open('r', encoding='utf-8') as f:
        METHOD_ABLATION_LOGS = [json.loads(line) for line in f if line.strip()]
    for row in METHOD_ABLATION_LOGS:
        if row.get('run_signature') != RUN_SIGNATURE:
            raise RuntimeError('Checkpoint ablation metode memakai run_signature berbeda.')
method_ablation_keys = {
    (r['task'], int(r['seed']), r['variant']) for r in METHOD_ABLATION_LOGS
}

METHOD_VARIANTS = [
    {'name': 'BACS penuh', 'tau': 0.05, 'warm_start': True, 'early_stop': True},
    {'name': 'BACS tanpa warm-start', 'tau': 0.05, 'warm_start': False, 'early_stop': True},
    {'name': 'BACS tanpa early-stop', 'tau': 0.05, 'warm_start': True, 'early_stop': False},
    {'name': 'BACS tau=0.20', 'tau': 0.20, 'warm_start': True, 'early_stop': True},
    # Eksploratif: reinvestasi sisa anggaran ke CMA (iso-cost), di luar protokol
    # utama yang membatasi CMA pada 64 iterasi.
    {'name': 'BACS iso-cost (b_max=128)', 'tau': 0.05, 'warm_start': True,
     'early_stop': False, 'b_max': 128},
]
if not RUN_ABLATIONS:
    METHOD_VARIANTS = []
    print('PILOT_VERIFY: ablation metode dilewati.')
main_full_lookup = {
    (r['task'], int(r['seed'])): list(r['selected_adapters'])
    for r in MAIN_EXPERIMENT_LOGS
    if r['policy'] == 'Full Evaluation'
}
main_bacs_lookup = {
    (r['task'], int(r['seed'])): r
    for r in MAIN_EXPERIMENT_LOGS
    if r['policy'] == 'BACS (Usulan v3)'
}


def save_method_ablation_checkpoint() -> None:
    temp_path = METHOD_ABLATION_PATH.with_suffix('.jsonl.tmp')
    with temp_path.open('w', encoding='utf-8') as f:
        for row in METHOD_ABLATION_LOGS:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp_path.replace(METHOD_ABLATION_PATH)


selection_cache: Dict[Tuple[str, int, float], Dict[str, Any]] = {}


def get_bacs_selection(
    task_name: str,
    seed: int,
    tau: float,
    support_tokens: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    '''Reuse hasil BACS tau=0.05 dari eksperimen utama; hitung varian tau lain.'''
    cache_key = (task_name, int(seed), float(tau))
    if cache_key in selection_cache:
        return selection_cache[cache_key]
    main_row = main_bacs_lookup.get((task_name, int(seed)))
    if abs(float(tau) - float(BACS_TAU)) < 1e-12 and main_row is not None:
        result = {
            'selected': list(main_row['selected_adapters']),
            'eval_count': int(main_row['sel_evals']),
            'selection_time_sec': float(main_row['selection_time_sec']),
            'stage_survivors': main_row.get('stage_survivors'),
            'stage_diagnostics': main_row.get('stage_diagnostics'),
        }
    else:
        result = run_selection_with_peak(
            lambda: select_bacs(
                PEFT_MODEL, ADAPTER_WEIGHT_BANK, support_tokens,
                candidate_pool_ablation, BACS_SCHEDULE,
                tau=float(tau),
                total_budget=TOTAL_BUDGET_FORWARD_PASSES,
                seed=stable_seed(RUN_VERSION, task_name, seed, 'bacs'),
            )
        )
    selection_cache[cache_key] = result
    return result


print('=' * 95)
print(
    f'MEMULAI ABLATION METODE v3: {len(ABLATION_TASKS)} tugas x '
    f'{len(ABLATION_SEEDS)} seed x {len(METHOD_VARIANTS)} varian'
)
print('=' * 95)

for task_name in ABLATION_TASKS:
    for seed in ABLATION_SEEDS:
        set_all_seeds(seed)
        support_set, test_set = SPLIT_DATA[task_name][seed]
        support_tokens = tokenize_samples(TOKENIZER, support_set)
        full_selected = main_full_lookup.get((task_name, int(seed)))
        print(f'\n>>> [Ablation metode] {task_name} | seed={seed}')

        for variant in METHOD_VARIANTS:
            key = (task_name, int(seed), variant['name'])
            if key in method_ablation_keys:
                print(f"  [{variant['name']:<26}] checkpoint; dilewati.")
                continue

            p_run = get_bacs_selection(
                task_name, seed, float(variant['tau']), support_tokens,
            )
            selected = list(p_run['selected'])

            if variant['warm_start']:
                (
                    w0, _w_uniform, uniform_loss, single_loss,
                    warmstart_time, warmstart_evals,
                ) = prepare_warm_start(selected, support_tokens)
            else:
                w0 = np.full(len(selected), 1.0 / len(selected), dtype=np.float64)
                uniform_loss = None
                single_loss = None
                warmstart_time = 0.0
                warmstart_evals = 0

            if 'b_max' in variant:
                cma_budget = allocate_cma_budget(
                    TOTAL_BUDGET_FORWARD_PASSES,
                    p_run['eval_count'],
                    N_SUPPORT_MAIN,
                    CMA_B_MIN,
                    int(variant['b_max']),
                )
            else:
                cma_budget = int(CMA_ES_BUDGET)
            (
                w_opt, best_obj, best_ce, opt_time, opt_meta, opt_trace
            ) = optimize_composition_cma_gpu(
                PEFT_MODEL, ADAPTER_WEIGHT_BANK,
                selected, support_tokens,
                budget=int(cma_budget),
                seed=stable_seed(RUN_VERSION, task_name, seed, 'method_ablation', variant['name']),
                init_weights=w0,
                early_stop=bool(variant['early_stop']),
            )
            inject_composed_adapters(PEFT_MODEL, selected, w_opt, ADAPTER_WEIGHT_BANK)
            pred_path = PREDICTIONS_DIR / (
                f"method_ablation__{safe_slug(task_name)}__seed{seed}__"
                f"{safe_slug(variant['name'])}.jsonl"
            )
            em_metrics, test_gen_time = evaluate_and_save(
                PEFT_MODEL, TOKENIZER, test_set,
                {
                    'task': task_name, 'seed': seed, 'policy': 'BACS (Usulan v3)',
                    'variant': variant['name'], 'tau': float(variant['tau']),
                    'composition_mode': 'cma_optimized',
                    'selected_adapters': selected, 'weights': w_opt.tolist(),
                },
                pred_path,
            )

            opt_evals = int(opt_meta['eval_count_optimizer'])
            total_evals = int(p_run['eval_count']) + int(warmstart_evals) + opt_evals
            record = {
                'task': task_name, 'seed': seed,
                'variant': variant['name'],
                'tau': float(variant['tau']),
                'warm_start_enabled': bool(variant['warm_start']),
                'early_stop_enabled': bool(variant['early_stop']),
                'sel_evals': int(p_run['eval_count']),
                'warmstart_evals': int(warmstart_evals),
                'opt_evals': opt_evals,
                'total_evals': total_evals,
                'selection_time_sec': p_run['selection_time_sec'],
                'warmstart_time_sec': warmstart_time,
                'opt_time_sec': opt_time,
                'total_adapt_time_sec': p_run['selection_time_sec'] + warmstart_time + opt_time,
                'cma_budget_allocated': int(cma_budget),
                'cma_budget_used': int(opt_meta['b_used']),
                'cma_early_stopped': bool(opt_meta['early_stopped']),
                'early_stop_step': int(opt_meta.get('early_stop_step', opt_meta['b_used'])),
                'strict_em': em_metrics['strict_em'],
                'relaxed_em': em_metrics['relaxed_em'],
                'elim_error': (
                    compute_elimination_error(selected, full_selected, k=K_COMPOSE)
                    if full_selected is not None else None
                ),
                'uniform_support_loss': uniform_loss,
                'single_support_loss': single_loss,
                'support_loss_best_ce': best_ce,
                'best_objective': best_obj,
                'selected_adapters': selected,
                'best_weights': w_opt.tolist(),
                'prediction_file': str(pred_path.relative_to(OUTPUT_DIR)),
                'gpu_name': GPU_NAME,
                'run_signature': RUN_SIGNATURE,
            }
            METHOD_ABLATION_LOGS.append(record)
            method_ablation_keys.add(key)
            save_method_ablation_checkpoint()
            print(
                f"  [{variant['name']:<26}] TotalEval={total_evals:>4} | "
                f"Adapt={record['total_adapt_time_sec']:>6.2f}s | "
                f"StrictEM={em_metrics['strict_em']:>5.2f}%"
            )

print('\nAblation metode selesai/dipulihkan dari checkpoint.')
