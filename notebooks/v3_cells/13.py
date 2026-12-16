# ==============================================================================
# V3 PURE FUNCTIONS — bootstrap top-k retention, budget allocation, warm start
# Marker ini dipakai oleh scripts/check_v3_pure.py untuk menguji fungsi tanpa GPU.
# ==============================================================================
def bootstrap_topk_probability(
    history: Dict[int, List[float]],
    active: Sequence[int],
    n_prefix: int,
    k: int,
    n_boot: int,
    rng: np.random.Generator,
) -> Dict[int, float]:
    '''
    Posterior probability bahwa tiap kandidat berada di top-k, diestimasi dengan
    bootstrap berpasangan atas contoh support yang sama.
    '''
    if n_prefix <= 0 or len(active) == 0:
        return {c: 0.0 for c in active}
    losses = np.asarray([history[c][:n_prefix] for c in active], dtype=np.float64)
    n_active = losses.shape[0]
    counts = np.zeros(n_active, dtype=np.float64)
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_prefix, size=n_prefix)
        means = losses[:, idx].mean(axis=1)
        order = np.argsort(means, kind='stable')
        counts[order[:min(k, n_active)]] += 1.0
    return {c: float(counts[j] / float(n_boot)) for j, c in enumerate(active)}


def bacs_survivors(
    history: Dict[int, List[float]],
    active: Sequence[int],
    n_prefix: int,
    k: int,
    tau: float,
    n_boot: int,
    rng: np.random.Generator,
) -> Tuple[List[int], Dict[int, float]]:
    '''Kandidat dengan P(top-k) >= tau, selalu ditambah top-k berdasarkan mean.'''
    probs = bootstrap_topk_probability(history, active, n_prefix, k, n_boot, rng)
    means = {c: float(np.mean(history[c][:n_prefix])) for c in active}
    topk = sorted(active, key=lambda c: (means[c], c))[:k]
    keep = {c for c in active if probs.get(c, 0.0) >= float(tau)}
    keep.update(topk)
    return sorted(keep), probs


def allocate_cma_budget(
    total_budget: int,
    sel_evals: int,
    n_support: int,
    b_min: int = 8,
    b_max: int = 64,
) -> int:
    '''Sisa anggaran total dibagi ke CMA; dipotong ke [b_min, b_max].'''
    remaining = max(0, int(total_budget) - int(sel_evals))
    b = int(math.floor(remaining / max(1, int(n_support))))
    return int(max(int(b_min), min(int(b_max), b)))


def pick_warm_start_weights(
    k: int,
    single_position: int,
    uniform_loss: float,
    single_loss: float,
) -> np.ndarray:
    '''Pilih titik awal CMA: komposisi seragam atau one-hot adapter terbaik.'''
    if single_loss < uniform_loss:
        w = np.zeros(int(k), dtype=np.float64)
        w[int(single_position)] = 1.0
        return w
    return np.full(int(k), 1.0 / float(k), dtype=np.float64)


# ==============================================================================
# KEBIJAKAN SELEKSI (GPU)
# ==============================================================================
def select_full_evaluation(
    peft_model: PeftModel,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
    support_tokens: Dict[str, torch.Tensor],
    candidate_indices: Sequence[int],
    k: int = K_COMPOSE,
) -> Dict[str, Any]:
    '''Baseline 1 — Full Evaluation pada seluruh Ns support.'''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    eval_counter = 0
    mean_losses: Dict[int, float] = {}

    for c_idx in candidate_indices:
        inject_single_adapter(peft_model, c_idx, weight_bank)
        losses = compute_losses_from_tokens(peft_model, support_tokens)
        eval_counter += len(losses)
        mean_losses[c_idx] = float(np.mean(losses))

    sorted_cands = sorted(candidate_indices, key=lambda c: (mean_losses[c], c))
    selected = sorted_cands[:k]
    torch.cuda.synchronize(DEVICE)

    return {
        'policy': 'Full Evaluation',
        'selected': selected,
        'eval_count': eval_counter,
        'selection_time_sec': time.perf_counter() - t_start,
        'stage_survivors': [len(candidate_indices)],
        'candidate_mean_losses': mean_losses,
    }


def select_successive_halving(
    peft_model: PeftModel,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
    support_tokens: Dict[str, torch.Tensor],
    candidate_indices: Sequence[int],
    schedule: Sequence[int],
    k: int = K_COMPOSE,
) -> Dict[str, Any]:
    '''Baseline 2 — Successive Halving deterministik (jadwal [8,16,32]).'''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    eval_counter = 0
    active = list(candidate_indices)
    history: Dict[int, List[float]] = {c: [] for c in active}
    stage_survivors: List[int] = []

    prev_n = 0
    for target_n in schedule:
        for c_idx in active:
            inject_single_adapter(peft_model, c_idx, weight_bank)
            new_losses = compute_losses_from_tokens(peft_model, support_tokens, prev_n, target_n)
            eval_counter += len(new_losses)
            history[c_idx].extend(new_losses)
        prev_n = target_n
        stage_survivors.append(len(active))
        if len(active) <= k:
            break
        sorted_active = sorted(active, key=lambda c: (float(np.mean(history[c])), c))
        keep_count = max(k, len(active) // 2)
        active = sorted_active[:keep_count]

    final_sorted = sorted(active, key=lambda c: (float(np.mean(history[c])), c))
    torch.cuda.synchronize(DEVICE)
    return {
        'policy': 'Successive Halving',
        'selected': final_sorted[:k],
        'eval_count': eval_counter,
        'selection_time_sec': time.perf_counter() - t_start,
        'stage_survivors': stage_survivors,
        'candidate_mean_losses': {c: float(np.mean(history[c])) for c in active},
    }


def select_random_subset(
    candidate_indices: Sequence[int],
    task_name: str,
    seed: int,
    k: int = K_COMPOSE,
) -> Dict[str, Any]:
    '''Baseline 3 — Subset acak tanpa evaluasi loss; RNG bergantung task dan seed.'''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    rng = random.Random(stable_seed(RUN_VERSION, 'random_subset', task_name, seed))
    selected = rng.sample(list(candidate_indices), k)
    torch.cuda.synchronize(DEVICE)
    return {
        'policy': 'Random Subset',
        'selected': selected,
        'eval_count': 0,
        'selection_time_sec': time.perf_counter() - t_start,
        'stage_survivors': [k],
        'candidate_mean_losses': None,
    }


def select_uncertainty_staged(
    peft_model: PeftModel,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
    support_tokens: Dict[str, torch.Tensor],
    candidate_indices: Sequence[int],
    schedule: Sequence[int],
    k: int = K_COMPOSE,
    conf_alpha: float = CONFIDENCE_ALPHA,
    multiplicity: str = SELECTION_MULTIPLICITY,
) -> Dict[str, Any]:
    '''Baseline 4 — Staged v2: paired LCB terhadap kandidat ke-k + Bonferroni.'''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    eval_counter = 0
    active = list(candidate_indices)
    history: Dict[int, List[float]] = {c: [] for c in active}
    stage_survivors: List[int] = []
    stage_diagnostics: List[Dict[str, Any]] = []

    prev_n = 0
    for target_n in schedule:
        for c_idx in active:
            inject_single_adapter(peft_model, c_idx, weight_bank)
            new_losses = compute_losses_from_tokens(peft_model, support_tokens, prev_n, target_n)
            eval_counter += len(new_losses)
            history[c_idx].extend(new_losses)
        prev_n = target_n
        stage_survivors.append(len(active))
        if len(active) <= k:
            break

        sorted_active = sorted(active, key=lambda c: (float(np.mean(history[c])), c))
        benchmark_cand = sorted_active[k - 1]
        bench_losses = np.asarray(history[benchmark_cand], dtype=np.float64)
        n_samples = len(bench_losses)
        candidates_after = sorted_active[k:]
        n_comparisons = len(candidates_after)
        if multiplicity == 'bonferroni':
            alpha_stage = conf_alpha / max(1, n_comparisons)
        elif multiplicity == 'none':
            alpha_stage = conf_alpha
        else:
            raise ValueError(f'multiplicity tidak dikenal: {multiplicity}')
        t_crit = float(stats.t.ppf(1.0 - alpha_stage, df=max(1, n_samples - 1)))

        survivors = list(sorted_active[:k])
        n_tested = 0
        n_eliminated = 0
        for c_idx in candidates_after:
            cand_losses = np.asarray(history[c_idx], dtype=np.float64)
            paired_diff = cand_losses - bench_losses
            mean_diff = float(np.mean(paired_diff))
            std_diff = float(np.std(paired_diff, ddof=1)) if n_samples > 1 else 0.0
            se_diff = std_diff / math.sqrt(n_samples) if n_samples > 0 else 0.5
            lcb_paired = mean_diff - t_crit * se_diff
            n_tested += 1
            if lcb_paired > 0.0:
                n_eliminated += 1
            else:
                survivors.append(c_idx)

        stage_diagnostics.append({
            'n_support': n_samples,
            'n_active_before': len(active),
            'n_comparisons': n_comparisons,
            'alpha_stage': float(alpha_stage),
            't_critical': float(t_crit),
            'benchmark_candidate': int(benchmark_cand),
            'n_tested': int(n_tested),
            'n_eliminated': int(n_eliminated),
            'n_survivors': int(len(survivors)),
        })
        active = survivors

    final_sorted = sorted(active, key=lambda c: (float(np.mean(history[c])), c))
    torch.cuda.synchronize(DEVICE)
    return {
        'policy': 'Staged v2 (Bonferroni)',
        'selected': final_sorted[:k],
        'eval_count': eval_counter,
        'selection_time_sec': time.perf_counter() - t_start,
        'stage_survivors': stage_survivors,
        'stage_diagnostics': stage_diagnostics,
        'candidate_mean_losses': {c: float(np.mean(history[c])) for c in active},
    }


def select_bacs(
    peft_model: PeftModel,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
    support_tokens: Dict[str, torch.Tensor],
    candidate_indices: Sequence[int],
    schedule: Sequence[int],
    k: int = K_COMPOSE,
    tau: float = BACS_TAU,
    n_boot: int = BACS_BOOTSTRAP,
    total_budget: int = TOTAL_BUDGET_FORWARD_PASSES,
    sel_cost_guard: float = BACS_SEL_COST_GUARD,
    seed: int = 42,
) -> Dict[str, Any]:
    '''
    Metode usulan v3 — racing dengan posterior top-k retention.
    Kandidat dipertahankan bila P(top-k) >= tau; top-k by mean selalu aman.
    '''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    eval_counter = 0
    active = list(candidate_indices)
    history: Dict[int, List[float]] = {c: [] for c in active}
    stage_survivors: List[int] = []
    stage_diagnostics: List[Dict[str, Any]] = []
    rng = np.random.default_rng(stable_seed(RUN_VERSION, 'bacs_boot', seed))

    prev_n = 0
    for target_n in schedule:
        for c_idx in active:
            inject_single_adapter(peft_model, c_idx, weight_bank)
            new_losses = compute_losses_from_tokens(peft_model, support_tokens, prev_n, target_n)
            eval_counter += len(new_losses)
            history[c_idx].extend(new_losses)
        prev_n = target_n
        stage_survivors.append(len(active))
        if len(active) <= k:
            break

        survivors, probs = bacs_survivors(
            history, active, target_n, k, tau, n_boot, rng,
        )
        stage_diagnostics.append({
            'n_support': int(target_n),
            'n_active_before': int(len(active)),
            'n_eliminated': int(len(active) - len(survivors)),
            'n_survivors': int(len(survivors)),
            'tau': float(tau),
            'min_prob': float(min(probs.values())) if probs else 0.0,
            'mean_prob': float(np.mean(list(probs.values()))) if probs else 0.0,
        })
        active = survivors
        if eval_counter >= float(sel_cost_guard) * float(total_budget):
            break

    final_sorted = sorted(active, key=lambda c: (float(np.mean(history[c])), c))
    torch.cuda.synchronize(DEVICE)
    return {
        'policy': 'BACS (Usulan v3)',
        'selected': final_sorted[:k],
        'eval_count': eval_counter,
        'selection_time_sec': time.perf_counter() - t_start,
        'stage_survivors': stage_survivors,
        'stage_diagnostics': stage_diagnostics,
        'candidate_mean_losses': {c: float(np.mean(history[c])) for c in active},
        'n_bootstrap': int(n_boot),
        'tau': float(tau),
    }
