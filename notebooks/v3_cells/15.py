def optimize_composition_cma_gpu(
    peft_model: PeftModel,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
    selected_indices: Sequence[int],
    support_tokens: Dict[str, torch.Tensor],
    budget: int = CMA_ES_BUDGET,
    l1_lambda: float = L1_REG_LAMBDA,
    seed: int = 42,
    init_weights: Optional[Sequence[float]] = None,
    patience: int = CMA_PATIENCE,
    epsilon: float = CMA_EPSILON,
    early_stop: bool = True,
) -> Tuple[np.ndarray, float, float, float, Dict[str, Any], List[Dict[str, Any]]]:
    '''
    CMA-ES eksplisit (Nevergrad) pada seluruh support, dengan warm-start dan
    early-stop. Mengembalikan (best_weights, best_objective, best_ce_loss,
    duration, optimizer_meta, trace). Meta memuat b_used dan eval_count_optimizer.
    '''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    k = len(selected_indices)
    n_support = int(support_tokens['input_ids'].shape[0])
    if init_weights is None:
        init_weights = np.full(k, 1.0 / k, dtype=np.float64)
    init_weights = np.asarray(init_weights, dtype=np.float64).reshape(-1)
    if init_weights.shape[0] != k:
        raise ValueError('init_weights harus memiliki panjang k.')

    parametrization = ng.p.Array(init=init_weights).set_bounds(-1.5, 1.5)
    parametrization.random_state.seed(int(seed))
    optimizer = ng.optimizers.CMA(parametrization=parametrization, budget=int(budget))

    best_objective = float('inf')
    best_ce_loss = float('inf')
    best_weights = init_weights.copy()
    steps_since_improvement = 0
    last_improvement_step = -1
    early_stop_step = -1
    b_used = 0
    trace: List[Dict[str, Any]] = []

    for step in range(int(budget)):
        cand = optimizer.ask()
        w_vec = np.asarray(cand.value, dtype=np.float64)
        inject_composed_adapters(peft_model, selected_indices, w_vec, weight_bank)
        sample_losses = compute_losses_from_tokens(peft_model, support_tokens)
        mean_ce_loss = float(np.mean(sample_losses))
        mean_abs_weight = float(np.mean(np.abs(w_vec)))
        reg_term = float(l1_lambda) * mean_abs_weight
        objective = mean_ce_loss + reg_term
        optimizer.tell(cand, objective)
        b_used += 1

        improved = objective < (best_objective - float(epsilon))
        if improved:
            best_objective = objective
            best_ce_loss = mean_ce_loss
            best_weights = w_vec.copy()
            steps_since_improvement = 0
            last_improvement_step = int(step)
        else:
            steps_since_improvement += 1

        trace.append({
            'step': int(step),
            'objective': float(objective),
            'ce_loss': float(mean_ce_loss),
            'mean_abs_weight': float(mean_abs_weight),
            'l1_term': float(reg_term),
            'best_objective_so_far': float(best_objective),
            'improved': bool(improved),
        })

        if early_stop and steps_since_improvement >= int(patience):
            early_stop_step = int(step)
            break

    inject_composed_adapters(peft_model, selected_indices, best_weights, weight_bank)
    torch.cuda.synchronize(DEVICE)
    duration = time.perf_counter() - t_start
    meta = {
        'optimizer_requested': 'nevergrad.optimizers.CMA',
        'optimizer_class': type(optimizer).__name__,
        'budget': int(budget),
        'b_used': int(b_used),
        'early_stopped': bool(b_used < int(budget)),
        'early_stop_step': int(early_stop_step if early_stop_step >= 0 else b_used),
        'last_improvement_step': int(last_improvement_step),
        'patience': int(patience),
        'epsilon': float(epsilon),
        'eval_count_optimizer': int(b_used) * n_support,
        'n_support_used': n_support,
        'bounds': [-1.5, 1.5],
        'initial_weights': init_weights.tolist(),
        'l1_lambda': float(l1_lambda),
        'l1_normalization': 'mean_abs_weight',
        'objective': 'mean_ce_loss + l1_lambda * mean(abs(w))',
    }
    return best_weights, best_objective, best_ce_loss, duration, meta, trace


def normalize_for_em(text: str) -> str:
    '''Normalisasi strict: lowercase, rapikan whitespace, buang titik akhir.'''
    return re.sub(r'\s+', ' ', str(text).strip().lower()).rstrip('.')


def strict_em_match(prediction: str, target: str) -> bool:
    return normalize_for_em(prediction) == normalize_for_em(target)


def relaxed_em_match(prediction: str, target: str) -> bool:
    p_clean = normalize_for_em(prediction)
    t_clean = normalize_for_em(target)
    if p_clean == t_clean:
        return True
    return (t_clean in p_clean) and (len(p_clean) <= len(t_clean) + 4)


def generate_test_predictions_gpu(
    peft_model: PeftModel,
    tokenizer: AutoTokenizer,
    test_set: List[Dict[str, str]],
    batch_size: int = TEST_BATCH_SIZE,
) -> Tuple[List[Dict[str, Any]], float]:
    '''Generasi greedy pada test set; mengembalikan prediksi mentah dan durasi.'''
    torch.cuda.synchronize(DEVICE)
    t_start = time.perf_counter()
    records: List[Dict[str, Any]] = []
    for start_i in range(0, len(test_set), batch_size):
        batch = test_set[start_i:start_i + batch_size]
        inputs = tokenizer(
            [s['input'] for s in batch],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512,
        ).to(DEVICE)
        with torch.no_grad():
            generated_ids = peft_model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        for pred_str, sample in zip(preds, batch):
            records.append({
                'id': sample['id'],
                'target': sample['target'],
                'prediction': pred_str,
                'strict_correct': strict_em_match(pred_str, sample['target']),
                'relaxed_correct': relaxed_em_match(pred_str, sample['target']),
            })
    torch.cuda.synchronize(DEVICE)
    return records, time.perf_counter() - t_start


def summarize_em(prediction_records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = len(prediction_records)
    if n == 0:
        return {'strict_em': float('nan'), 'relaxed_em': float('nan'), 'n_test': 0}
    strict = sum(1 for r in prediction_records if r['strict_correct']) / n * 100.0
    relaxed = sum(1 for r in prediction_records if r['relaxed_correct']) / n * 100.0
    return {'strict_em': strict, 'relaxed_em': relaxed, 'n_test': n}


def safe_slug(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(text)).strip('_')


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def evaluate_and_save(
    peft_model: PeftModel,
    tokenizer: AutoTokenizer,
    test_set: List[Dict[str, str]],
    meta: Dict[str, Any],
    prediction_path: Path,
) -> Tuple[Dict[str, float], float]:
    records, duration = generate_test_predictions_gpu(peft_model, tokenizer, test_set)
    enriched = []
    for r in records:
        item = dict(meta)
        item.update(r)
        enriched.append(item)
    write_jsonl(prediction_path, enriched)
    return summarize_em(records), duration


def compute_elimination_error(
    selected_method: Sequence[int],
    selected_full: Sequence[int],
    k: int = K_COMPOSE,
) -> float:
    intersection_size = len(set(selected_method).intersection(set(selected_full)))
    return 1.0 - (intersection_size / float(k))
