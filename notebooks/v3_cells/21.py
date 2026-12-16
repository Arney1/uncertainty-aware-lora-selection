def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Any],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Tuple[float, float]:
    '''CI rata-rata dengan resampling klaster (mis. klaster tugas).'''
    vals = np.asarray(values, dtype=np.float64)
    cl = np.asarray([str(c) for c in clusters])
    unique_clusters = np.unique(cl)
    if len(vals) == 0:
        raise ValueError('values kosong')
    if len(unique_clusters) < 2:
        mean_val = float(np.mean(vals))
        return mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        chunks = [vals[cl == c] for c in sampled]
        boot_means[b] = float(np.mean(np.concatenate(chunks)))
    low = float(np.percentile(boot_means, (alpha / 2.0) * 100.0))
    high = float(np.percentile(boot_means, (1.0 - alpha / 2.0) * 100.0))
    return low, high


def sign_flip_pvalue(
    diffs: Sequence[float],
    alternative: str = 'two-sided',
    n_perm: int = 20000,
    seed: int = 54321,
) -> float:
    '''Randomization sign-flip test untuk rata-rata selisih berpasangan = 0.'''
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float('nan')
    obs = float(np.mean(arr))

    def extreme_count(perm_means: np.ndarray) -> int:
        if alternative == 'less':
            return int(np.sum(perm_means <= obs + 1e-12))
        if alternative == 'greater':
            return int(np.sum(perm_means >= obs - 1e-12))
        if alternative == 'two-sided':
            return int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
        raise ValueError(alternative)

    if n <= 16:
        all_signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        perm_means = (all_signs * arr[None, :]).mean(axis=1)
        return float(extreme_count(perm_means) / len(perm_means))

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n_perm, n))
    perm_means = (signs * arr[None, :]).mean(axis=1)
    return float((extreme_count(perm_means) + 1) / (n_perm + 1))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def pareto_frontier_indices(costs: Sequence[float], accuracies: Sequence[float]) -> List[int]:
    '''Indeks titik pada frontier biaya minimum-akurasi maksimum (tidak didominasi).'''
    c = np.asarray(costs, dtype=np.float64)
    a = np.asarray(accuracies, dtype=np.float64)
    keep: List[int] = []
    for i in range(len(c)):
        dominated = False
        for j in range(len(c)):
            if i == j:
                continue
            better_or_equal = (c[j] <= c[i]) and (a[j] >= a[i])
            strictly_better = (c[j] < c[i]) or (a[j] > a[i])
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


if not MAIN_EXPERIMENT_LOGS:
    raise RuntimeError('Jalankan eksperimen utama sebelum analisis statistik.')

POLICY_LABELS = [
    'Full Evaluation',
    'BACS (Usulan v3)',
    'Successive Halving',
    'Random Subset',
    'Staged v2 (Bonferroni)',
]
lookup: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {p: {} for p in POLICY_LABELS}
for row in MAIN_EXPERIMENT_LOGS:
    lookup[row['policy']][(row['task'], int(row['seed']))] = row

common_keys = sorted(
    set.intersection(*[set(lookup[p].keys()) for p in POLICY_LABELS])
)
if not common_keys:
    raise RuntimeError('Tidak ada pasangan (task, seed) lengkap untuk kelima kebijakan.')

task_clusters = np.asarray([k[0] for k in common_keys])
unique_tasks = sorted(set(task_clusters.tolist()))


def policy_values(policy: str, field: str) -> np.ndarray:
    return np.asarray([lookup[policy][k][field] for k in common_keys], dtype=np.float64)


def paired_effect(
    name: str,
    field: str,
    policy_a: str,
    policy_b: str,
    alternative: str,
) -> Dict[str, Any]:
    a_vals = policy_values(policy_a, field)
    b_vals = policy_values(policy_b, field)
    diffs = a_vals - b_vals
    ci95 = cluster_bootstrap_ci(diffs, task_clusters, alpha=0.05)
    ci90 = cluster_bootstrap_ci(diffs, task_clusters, alpha=0.10)
    per_task = {
        t: {
            'mean_diff': float(np.mean(diffs[task_clusters == t])),
            'n': int(np.sum(task_clusters == t)),
        }
        for t in unique_tasks
    }
    task_means = [per_task[t]['mean_diff'] for t in unique_tasks]
    return {
        'name': name,
        'metric': field,
        'policy_a': policy_a,
        'policy_b': policy_b,
        'alternative': alternative,
        'n_pairs': len(diffs),
        'mean_a': float(np.mean(a_vals)),
        'mean_b': float(np.mean(b_vals)),
        'mean_diff': float(np.mean(diffs)),
        'median_diff': float(np.median(diffs)),
        'sd_diff': float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        'ci95_cluster_bootstrap': [ci95[0], ci95[1]],
        'ci90_cluster_bootstrap': [ci90[0], ci90[1]],
        'signflip_p_seed_pairs': sign_flip_pvalue(diffs, alternative=alternative),
        'signflip_p_task_means': sign_flip_pvalue(task_means, alternative=alternative),
        'primary_inference_unit': 'task mean (seed observations are nested within task)',
        'task_means': task_means,
        'per_task': per_task,
    }


# --- Tiga uji primer v3 ---
h1 = paired_effect(
    'H1_time_bacs_vs_full', 'total_adapt_time_sec',
    'BACS (Usulan v3)', 'Full Evaluation', 'less',
)

# H2 non-inferiority: raw difference + margin; test on shifted diffs.
em_bacs = policy_values('BACS (Usulan v3)', 'strict_em')
em_full = policy_values('Full Evaluation', 'strict_em')
raw_em_diffs = em_bacs - em_full
raw_em_ci95 = cluster_bootstrap_ci(raw_em_diffs, task_clusters, alpha=0.05)
raw_em_ci90 = cluster_bootstrap_ci(raw_em_diffs, task_clusters, alpha=0.10)
shifted_em_diffs = raw_em_diffs + NON_INFERIORITY_DELTA
em_per_task = {
    t: {
        'mean_diff': float(np.mean(raw_em_diffs[task_clusters == t])),
        'n': int(np.sum(task_clusters == t)),
    }
    for t in unique_tasks
}
task_em_means = [em_per_task[t]['mean_diff'] for t in unique_tasks]
task_em_shifted = [m + NON_INFERIORITY_DELTA for m in task_em_means]
h2 = {
    'name': 'H2_EM_non_inferiority_bacs_vs_full',
    'metric': 'strict_em',
    'policy_a': 'BACS (Usulan v3)',
    'policy_b': 'Full Evaluation',
    'alternative': 'greater_than_minus_delta',
    'n_pairs': len(raw_em_diffs),
    'mean_a': float(np.mean(em_bacs)),
    'mean_b': float(np.mean(em_full)),
    'mean_diff_raw': float(np.mean(raw_em_diffs)),
    'median_diff_raw': float(np.median(raw_em_diffs)),
    'margin_delta': NON_INFERIORITY_DELTA,
    'mean_shifted_diff': float(np.mean(shifted_em_diffs)),
    'ci95_cluster_bootstrap_raw': [raw_em_ci95[0], raw_em_ci95[1]],
    'ci90_cluster_bootstrap_raw': [raw_em_ci90[0], raw_em_ci90[1]],
    'noninferiority_ci90_lower_bound_raw_points': float(raw_em_ci90[0]),
    'noninferiority_margin_clearance_points': float(raw_em_ci90[0] + NON_INFERIORITY_DELTA),
    'primary_inference_unit': 'task mean (seed observations are nested within task)',
    'signflip_p_noninf_seed_pairs': sign_flip_pvalue(shifted_em_diffs, alternative='greater'),
    'signflip_p_noninf_task_means': sign_flip_pvalue(task_em_shifted, alternative='greater'),
    'task_means_raw': task_em_means,
    'per_task': em_per_task,
}

h3 = paired_effect(
    'H3_elim_error_bacs_vs_sh', 'elim_error',
    'BACS (Usulan v3)', 'Successive Halving', 'less',
)

# Primary inference is at the task level. The 36 seed-pair p-values are retained
# as a sensitivity description, but seeds are nested within only six tasks and
# must not be treated as 36 independent units for Holm correction.
primary_pvals = [
    h1['signflip_p_task_means'],
    h2['signflip_p_noninf_task_means'],
    h3['signflip_p_task_means'],
]
primary_holm = holm_adjust(primary_pvals)
primary_tests = [h1, h2, h3]
for item, p_holm in zip(primary_tests, primary_holm):
    item['holm_p_primary_family_task_level'] = p_holm
    if item['name'].startswith('H1'):
        supported = (p_holm < ALPHA_STAT) and (item['mean_diff'] < 0)
    elif item['name'].startswith('H2'):
        supported = (
            (p_holm < ALPHA_STAT)
            and (item['ci90_cluster_bootstrap_raw'][0] > -NON_INFERIORITY_DELTA)
        )
    else:
        supported = (p_holm < ALPHA_STAT) and (item['mean_diff'] < 0)
    item['supported_at_alpha_005_holm'] = bool(supported)

# --- Ringkasan biaya total per kebijakan ---
# Catatan: baseline memakai CMA budget tetap 64 (protokol v2); BACS memakai
# sisa anggaran tetapi tidak melebihi 64. Karena itu total biaya antar-kebijakan
# memang berbeda dan perbedaan itulah yang diuji, bukan diseimbangkan.
cost_summary: Dict[str, Any] = {}
for p in POLICY_LABELS:
    cost_summary[p] = {
        'n': int(len(lookup[p])),
        'mean_sel_evals': float(np.mean(policy_values(p, 'sel_evals'))),
        'mean_warmstart_evals': float(np.mean(policy_values(p, 'warmstart_evals'))),
        'mean_opt_evals': float(np.mean(policy_values(p, 'opt_evals'))),
        'mean_total_evals': float(np.mean(policy_values(p, 'total_evals'))),
        'mean_total_time_sec': float(np.mean(policy_values(p, 'total_adapt_time_sec'))),
        'mean_strict_em': float(np.mean(policy_values(p, 'strict_em'))),
        'mean_relaxed_em': float(np.mean(policy_values(p, 'relaxed_em'))),
        'mean_elim_error': float(np.mean(policy_values(p, 'elim_error'))),
        'mean_cma_budget_allocated': float(np.mean(policy_values(p, 'cma_budget_allocated'))),
        'mean_cma_budget_used': float(np.mean(policy_values(p, 'cma_budget_used'))),
        'early_stop_rate': float(np.mean(policy_values(p, 'cma_early_stopped'))),
    }

# Sebaran total evaluasi antar-kebijakan (diharapkan > 0; BACS harus < Full).
mean_total_evals = {p: v['mean_total_evals'] for p, v in cost_summary.items()}
total_eval_spread_pct = (
    (max(mean_total_evals.values()) - min(mean_total_evals.values()))
    / max(1.0, np.mean(list(mean_total_evals.values()))) * 100.0
)

# --- Pareto frontier pada level pasangan (task, seed) ---
pareto_counts = {p: 0 for p in POLICY_LABELS}
for k in common_keys:
    costs = [lookup[p][k]['total_evals'] for p in POLICY_LABELS]
    accs = [lookup[p][k]['strict_em'] for p in POLICY_LABELS]
    for idx in pareto_frontier_indices(costs, accs):
        pareto_counts[POLICY_LABELS[idx]] += 1

# --- Analisis sekunder: semua pasangan kebijakan x metrik ---
secondary_rows: List[Dict[str, Any]] = []
pair_specs = [
    ('BACS (Usulan v3)', 'Full Evaluation'),
    ('BACS (Usulan v3)', 'Successive Halving'),
    ('BACS (Usulan v3)', 'Random Subset'),
    ('BACS (Usulan v3)', 'Staged v2 (Bonferroni)'),
    ('Successive Halving', 'Full Evaluation'),
    ('Staged v2 (Bonferroni)', 'Full Evaluation'),
    ('Random Subset', 'Full Evaluation'),
    ('Successive Halving', 'Random Subset'),
]
secondary_fields = ['total_adapt_time_sec', 'total_evals', 'strict_em', 'relaxed_em', 'elim_error']
for pa, pb in pair_specs:
    for field in secondary_fields:
        eff = paired_effect(f'{pa} vs {pb}: {field}', field, pa, pb, 'two-sided')
        secondary_rows.append({
            'comparison': f'{pa} vs {pb}',
            'metric': field,
            'mean_a': eff['mean_a'],
            'mean_b': eff['mean_b'],
            'mean_diff_a_minus_b': eff['mean_diff'],
            'ci95_low': eff['ci95_cluster_bootstrap'][0],
            'ci95_high': eff['ci95_cluster_bootstrap'][1],
            'signflip_p_seed_pairs': eff['signflip_p_seed_pairs'],
            'signflip_p_task_means': eff['signflip_p_task_means'],
            'note': 'secondary/exploratory; no multiplicity correction',
        })
secondary_df = pd.DataFrame(secondary_rows)
secondary_df.to_csv(OUTPUT_DIR / 'secondary_tests_v3.csv', index=False)

# --- McNemar item-level strict EM dari prediksi mentah ---
def load_strict_predictions(policy: str) -> Dict[Tuple[str, int, str], bool]:
    out: Dict[Tuple[str, int, str], bool] = {}
    for row in MAIN_EXPERIMENT_LOGS:
        if row['policy'] != policy:
            continue
        path = OUTPUT_DIR / row['prediction_file']
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                out[(row['task'], int(row['seed']), rec['id'])] = bool(rec['strict_correct'])
    return out


def exact_mcnemar(pairs: Sequence[Tuple[bool, bool]]) -> Dict[str, Any]:
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if (not a) and b)
    discordant = a_only + b_only
    if discordant == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(a_only, discordant, 0.5).pvalue)
    return {
        'n_items': len(pairs),
        'a_only_correct': a_only,
        'b_only_correct': b_only,
        'n_discordant': discordant,
        'mcnemar_exact_p_two_sided': pval,
    }


pred_maps = {p: load_strict_predictions(p) for p in POLICY_LABELS}
mcnemar_results: Dict[str, Any] = {}
bacs_map = pred_maps['BACS (Usulan v3)']
for other in ['Full Evaluation', 'Successive Halving', 'Random Subset', 'Staged v2 (Bonferroni)']:
    other_map = pred_maps[other]
    common_item_keys = sorted(set(bacs_map).intersection(set(other_map)))
    paired = [(bacs_map[k], other_map[k]) for k in common_item_keys]
    overall = exact_mcnemar(paired)
    per_task = {
        t: exact_mcnemar([
            (bacs_map[k], other_map[k]) for k in common_item_keys if k[0] == t
        ])
        for t in unique_tasks
    }
    mcnemar_results[f'BACS (Usulan v3) vs {other}'] = {
        **overall,
        'per_task': per_task,
    }

hypothesis_payload = {
    'run_signature': RUN_SIGNATURE,
    'analysis_version': 'v3-task-cluster-corrected',
    'primary_inference_unit': 'task mean; task-seed rows are nested observations',
    'alpha': ALPHA_STAT,
    'noninferiority_delta_points': NON_INFERIORITY_DELTA,
    'n_task_seed_pairs': len(common_keys),
    'n_tasks': len(unique_tasks),
    'cost_summary': cost_summary,
    'total_eval_spread_pct': float(total_eval_spread_pct),
    'pareto_frontier_counts': pareto_counts,
    'primary': {item['name']: item for item in primary_tests},
    'primary_holm_order_task_level': [
        item['name'] for item in sorted(primary_tests, key=lambda x: x['holm_p_primary_family_task_level'])
    ],
    'secondary_comparisons_csv': 'secondary_tests_v3.csv',
    'item_level_mcnemar_strict_em': mcnemar_results,
    'caveats': [
        f'Only {len(unique_tasks)} tasks; task-level sign-flip p-values are discrete and underpowered.',
        'Support sets overlap across seeds; seed-level inference is conditional on these data.',
        'Elimination error is agreement with Full top-8, not an oracle composition optimum.',
        'Non-inferiority CI is conservatively based on 90% two-sided cluster bootstrap raw differences.',
        'Baselines use a fixed 64-iteration CMA budget (v2 protocol); BACS may use the remaining budget up to 64, so BACS total cost is bounded by Full.',
        'Warm-start support evaluations are included in optimization cost and total adaptation time.',
        'Early-stop can reduce actual spend below the allocated budget; allocated vs used budget is reported separately.',
    ],
}
with (OUTPUT_DIR / 'hypothesis_tests_v3.json').open('w', encoding='utf-8') as f:
    json.dump(hypothesis_payload, f, ensure_ascii=False, indent=2)

print('=' * 95)
print(f'LAPORAN UJI PRIMER v3 (alpha={ALPHA_STAT}; Holm pada {len(unique_tasks)} task means; '
      f'N_pairs={len(common_keys)}, tasks={len(unique_tasks)})')
print('=' * 95)
print('1. H1 — Waktu adaptasi BACS < Full')
print(f"   Mean diff: {h1['mean_diff']:+.2f}s | 95% cluster CI [{h1['ci95_cluster_bootstrap'][0]:+.2f}, {h1['ci95_cluster_bootstrap'][1]:+.2f}]")
print(f"   p task means: {h1['signflip_p_task_means']:.4g} | Holm p (task-level): {h1['holm_p_primary_family_task_level']:.4g}")
print(f"   Didukung (Holm<0.05)? {h1['supported_at_alpha_005_holm']}\n")

print('2. H2 — Non-inferioritas strict EM BACS vs Full')
print(f"   Raw mean diff: {h2['mean_diff_raw']:+.2f} poin (BACS {h2['mean_a']:.2f}% vs Full {h2['mean_b']:.2f}%)")
print(f"   Margin delta: {NON_INFERIORITY_DELTA:.2f} | 90% cluster CI raw [{h2['ci90_cluster_bootstrap_raw'][0]:+.2f}, {h2['ci90_cluster_bootstrap_raw'][1]:+.2f}]")
print(f"   Lower-bound vs -delta: {h2['ci90_cluster_bootstrap_raw'][0]:+.2f} > {-NON_INFERIORITY_DELTA:.2f}? {h2['ci90_cluster_bootstrap_raw'][0] > -NON_INFERIORITY_DELTA}")
print(f"   p noninf task means: {h2['signflip_p_noninf_task_means']:.4g} | Holm p (task-level): {h2['holm_p_primary_family_task_level']:.4g}")
print(f"   Didukung (Holm<0.05 & CI90 lower > -delta)? {h2['supported_at_alpha_005_holm']}\n")

print('3. H3 — Elimination error BACS < SH')
print(f"   Mean diff: {h3['mean_diff']:+.4f} | 95% cluster CI [{h3['ci95_cluster_bootstrap'][0]:+.4f}, {h3['ci95_cluster_bootstrap'][1]:+.4f}]")
print(f"   p task means: {h3['signflip_p_task_means']:.4g} | Holm p (task-level): {h3['holm_p_primary_family_task_level']:.4g}")
print(f"   Didukung (Holm<0.05)? {h3['supported_at_alpha_005_holm']}\n")

print('Ringkasan biaya total (rata-rata):')
for p in POLICY_LABELS:
    s = cost_summary[p]
    print(f"   {p:<30} sel={s['mean_sel_evals']:>6.0f} + warm={s['mean_warmstart_evals']:>4.0f} + "
          f"cma={s['mean_opt_evals']:>6.0f} = {s['mean_total_evals']:>7.0f} | "
          f"time={s['mean_total_time_sec']:>6.2f}s | strict={s['mean_strict_em']:>5.2f}% | "
          f"err={s['mean_elim_error']:.4f} | early_stop={s['early_stop_rate']:.2f}")
print(f"   Spread total evaluasi antar-kebijakan: {total_eval_spread_pct:.2f}%")
print(f"   Pareto frontier counts: {pareto_counts}")

print('\nMcNemar item-level strict EM (BACS vs lainnya):')
for comp, res in mcnemar_results.items():
    print(f"   {comp}: n={res['n_items']}, discordant={res['n_discordant']} "
          f"(BACS only={res['a_only_correct']}, other only={res['b_only_correct']}), "
          f"p={res['mcnemar_exact_p_two_sided']:.4g}")
print('=' * 95)
