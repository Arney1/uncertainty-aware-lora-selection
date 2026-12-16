policy_order_summary = [
    'Full Evaluation',
    'BACS (Usulan v3)',
    'Successive Halving',
    'Random Subset',
    'Staged v2 (Bonferroni)',
]

summary_table: List[Dict[str, Any]] = []
mean_full_time = float(np.mean(policy_values('Full Evaluation', 'total_adapt_time_sec')))
mean_full_em = float(np.mean(policy_values('Full Evaluation', 'strict_em')))
mean_full_total_eval = float(np.mean(policy_values('Full Evaluation', 'total_evals')))

print('=' * 160)
print(
    f"{'KEBIJAKAN':<30} | {'SEL EVAL':<9} | {'WARM':<6} | {'CMA EVAL':<9} | {'TOTAL EVAL':<12} | "
    f"{'TIME (HEMAT)':<20} | {'ERR':<8} | {'STRICT EM':<18} | {'RELAXED':<8} | {'VRAM MAX':<10}"
)
print('-' * 160)

for p_name in policy_order_summary:
    rows = [r for r in MAIN_EXPERIMENT_LOGS if r['policy'] == p_name]
    vals_sel = np.asarray([r['sel_evals'] for r in rows], dtype=float)
    vals_warm = np.asarray([r['warmstart_evals'] for r in rows], dtype=float)
    vals_opt = np.asarray([r['opt_evals'] for r in rows], dtype=float)
    vals_total = np.asarray([r['total_evals'] for r in rows], dtype=float)
    vals_ratio = np.asarray([r['total_eval_ratio_pct'] for r in rows], dtype=float)
    vals_time = np.asarray([r['total_adapt_time_sec'] for r in rows], dtype=float)
    vals_err = np.asarray([r['elim_error'] for r in rows], dtype=float)
    vals_em = np.asarray([r['strict_em'] for r in rows], dtype=float)
    vals_relaxed = np.asarray([r['relaxed_em'] for r in rows], dtype=float)
    vals_uniform = [r['uniform_strict_em'] for r in rows if r.get('uniform_strict_em') is not None]
    vals_vram = np.asarray([r['peak_vram_overall_mb'] for r in rows], dtype=float)
    vals_b_used = np.asarray([r['cma_budget_used'] for r in rows], dtype=float)
    row_tasks = np.asarray([r['task'] for r in rows])

    em_ci = cluster_bootstrap_ci(vals_em, row_tasks, alpha=0.05)
    time_ci = cluster_bootstrap_ci(vals_time, row_tasks, alpha=0.05)
    m_sel = float(np.mean(vals_sel))
    m_warm = float(np.mean(vals_warm))
    m_opt = float(np.mean(vals_opt))
    m_total = float(np.mean(vals_total))
    m_ratio = float(np.mean(vals_ratio))
    m_time = float(np.mean(vals_time))
    m_save = ((mean_full_time - m_time) / mean_full_time) * 100.0
    m_err = float(np.mean(vals_err))
    m_em = float(np.mean(vals_em))
    m_relaxed = float(np.mean(vals_relaxed))
    m_uniform = float(np.mean(vals_uniform)) if vals_uniform else None
    max_vram = float(np.max(vals_vram))

    entry = {
        'policy': p_name,
        'n_rows': len(rows),
        'sel_eval_mean': m_sel,
        'warmstart_eval_mean': m_warm,
        'opt_eval_mean': m_opt,
        'total_eval_mean': m_total,
        'total_eval_ratio_pct_mean': m_ratio,
        'adapt_time_mean_sec': m_time,
        'adapt_time_ci95_low': time_ci[0],
        'adapt_time_ci95_high': time_ci[1],
        'time_saving_pct_vs_full': m_save,
        'elim_error_mean': m_err,
        'strict_em_mean': m_em,
        'strict_em_ci95_low': em_ci[0],
        'strict_em_ci95_high': em_ci[1],
        'relaxed_em_mean': m_relaxed,
        'uniform_strict_em_mean': m_uniform,
        'cma_budget_used_mean': float(np.mean(vals_b_used)),
        'peak_vram_max_mb': max_vram,
    }
    summary_table.append(entry)
    uniform_str = f'{m_uniform:>6.2f}%' if m_uniform is not None else '   n/a'
    print(
        f"{p_name:<30} | "
        f"{m_sel:>7.0f}  | {m_warm:>5.0f} | {m_opt:>7.0f}  | {m_total:>6.0f} ({m_ratio:>5.1f}%) | "
        f"{m_time:>6.2f}s ({m_save:>+5.1f}%)   | "
        f"{m_err:>6.3f}  | "
        f"{m_em:>5.2f}% [{em_ci[0]:>4.1f},{em_ci[1]:>4.1f}] | "
        f"{m_relaxed:>6.2f}%  | {max_vram:>7.1f} MB"
    )
print('=' * 160)

# Ringkasan per tugas x kebijakan
per_task_rows: List[Dict[str, Any]] = []
for task_name in ACTIVE_TASKS:
    for p_name in policy_order_summary:
        rows = [
            r for r in MAIN_EXPERIMENT_LOGS
            if r['policy'] == p_name and r['task'] == task_name
        ]
        if not rows:
            continue
        per_task_rows.append({
            'task': task_name,
            'policy': p_name,
            'n_seeds': len(rows),
            'sel_eval_mean': float(np.mean([r['sel_evals'] for r in rows])),
            'warmstart_eval_mean': float(np.mean([r['warmstart_evals'] for r in rows])),
            'opt_eval_mean': float(np.mean([r['opt_evals'] for r in rows])),
            'total_eval_mean': float(np.mean([r['total_evals'] for r in rows])),
            'adapt_time_mean_sec': float(np.mean([r['total_adapt_time_sec'] for r in rows])),
            'elim_error_mean': float(np.mean([r['elim_error'] for r in rows])),
            'strict_em_mean': float(np.mean([r['strict_em'] for r in rows])),
            'relaxed_em_mean': float(np.mean([r['relaxed_em'] for r in rows])),
            'uniform_strict_em_mean': (
                float(np.mean([r['uniform_strict_em'] for r in rows]))
                if all(r.get('uniform_strict_em') is not None for r in rows) else None
            ),
        })
per_task_df = pd.DataFrame(per_task_rows)
print('\nRingkasan strict EM per tugas (%):')
if not per_task_df.empty:
    print(per_task_df.pivot(index='task', columns='policy', values='strict_em_mean').round(2).to_string())

print('\nBaseline per task-seed (jika tersedia):')
if BASELINE_LOGS:
    base_df = pd.DataFrame(BASELINE_LOGS)
    for bt in ['base_no_adapter', 'best_single_full_support']:
        sub = base_df[base_df['baseline_type'] == bt]
        if not sub.empty:
            print(f"  {bt:<30}: strict EM mean = {sub['strict_em'].mean():.2f}%, relaxed = {sub['relaxed_em'].mean():.2f}%")
    print(f"  {'Full Evaluation (komposisi CMA)':<30}: strict EM mean = {mean_full_em:.2f}%")
    print(f"  {'Full Evaluation total eval mean':<30}: {mean_full_total_eval:.0f}")

# Visualisasi: 3 panel
fig, axes = plt.subplots(1, 3, figsize=(20, 5.6))
colors = ['#c0392b', '#2980b9', '#27ae60', '#f39c12', '#7f8c8d']
short_labels = ['Full', 'BACS', 'SH', 'Random', 'Staged v2']
x = np.arange(len(summary_table))

sel_vals = [s['sel_eval_mean'] for s in summary_table]
opt_vals = [s['opt_eval_mean'] for s in summary_table]
warm_vals = [s['warmstart_eval_mean'] for s in summary_table]
axes[0].bar(x, sel_vals, color=colors, edgecolor='black', label='Seleksi')
axes[0].bar(x, warm_vals, bottom=sel_vals, color=colors, alpha=0.7, edgecolor='black', label='Warm-start')
axes[0].bar(x, opt_vals, bottom=np.asarray(sel_vals) + np.asarray(warm_vals),
            color=colors, alpha=0.4, edgecolor='black', hatch='//', label='Optimasi CMA')
axes[0].set_xticks(x)
axes[0].set_xticklabels(short_labels, rotation=15)
axes[0].set_ylabel('Forward-pass')
axes[0].set_title('Biaya total: seleksi + optimasi', fontweight='bold')
axes[0].legend(fontsize=8)
axes[0].grid(axis='y', linestyle='--', alpha=0.5)

for s, col, lbl in zip(summary_table, colors, short_labels):
    axes[1].scatter(
        s['total_eval_mean'], s['strict_em_mean'], color=col, s=200,
        edgecolors='black', label=f"{lbl} ({s['adapt_time_mean_sec']:.1f}s)",
    )
axes[1].set_title('Pareto biaya total vs strict EM', fontweight='bold')
axes[1].set_xlabel('Rata-rata total forward-pass (seleksi + optimasi)')
axes[1].set_ylabel('Strict EM (%)')
axes[1].legend(loc='best', fontsize=8)
axes[1].grid(True, linestyle='--', alpha=0.5)

axes[2].bar(x, [s['adapt_time_mean_sec'] for s in summary_table], color=colors, edgecolor='black')
axes[2].set_xticks(x)
axes[2].set_xticklabels(short_labels, rotation=15)
axes[2].set_ylabel('Durasi wall-clock (detik)')
axes[2].set_title('Waktu adaptasi total', fontweight='bold')
axes[2].grid(axis='y', linestyle='--', alpha=0.5)
for i, s in enumerate(summary_table):
    axes[2].text(
        i, s['adapt_time_mean_sec'],
        f"{s['adapt_time_mean_sec']:.1f}s\n({s['time_saving_pct_vs_full']:+.1f}%)",
        ha='center', va='bottom', fontsize=8,
    )

plt.tight_layout()
plt.show()
