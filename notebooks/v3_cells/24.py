def _csv_safe(value: Any) -> Any:
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_rows_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_safe(row.get(k)) for k in fieldnames})


if MAIN_EXPERIMENT_LOGS:
    results_csv = OUTPUT_DIR / 'main_experiment_v3.csv'
    write_rows_csv(results_csv, MAIN_EXPERIMENT_LOGS)
    if BUDGET_ABLATION_LOGS:
        write_rows_csv(OUTPUT_DIR / 'budget_ablation_v3.csv', BUDGET_ABLATION_LOGS)
    if METHOD_ABLATION_LOGS:
        write_rows_csv(OUTPUT_DIR / 'method_ablation_v3.csv', METHOD_ABLATION_LOGS)
    write_rows_csv(OUTPUT_DIR / 'summary_table_v3.csv', summary_table)
    write_rows_csv(OUTPUT_DIR / 'per_task_summary_v3.csv', per_task_rows)

    baseline_summary = {}
    if BASELINE_LOGS:
        base_df = pd.DataFrame(BASELINE_LOGS)
        for bt, group in base_df.groupby('baseline_type'):
            baseline_summary[str(bt)] = {
                'n': int(len(group)),
                'strict_em_mean': float(group['strict_em'].mean()),
                'relaxed_em_mean': float(group['relaxed_em'].mean()),
            }

    summary_payload = {
        'run_version': RUN_VERSION,
        'run_signature': RUN_SIGNATURE,
        'run_config': RUN_CONFIG,
        'git_commit': GIT_COMMIT,
        'gpu': GPU_NAME,
        'gpu_total_vram_gb': GPU_TOTAL_VRAM_GB,
        'gpu_vram_report_budget_mb': VRAM_REPORT_BUDGET_MB,
        'python': sys.version,
        'torch': torch.__version__,
        'packages': PACKAGE_VERSIONS,
        'base_model_commit': BASE_MODEL_COMMIT,
        'dataset_commits': BBH_COMMITS,
        'dataset_fingerprint': DATASET_FINGERPRINT,
        'candidate_manifest_hash': CANDIDATE_MANIFEST_HASH,
        'candidate_repositories': CANDIDATE_REPO_IDS,
        'baselines': baseline_summary,
        'main_rows': len(MAIN_EXPERIMENT_LOGS),
        'budget_ablation_rows': len(BUDGET_ABLATION_LOGS),
        'method_ablation_rows': len(METHOD_ABLATION_LOGS),
        'baseline_rows': len(BASELINE_LOGS),
        'artifacts': {
            'main_csv': str(results_csv.name),
            'summary_table_csv': 'summary_table_v3.csv',
            'per_task_summary_csv': 'per_task_summary_v3.csv',
            'budget_ablation_csv': 'budget_ablation_v3.csv' if BUDGET_ABLATION_LOGS else None,
            'method_ablation_csv': 'method_ablation_v3.csv' if METHOD_ABLATION_LOGS else None,
            'hypothesis_tests': 'hypothesis_tests_v3.json',
            'secondary_tests_csv': 'secondary_tests_v3.csv',
            'splits': 'splits_v3.json',
            'run_config': 'run_config.json',
            'checkpoint': CHECKPOINT_PATH.name,
            'baseline_checkpoint': BASELINE_PATH.name,
            'budget_ablation_checkpoint': BUDGET_ABLATION_PATH.name if BUDGET_ABLATION_LOGS else None,
            'method_ablation_checkpoint': METHOD_ABLATION_PATH.name if METHOD_ABLATION_LOGS else None,
            'predictions_dir': 'predictions_v3/',
            'traces_dir': 'traces_v3/',
        },
    }
    with (OUTPUT_DIR / 'summary_v3.json').open('w', encoding='utf-8') as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f'CSV utama          : {results_csv}')
    print(f'Ringkasan tabel    : {OUTPUT_DIR / "summary_table_v3.csv"}')
    print(f'Ringkasan per tugas: {OUTPUT_DIR / "per_task_summary_v3.csv"}')
    print(f'Ablation anggaran  : {OUTPUT_DIR / "budget_ablation_v3.csv"}')
    print(f'Ablation metode    : {OUTPUT_DIR / "method_ablation_v3.csv"}')
    print(f'Manifest ringkasan : {OUTPUT_DIR / "summary_v3.json"}')
    print(f'Prediksi mentah    : {PREDICTIONS_DIR}')
    print(f'Jejak optimasi     : {TRACES_DIR}')
else:
    print('Belum ada hasil utama untuk diekspor.')
