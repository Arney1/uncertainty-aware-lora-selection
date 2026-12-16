#!/usr/bin/env python3
"""CPU smoke test for the v3 analysis/export cells using synthetic logs.

This does not touch a GPU or real data. It catches runtime errors in the
hypothesis, summary, and export cells before a Colab run.
"""
import csv
import itertools
import json
import math
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks' / 'colab_experiment_v3.ipynb'
POLICIES = ['Full Evaluation', 'BACS (Usulan v3)', 'Successive Halving', 'Random Subset', 'Staged v2 (Bonferroni)']
TASKS = [f'task_{i}' for i in range(6)]
SEEDS = [42, 100, 2025, 777, 999, 1234]
N_TEST = 40

POLICY_EFFECT = {
    'Full Evaluation': {'time': 109.0, 'em': 42.8, 'opt': 64},
    'BACS (Usulan v3)': {'time': 70.0, 'em': 43.5, 'opt': 96},
    'Successive Halving': {'time': 84.6, 'em': 43.4, 'opt': 108},
    'Random Subset': {'time': 56.6, 'em': 41.6, 'opt': 128},
    'Staged v2 (Bonferroni)': {'time': 114.2, 'em': 44.6, 'opt': 80},
}


def cell_sources() -> List[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def make_logs(output_dir: Path) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(0)
    logs: List[Dict[str, Any]] = []
    pred_dir = output_dir / 'predictions_v3'
    pred_dir.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        for seed in SEEDS:
            for policy in POLICIES:
                eff = POLICY_EFFECT[policy]
                sel = 0 if policy == 'Random Subset' else (2048 if policy == 'Full Evaluation' else 1000)
                opt = eff['opt'] * 32
                strict = float(np.clip(eff['em'] + rng.normal(0, 2.0), 0, 100))
                pred_path = pred_dir / f'{task}__{seed}__{policy}.jsonl'
                with pred_path.open('w', encoding='utf-8') as f:
                    for item in range(N_TEST):
                        correct = bool(rng.random() < strict / 100.0)
                        f.write(json.dumps({'id': f'{task}_{item}', 'strict_correct': correct}) + '\n')
                logs.append({
                    'task': task, 'seed': seed, 'policy': policy,
                    'sel_evals': sel, 'warmstart_evals': 64, 'opt_evals': opt,
                    'total_evals': sel + 64 + opt,
                    'total_eval_ratio_pct': (sel + 64 + opt) / 4096 * 100,
                    'total_adapt_time_sec': eff['time'] + rng.normal(0, 1.0),
                    'elim_error': 0.0 if policy == 'Full Evaluation' else rng.uniform(0, 0.2),
                    'strict_em': strict, 'relaxed_em': strict,
                    'uniform_strict_em': strict - 5.0,
                    'cma_budget_allocated': eff['opt'], 'cma_budget_used': eff['opt'],
                    'cma_early_stopped': False,
                    'peak_vram_overall_mb': 2050.0,
                    'prediction_file': str(pred_path.relative_to(output_dir)),
                })
    return logs


def main() -> int:
    sources = cell_sources()
    analysis_src = next(s for s in sources if 'def pareto_frontier_indices' in s)
    summary_src = next(s for s in sources if 'policy_order_summary = [' in s)
    export_src = next(s for s in sources if 'def _csv_safe' in s)

    tmp = Path(tempfile.mkdtemp(prefix='v3_smoke_', dir='/tmp/opencode'))
    output_dir = tmp / 'results_v3'
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = make_logs(output_dir)

    ns: Dict[str, Any] = {
        'Any': Any, 'Dict': Dict, 'List': List, 'Sequence': Sequence, 'Tuple': Tuple,
        'np': np, 'pd': pd, 'plt': plt, 'stats': stats, 'json': json, 'csv': csv,
        'itertools': itertools, 'math': math, 'sys': sys, 'Path': Path,
        'MAIN_EXPERIMENT_LOGS': logs,
        'BASELINE_LOGS': [
            {'task': t, 'seed': s, 'baseline_type': 'base_no_adapter', 'strict_em': 30.0, 'relaxed_em': 30.0}
            for t in TASKS for s in SEEDS
        ],
        'BUDGET_ABLATION_LOGS': [],
        'BUDGET_ABLATION_PATH': output_dir / 'budget_ablation_v3.jsonl',
        'METHOD_ABLATION_LOGS': [
            {
                'task': TASKS[0], 'seed': SEEDS[0], 'variant': 'BACS penuh',
                'tau': 0.05, 'warm_start_enabled': True, 'early_stop_enabled': True,
                'sel_evals': 1000, 'warmstart_evals': 64, 'opt_evals': 2048,
                'total_evals': 3112, 'selection_time_sec': 20.0,
                'warmstart_time_sec': 2.0, 'opt_time_sec': 55.0,
                'total_adapt_time_sec': 77.0, 'strict_em': 43.0,
                'relaxed_em': 43.0, 'elim_error': 0.1,
            }
        ],
        'METHOD_ABLATION_PATH': output_dir / 'method_ablation_v3.jsonl',
        'OUTPUT_DIR': output_dir,
        'PREDICTIONS_DIR': output_dir / 'predictions_v3',
        'TRACES_DIR': output_dir / 'traces_v3',
        'CHECKPOINT_PATH': output_dir / 'main.jsonl',
        'BASELINE_PATH': output_dir / 'baselines.jsonl',
        'RUN_SIGNATURE': 'smoke', 'RUN_VERSION': 'v3-smoke', 'RUN_CONFIG': {},
        'ALPHA_STAT': 0.05, 'NON_INFERIORITY_DELTA': 5.0,
        'ACTIVE_TASKS': TASKS, 'ACTIVE_SEEDS': SEEDS,
        'GPU_NAME': 'synthetic', 'GPU_TOTAL_VRAM_GB': 14.56,
        'VRAM_REPORT_BUDGET_MB': 8192, 'GIT_COMMIT': None,
        'BASE_MODEL_COMMIT': 'synthetic', 'BBH_COMMITS': {t: 'synthetic' for t in TASKS},
        'DATASET_FINGERPRINT': 'synthetic', 'CANDIDATE_MANIFEST_HASH': 'synthetic',
        'CANDIDATE_REPO_IDS': [], 'PACKAGE_VERSIONS': {},
        'torch': types.SimpleNamespace(__version__='synthetic'),
    }
    exec(compile(analysis_src, '<cell21>', 'exec'), ns)
    exec(compile(summary_src, '<cell23>', 'exec'), ns)
    exec(compile(export_src, '<cell24>', 'exec'), ns)

    required = [
        'secondary_tests_v3.csv', 'hypothesis_tests_v3.json', 'main_experiment_v3.csv',
        'summary_table_v3.csv', 'per_task_summary_v3.csv', 'summary_v3.json',
        'method_ablation_v3.csv',
    ]
    missing = [name for name in required if not (output_dir / name).exists()]
    assert not missing, f'missing outputs: {missing}'
    payload = json.loads((output_dir / 'hypothesis_tests_v3.json').read_text())
    assert payload['analysis_version'] == 'v3-task-cluster-corrected'
    assert payload['primary_inference_unit'] == 'task mean; task-seed rows are nested observations'
    assert payload['n_task_seed_pairs'] == len(TASKS) * len(SEEDS)
    summary = json.loads((output_dir / 'summary_v3.json').read_text())
    assert summary['method_ablation_rows'] == 1
    assert set(payload['primary']) == {
        'H1_time_bacs_vs_full', 'H2_EM_non_inferiority_bacs_vs_full', 'H3_elim_error_bacs_vs_sh'
    }
    assert all('holm_p_primary_family_task_level' in item for item in payload['primary'].values())
    print('v3 analysis/export smoke test passed.')
    print(f'Outputs in {output_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
