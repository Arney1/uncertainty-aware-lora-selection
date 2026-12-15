#!/usr/bin/env python3
"""CPU checks for v3 pure functions extracted from the notebook.

No GPU, torch model, or dataset is required. Run:
    python scripts/check_v3_pure.py
"""
import ast
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks' / 'colab_experiment_v3.ipynb'


def _cell_sources() -> List[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def _extract_block(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    return source[start:end]


def _extract_function(source: str, name: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f'function {name} not found')


def main() -> int:
    sources = _cell_sources()
    pure_source = next(s for s in sources if '# V3 PURE FUNCTIONS' in s)
    pure_block = _extract_block(
        pure_source,
        '# V3 PURE FUNCTIONS',
        '# ==============================================================================\n# KEBIJAKAN SELEKSI (GPU)',
    )
    analysis_source = next(s for s in sources if 'def pareto_frontier_indices' in s)

    namespace: Dict[str, Any] = {
        'np': np,
        'math': math,
        'Dict': Dict,
        'List': List,
        'Sequence': Sequence,
        'Tuple': Tuple,
    }
    exec(compile(pure_block, '<v3-pure>', 'exec'), namespace)
    exec(
        compile(_extract_function(analysis_source, 'pareto_frontier_indices'), '<pareto>', 'exec'),
        namespace,
    )

    # 1. Bootstrap top-k probability separates clearly bad candidates.
    history = {}
    for i in range(16):
        base = 1.0 if i < 8 else 5.0
        history[i] = [base + 0.01 * j for j in range(8)]
    probs = namespace['bootstrap_topk_probability'](
        history, list(range(16)), 8, 8, 200, np.random.default_rng(0)
    )
    assert all(probs[i] > 0.95 for i in range(8)), probs
    assert all(probs[i] < 0.05 for i in range(8, 16)), probs

    # 2. Survivors always include the mean top-k and drop clear losers.
    survivors, probs2 = namespace['bacs_survivors'](
        history, list(range(16)), 8, 8, 0.05, 200, np.random.default_rng(1)
    )
    assert set(range(8)).issubset(set(survivors)), survivors
    assert not (set(range(8, 16)) & set(survivors)), survivors

    # 3. Budget allocation respects the remaining budget and clip bounds.
    alloc = namespace['allocate_cma_budget']
    assert alloc(4096, 2048, 32) == 64
    assert alloc(4096, 0, 32) == 64
    assert alloc(4096, 4000, 32) == 8
    assert alloc(4096, 3000, 32) == 34

    # 4. Warm start picks one-hot only when it beats uniform on support.
    warm = namespace['pick_warm_start_weights']
    w_single = warm(3, 1, uniform_loss=2.0, single_loss=1.5)
    assert np.allclose(w_single, [0.0, 1.0, 0.0]), w_single
    w_uniform = warm(3, 1, uniform_loss=1.0, single_loss=1.5)
    assert np.allclose(w_uniform, [1 / 3, 1 / 3, 1 / 3]), w_uniform

    # 5. Pareto frontier keeps the cheapest and the undominated point.
    pareto = namespace['pareto_frontier_indices']
    assert set(pareto([10, 20, 30], [50, 60, 60])) == {0, 1}
    assert pareto([10, 10], [50, 60]) == [1]
    assert set(pareto([10, 20, 30], [90, 80, 70])) == {0}

    print('v3 pure-function checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
