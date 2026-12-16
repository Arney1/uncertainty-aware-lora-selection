#!/usr/bin/env python3
"""Zero-shot task-selection pilot for v3 (run on a GPU runtime).

Evaluates the base FLAN-T5-large on all 27 `lukaemon/bbh` configs with a fixed
number of examples and reports base strict EM. Use the output to pre-register
two additional tasks whose base accuracy is neither floor nor ceiling.

Eligibility is fixed by the v3 design: a task needs at least
`n_seeds * n_test_per_seed` items (6 * 40 = 240) so that the per-seed test folds
can be disjoint. Three BBH configs are below that bound and are therefore
excluded regardless of their pilot accuracy:
`penguins_in_a_table` (146), `snarks` (178), `causal_judgement` (187).

Example:
    python scripts/select_tasks_v3.py --n 32 --out task_selection_pilot.json

Re-rank an existing pilot JSON without touching the GPU (fetches only dataset
metadata, not the examples):
    python scripts/select_tasks_v3.py --rerank task_selection_pilot.json \
        --out task_selection_pilot_reranked.json
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import load_dataset, load_dataset_builder
from huggingface_hub import HfApi
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

TASKS = [
    'boolean_expressions', 'causal_judgement', 'date_understanding',
    'disambiguation_qa', 'dyck_languages', 'formal_fallacies',
    'geometric_shapes', 'hyperbaton', 'logical_deduction_five_objects',
    'logical_deduction_seven_objects', 'logical_deduction_three_objects',
    'movie_recommendation', 'multistep_arithmetic_two', 'navigate',
    'object_counting', 'penguins_in_a_table', 'reasoning_about_colored_objects',
    'ruin_names', 'salient_translation_error_detection', 'snarks',
    'sports_understanding', 'temporal_sequences',
    'tracking_shuffled_objects_five_objects', 'tracking_shuffled_objects_seven_objects',
    'tracking_shuffled_objects_three_objects', 'web_of_lies', 'word_sorting',
]

# Tasks already used in v2; they cannot be recommended as the two *extra* tasks.
ALREADY_IN_V2 = {
    'reasoning_about_colored_objects',
    'boolean_expressions',
    'date_understanding',
    'logical_deduction_five_objects',
}


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', str(text).strip().lower()).rstrip('.')


def task_total_items(
    task: str,
    revision: Optional[str],
    fallback: Optional[int] = None,
) -> Optional[int]:
    """Return the number of test items without downloading the examples when possible."""
    try:
        builder = load_dataset_builder('lukaemon/bbh', task, revision=revision)
        splits = builder.info.splits
        split_info = splits.get('test') if splits else None
        if split_info is not None and split_info.num_examples is not None:
            return int(split_info.num_examples)
    except Exception:  # noqa: BLE001
        pass
    if fallback is not None:
        return int(fallback)
    try:
        return len(load_dataset('lukaemon/bbh', task, split='test', revision=revision))
    except Exception:  # noqa: BLE001
        return None


def pick_eligible(results: Dict[str, Dict[str, object]], min_items: int) -> List[str]:
    eligible = [
        (task, float(info['strict_em']))
        for task, info in results.items()
        if 'strict_em' in info
        and task not in ALREADY_IN_V2
        and 10.0 <= float(info['strict_em']) <= 60.0
        and info.get('n_total') is not None
        and int(info['n_total']) >= min_items
    ]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    return [task for task, _ in eligible]


def print_table(results: Dict[str, Dict[str, object]], min_items: int) -> None:
    print(f"{'task':<46} {'n_total':>8} {'strict_em':>10}  eligible")
    for task in TASKS:
        info = results.get(task)
        if info is None or 'strict_em' not in info:
            continue
        n_total = info.get('n_total')
        size_ok = n_total is not None and int(n_total) >= min_items
        acc_ok = 10.0 <= float(info['strict_em']) <= 60.0
        mark = 'yes' if (size_ok and acc_ok) else ('no (size)' if not size_ok else 'no (accuracy)')
        print(f"{task:<46} {str(n_total):>8} {float(info['strict_em']):10.2f}  {mark}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='google/flan-t5-large')
    parser.add_argument('--n', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seeds', type=int, default=6,
                        help='Number of v3 seeds (test folds must be disjoint).')
    parser.add_argument('--n-test', type=int, default=40,
                        help='Test items per seed in v3.')
    parser.add_argument('--rerank', default=None,
                        help='Existing pilot JSON to re-rank without running the model.')
    parser.add_argument('--out', default='task_selection_pilot.json')
    args = parser.parse_args()

    min_items = int(args.seeds) * int(args.n_test)
    print(f'Eligibility: n_total >= {min_items} ({args.seeds} seeds x {args.n_test} test items)')

    try:
        dataset_revision = HfApi().dataset_info('lukaemon/bbh').sha
    except Exception:  # noqa: BLE001
        dataset_revision = None
    print(f'lukaemon/bbh revision: {dataset_revision}')

    if args.rerank:
        payload = json.loads(Path(args.rerank).read_text(encoding='utf-8'))
        results = payload.get('results', {})
        for task, info in results.items():
            if 'strict_em' not in info:
                continue
            info['n_total'] = task_total_items(task, dataset_revision, info.get('n_total'))
        recommended = pick_eligible(results, min_items)
        excluded = [
            task for task, info in results.items()
            if info.get('n_total') is not None and int(info['n_total']) < min_items
        ]
        print_table(results, min_items)
        payload['results'] = results
        payload['recommended_extra_tasks'] = recommended[:2]
        payload['min_items_per_task'] = min_items
        payload['n_seeds'] = int(args.seeds)
        payload['n_test_per_seed'] = int(args.n_test)
        payload['excluded_by_size'] = sorted(excluded)
        payload['reranked_from'] = str(args.rerank)
        out_path = Path(args.out)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\nExcluded by size (<{min_items} items): {sorted(excluded)}')
        print(f'Recommended extra tasks: {recommended[:2]}')
        print(f'Wrote {out_path}')
        return

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
    ).to(device)
    model.eval()

    results: Dict[str, Dict[str, float]] = {}
    for task in TASKS:
        try:
            ds = load_dataset('lukaemon/bbh', task, split='test', revision=dataset_revision)
        except Exception as exc:  # noqa: BLE001
            results[task] = {'error': str(exc)}
            continue
        n_total = len(ds)
        rows = list(ds)[: args.n]
        correct = 0
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            inputs = tokenizer(
                [f"Q: {r['input'].strip()}\nA:" for r in batch],
                return_tensors='pt', padding=True, truncation=True, max_length=512,
            ).to(device)
            with torch.no_grad():
                generated = model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=16, do_sample=False,
                )
            preds = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for pred, row in zip(preds, batch):
                correct += int(normalize(pred) == normalize(row['target']))
        acc = 100.0 * correct / max(1, len(rows))
        results[task] = {'n': len(rows), 'n_total': n_total, 'strict_em': acc}
        print(f'{task:<45} n_total={n_total:>3} n_eval={len(rows):>3} strict_em={acc:6.2f}%')

    recommended = pick_eligible(results, min_items)
    excluded = [
        task for task, info in results.items()
        if info.get('n_total') is not None and int(info['n_total']) < min_items
    ]
    payload = {
        'model': args.model,
        'dataset': 'lukaemon/bbh',
        'dataset_revision': dataset_revision,
        'n_per_task': args.n,
        'min_items_per_task': min_items,
        'n_seeds': int(args.seeds),
        'n_test_per_seed': int(args.n_test),
        'results': results,
        'recommended_extra_tasks': recommended[:2],
        'excluded_by_size': sorted(excluded),
        'note': ('Single 32-example pilot; it screens floor/ceiling tasks but does not estimate '
                 'seed variation. Tasks with fewer than n_seeds*n_test items are ineligible '
                 'because the per-seed test folds must be disjoint. Pre-register the two tasks '
                 'before the main v3 run; do not change after seeing v3 results.'),
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nExcluded by size (<{min_items} items): {sorted(excluded)}')
    print(f'Recommended extra tasks: {recommended[:2]}')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
