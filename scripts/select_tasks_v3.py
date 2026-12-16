#!/usr/bin/env python3
"""Zero-shot task-selection pilot for v3 (run on a GPU runtime).

Evaluates the base FLAN-T5-large on all 27 `lukaemon/bbh` configs with a fixed
number of examples and reports base strict EM. Use the output to pre-register
two additional tasks whose base accuracy is neither floor nor ceiling.

Example:
    python scripts/select_tasks_v3.py --n 32 --out task_selection_pilot.json
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset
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


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', str(text).strip().lower()).rstrip('.')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='google/flan-t5-large')
    parser.add_argument('--n', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--out', default='task_selection_pilot.json')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    try:
        dataset_revision = HfApi().dataset_info('lukaemon/bbh').sha
    except Exception:
        dataset_revision = None
    print(f'lukaemon/bbh revision: {dataset_revision}')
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
        results[task] = {'n': len(rows), 'strict_em': acc}
        print(f'{task:<45} n={len(rows):>3} strict_em={acc:6.2f}%')

    eligible = [
        (task, info['strict_em'])
        for task, info in results.items()
        if 'strict_em' in info and 10.0 <= info['strict_em'] <= 60.0
    ]
    eligible.sort(key=lambda x: x[1], reverse=True)
    recommended = [task for task, _ in eligible[:2]]
    payload = {
        'model': args.model,
        'dataset': 'lukaemon/bbh',
        'dataset_revision': dataset_revision,
        'n_per_task': args.n,
        'results': results,
        'recommended_extra_tasks': recommended,
        'note': ('Single 32-example pilot; it screens floor/ceiling tasks but does not estimate '
                 'seed variation. Pre-register the two tasks before the main v3 run; do not '
                 'change after seeing v3 results.'),
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nRecommended extra tasks: {recommended}')
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
