def stable_seed(*parts: Any) -> int:
    '''Seed 32-bit deterministik berbasis SHA-256 (tidak bergantung hash() Python).'''
    payload = '|'.join(str(p) for p in parts).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], 'big')


def load_bbh_task_data(
    task_name: str,
    revision: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], Optional[str]]:
    '''Mengunduh dan memformat satu tugas BBH dari Hugging Face Hub pada revision terkunci.'''
    ds = load_dataset('lukaemon/bbh', task_name, split='test', revision=revision)
    commit = getattr(ds, '_commit_hash', None) or revision
    formatted = []
    for idx, row in enumerate(ds):
        formatted.append({
            'id': f'{task_name}_{idx}',
            'input': f"Q: {row['input'].strip()}\nA:",
            'target': row['target'].strip(),
        })
    return formatted, commit


def build_disjoint_test_fold_splits(
    task_samples: List[Dict[str, str]],
    task_name: str,
    seeds: Sequence[int],
    num_support: int = N_SUPPORT_MAIN,
    num_test: int = N_TEST_EVAL,
) -> Dict[int, Tuple[List[Dict[str, str]], List[Dict[str, str]]]]:
    '''
    Membuat test fold saling lepas lintas seed. Untuk setiap seed, support diambil
    dari item di luar test fold seed itu sendiri.
    '''
    n_needed_test = len(seeds) * num_test
    if len(task_samples) < n_needed_test:
        raise ValueError(
            f"Tugas '{task_name}' tidak memenuhi syarat ukuran v3: butuh >= {n_needed_test} "
            f"item ({len(seeds)} seed x {num_test} item test saling lepas), tersedia "
            f"{len(task_samples)}. Pilih tugas lain dengan >= {n_needed_test} item; "
            f"perbarui docs/v3-preregistration.md sebelum run utama. "
            f"(Pada lukaemon/bbh, tiga config < 240 item: penguins_in_a_table=146, "
            f"snarks=178, causal_judgement=187.)"
        )

    shuffled = list(task_samples)
    random.Random(stable_seed(RUN_VERSION, task_name, 'test_folds')).shuffle(shuffled)
    test_folds: Dict[int, List[Dict[str, str]]] = {}
    cursor = 0
    for seed in seeds:
        test_folds[seed] = shuffled[cursor:cursor + num_test]
        cursor += num_test

    all_test_ids = [s['id'] for fold in test_folds.values() for s in fold]
    if len(all_test_ids) != len(set(all_test_ids)):
        raise AssertionError('Test fold lintas seed tidak saling lepas.')

    splits: Dict[int, Tuple[List[Dict[str, str]], List[Dict[str, str]]]] = {}
    for seed in seeds:
        test_set = test_folds[seed]
        test_ids = {s['id'] for s in test_set}
        remaining = [s for s in task_samples if s['id'] not in test_ids]
        if len(remaining) < num_support:
            raise ValueError(f'{task_name}: sisa item untuk support kurang dari {num_support}.')
        rng_support = random.Random(stable_seed(RUN_VERSION, task_name, seed, 'support'))
        support_set = rng_support.sample(remaining, num_support)

        sup_ids = {s['id'] for s in support_set}
        assert len(sup_ids.intersection(test_ids)) == 0, (
            f'PELANGGARAN: support & test beririsan pada {task_name}, seed={seed}'
        )
        assert len({s['id'] for s in support_set}) == num_support
        assert len({s['id'] for s in test_set}) == num_test
        splits[seed] = (support_set, test_set)
    return splits


BBH_CACHE: Dict[str, List[Dict[str, str]]] = {}
BBH_COMMITS: Dict[str, Optional[str]] = {}
SPLIT_DATA: Dict[str, Dict[int, Tuple[List[Dict[str, str]], List[Dict[str, str]]]]] = {}
SPLIT_MANIFEST: Dict[str, Any] = {}

try:
    BBH_DATASET_REVISION = HfApi().dataset_info('lukaemon/bbh').sha
except Exception:
    BBH_DATASET_REVISION = None
print(f'Revisi dataset lukaemon/bbh: {BBH_DATASET_REVISION}')

for t_name in ACTIVE_TASKS:
    samples, commit = load_bbh_task_data(t_name, revision=BBH_DATASET_REVISION)
    BBH_CACHE[t_name] = samples
    BBH_COMMITS[t_name] = commit
    task_splits = build_disjoint_test_fold_splits(samples, t_name, ACTIVE_SEEDS)
    SPLIT_DATA[t_name] = task_splits
    SPLIT_MANIFEST[t_name] = {}
    for seed in ACTIVE_SEEDS:
        support_set, test_set = task_splits[seed]
        SPLIT_MANIFEST[t_name][str(seed)] = {
            'support_ids': [s['id'] for s in support_set],
            'test_ids': [s['id'] for s in test_set],
            'n_support': len(support_set),
            'n_test': len(test_set),
        }
        print(
            f"Tugas BBH '{t_name}': Total={len(samples)} | seed={seed} | "
            f"Support={len(support_set)} | Test={len(test_set)}"
        )
    print(f"  -> Commit dataset (jika ada): {commit}")

# Fingerprint isi dataset aktif (ID + target + input), bukan sekadar nama versi.
fingerprint_payload = {
    task: [
        {'id': row['id'], 'input': row['input'], 'target': row['target']}
        for row in BBH_CACHE[task]
    ]
    for task in ACTIVE_TASKS
}
DATASET_FINGERPRINT = hashlib.sha256(
    json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
).hexdigest()

SPLIT_MANIFEST_PATH = OUTPUT_DIR / 'splits_v3.json'
SPLIT_MANIFEST_PATH.write_text(
    json.dumps(
        {
            'run_version': RUN_VERSION,
            'dataset': 'lukaemon/bbh',
            'tasks': ACTIVE_TASKS,
            'seeds': ACTIVE_SEEDS,
            'n_support': N_SUPPORT_MAIN,
            'n_test': N_TEST_EVAL,
            'dataset_fingerprint': DATASET_FINGERPRINT,
            'dataset_commits': BBH_COMMITS,
            'splits': SPLIT_MANIFEST,
            'note': 'Test folds are disjoint across seeds; support sets may overlap other seeds/test folds.',
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding='utf-8',
)
print(f'Fingerprint dataset: {DATASET_FINGERPRINT[:16]}...')
print(f'Manifest split      : {SPLIT_MANIFEST_PATH}')
