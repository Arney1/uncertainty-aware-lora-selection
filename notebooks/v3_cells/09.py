def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def discover_lorahub_repositories(
    num_required: int = M_CANDIDATES_MAIN,
    sampling_seed: int = ADAPTER_SAMPLING_SEED,
) -> Tuple[List[str], int]:
    '''Mengambil seluruh repo lorahub flan_t5_large lalu memilih sampel deterministik.'''
    api = HfApi()
    models = list(api.list_models(author='lorahub', search='flan_t5_large'))
    repo_ids = sorted({
        m.id for m in models
        if str(m.id).startswith('lorahub/flan_t5_large-')
    })
    if len(repo_ids) < num_required:
        raise RuntimeError(
            f'Hanya ditemukan {len(repo_ids)} adapter, dibutuhkan minimal {num_required}.'
        )
    rng = random.Random(sampling_seed)
    selected = rng.sample(repo_ids, num_required)
    return selected, len(repo_ids)


def fetch_adapter_revision(api: HfApi, repo_id: str) -> Optional[str]:
    try:
        info = api.model_info(repo_id)
        return getattr(info, 'sha', None)
    except Exception:
        return None


CANDIDATE_MANIFEST_PATH = OUTPUT_DIR / 'candidate_repositories_v3.json'
if CANDIDATE_MANIFEST_PATH.exists():
    manifest = json.loads(CANDIDATE_MANIFEST_PATH.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'v3':
        raise RuntimeError(
            'Manifest kandidat lama bukan schema v3. Gunakan folder results_v3 yang baru.'
        )
    if len(manifest.get('selected', [])) < M_CANDIDATES_MAIN:
        raise RuntimeError('Manifest kandidat v3 berisi lebih sedikit adapter daripada M.')
    if manifest.get('sampling_seed') != ADAPTER_SAMPLING_SEED:
        raise RuntimeError('ADAPTER_SAMPLING_SEED berbeda dari manifest v3 yang tersimpan.')
    CANDIDATE_REPO_IDS = manifest['selected'][:M_CANDIDATES_MAIN]
    CANDIDATE_MANIFEST = manifest
    print(f'Memakai manifest kandidat v3: {len(CANDIDATE_REPO_IDS)} adapter.')
else:
    api = HfApi()
    selected, available_count = discover_lorahub_repositories(
        M_CANDIDATES_MAIN, ADAPTER_SAMPLING_SEED
    )
    revisions = {}
    for i, repo_id in enumerate(selected):
        revisions[repo_id] = fetch_adapter_revision(api, repo_id)
        if (i + 1) % 16 == 0 or (i + 1) == len(selected):
            print(f'  -> Mengambil revision {i + 1}/{len(selected)}')
    CANDIDATE_REPO_IDS = selected
    CANDIDATE_MANIFEST = {
        'schema': 'v3',
        'sampling_seed': ADAPTER_SAMPLING_SEED,
        'available_count': available_count,
        'selected': CANDIDATE_REPO_IDS,
        'revisions': revisions,
    }
    CANDIDATE_MANIFEST_PATH.write_text(
        json.dumps(CANDIDATE_MANIFEST, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

CANDIDATE_MANIFEST_HASH = hashlib.sha256(
    json.dumps(CANDIDATE_MANIFEST, sort_keys=True, ensure_ascii=False).encode('utf-8')
).hexdigest()
print(f'Kandidat tersedia : {CANDIDATE_MANIFEST.get("available_count")}')
print(f'Kandidat dipakai  : {len(CANDIDATE_REPO_IDS)}')
print(f'Manifest hash     : {CANDIDATE_MANIFEST_HASH[:16]}...')
for i in range(min(5, len(CANDIDATE_REPO_IDS))):
    print(f'  [{i}] {CANDIDATE_REPO_IDS[i]}')


def download_and_cache_lora_weights(
    repo_ids: List[str],
    revisions: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[LoraConfig, Dict[int, Dict[str, torch.Tensor]], Dict[str, str]]:
    '''Mengunduh adapter LoRA asli ke RAM (FP16) pada revision manifest dan mencatat checksum.'''
    print(f'Mengunduh/memuat {len(repo_ids)} adapter LoRA dari Hugging Face Hub...')
    t0 = time.perf_counter()
    revisions = revisions or {}

    first_revision = revisions.get(repo_ids[0])
    first_config_path = hf_hub_download(
        repo_id=repo_ids[0],
        filename='adapter_config.json',
        revision=first_revision,
    )
    with open(first_config_path, 'r', encoding='utf-8') as f:
        cfg_dict = json.load(f)

    peft_config = LoraConfig(
        r=cfg_dict.get('r', 16),
        lora_alpha=cfg_dict.get('lora_alpha', 32),
        lora_dropout=cfg_dict.get('lora_dropout', 0.1),
        target_modules=cfg_dict.get('target_modules', ['q', 'v']),
        bias=cfg_dict.get('bias', 'none'),
        task_type='SEQ_2_SEQ_LM',
    )

    adapter_state_dicts: Dict[int, Dict[str, torch.Tensor]] = {}
    checksums: Dict[str, str] = {}
    expected_signature: Optional[Tuple[Tuple[str, Tuple[int, ...]], ...]] = None

    for idx, repo_id in enumerate(repo_ids):
        weight_path = Path(hf_hub_download(
            repo_id=repo_id,
            filename='adapter_model.bin',
            revision=revisions.get(repo_id),
        ))
        checksums[repo_id] = sha256_file(weight_path)
        sd = torch.load(weight_path, map_location='cpu', weights_only=True)
        signature = tuple(sorted((k, tuple(v.shape)) for k, v in sd.items()))
        if expected_signature is None:
            expected_signature = signature
        elif signature != expected_signature:
            raise RuntimeError(f'Bentuk state dict adapter {repo_id} tidak kompatibel.')
        adapter_state_dicts[idx] = {k: v.to(dtype=PRECISION_DTYPE) for k, v in sd.items()}
        if (idx + 1) % 8 == 0 or (idx + 1) == len(repo_ids):
            print(f'  -> Berhasil memuat {idx + 1}/{len(repo_ids)} adapter (terakhir: {repo_id})')

    elapsed = time.perf_counter() - t0
    print(f'Seluruh {len(repo_ids)} adapter siap dalam {elapsed:.2f} detik.')
    return peft_config, adapter_state_dicts, checksums
