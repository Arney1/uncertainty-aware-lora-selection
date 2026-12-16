# 1. Unduh dan cache 64 adapter LoRA pada revision yang tercatat di manifest
PEFT_CONFIG, ADAPTER_WEIGHT_BANK, ADAPTER_CHECKSUMS = download_and_cache_lora_weights(
    CANDIDATE_REPO_IDS,
    revisions=CANDIDATE_MANIFEST.get('revisions', {}),
)
(OUTPUT_DIR / 'adapter_checksums_v3.json').write_text(
    json.dumps(ADAPTER_CHECKSUMS, ensure_ascii=False, indent=2),
    encoding='utf-8',
)

# 2. Muat Base Model FLAN-T5-large
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(DEVICE)
print(f"\nMemuat Base Model '{BASE_MODEL_ID}' ke {GPU_NAME} ({PRECISION_DTYPE})...")
try:
    BASE_MODEL_COMMIT = HfApi().model_info(BASE_MODEL_ID).sha
except Exception:
    BASE_MODEL_COMMIT = None
TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_COMMIT)
BASE_MODEL = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL_ID,
    revision=BASE_MODEL_COMMIT,
    dtype=PRECISION_DTYPE,
).to(DEVICE)

PEFT_MODEL = get_peft_model(BASE_MODEL, PEFT_CONFIG)
PEFT_MODEL.eval()
for param in PEFT_MODEL.parameters():
    param.requires_grad = False

torch.cuda.synchronize(DEVICE)
BASE_VRAM_MB = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
print(f'Base model + struktur PEFT dimuat. VRAM awal: {BASE_VRAM_MB:.2f} MB')
print(f'Commit hash base model (jika ada): {BASE_MODEL_COMMIT}')

LOSS_FN_NO_REDUCE = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')


def cuda_peak_vram_mb() -> float:
    return float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))


def reset_peak_vram() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)


def inject_single_adapter(
    peft_model: PeftModel,
    adapter_idx: int,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
) -> None:
    '''Memasang bobot 1 kandidat adapter LoRA ke dalam model di GPU.'''
    set_peft_model_state_dict(peft_model, weight_bank[adapter_idx])


def inject_composed_adapters(
    peft_model: PeftModel,
    selected_indices: Sequence[int],
    weights: Sequence[float],
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
) -> None:
    '''Menggabungkan parameter k adapter LoRA secara linier: sum_m w_m * theta_m.'''
    composed_sd: Dict[str, torch.Tensor] = {}
    first_sd = weight_bank[selected_indices[0]]
    for key in first_sd.keys():
        acc_tensor = torch.zeros_like(first_sd[key], device=DEVICE, dtype=PRECISION_DTYPE)
        for idx, w_val in zip(selected_indices, weights):
            if w_val != 0.0:
                acc_tensor.add_(
                    weight_bank[idx][key].to(DEVICE, non_blocking=True),
                    alpha=float(w_val),
                )
        composed_sd[key] = acc_tensor
    set_peft_model_state_dict(peft_model, composed_sd)


def compute_per_sample_losses_gpu(
    peft_model: PeftModel,
    tokenizer: AutoTokenizer,
    samples: List[Dict[str, str]],
    batch_size: int = EVAL_BATCH_SIZE,
) -> List[float]:
    '''Menjalankan forward-pass dan mengembalikan cross-entropy loss per contoh.'''
    per_sample_losses: List[float] = []
    for start_i in range(0, len(samples), batch_size):
        batch = samples[start_i:start_i + batch_size]
        inputs = tokenizer(
            [s['input'] for s in batch],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512,
        ).to(DEVICE)
        targets = tokenizer(
            [s['target'] for s in batch],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=64,
        ).to(DEVICE)
        labels = targets['input_ids'].clone()
        labels[labels == tokenizer.pad_token_id] = -100

        with torch.no_grad():
            outputs = peft_model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                labels=labels,
            )
            logits = outputs.logits
            B, seq_len, vocab_size = logits.shape
            token_losses = LOSS_FN_NO_REDUCE(
                logits.view(-1, vocab_size).float(),
                labels.view(-1),
            ).view(B, seq_len)
            valid_mask = (labels != -100).float()
            sample_loss_vec = (
                (token_losses * valid_mask).sum(dim=1)
                / valid_mask.sum(dim=1).clamp(min=1.0)
            )
            per_sample_losses.extend(sample_loss_vec.detach().cpu().tolist())
    return per_sample_losses


def tokenize_samples(
    tokenizer: AutoTokenizer,
    samples: List[Dict[str, str]],
    max_input_len: int = 512,
    max_target_len: int = 64,
) -> Dict[str, torch.Tensor]:
    '''Tokenisasi sekali per split; tensor disimpan di CPU dan dipindah per batch.'''
    inputs = tokenizer(
        [s['input'] for s in samples],
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=max_input_len,
    )
    targets = tokenizer(
        [s['target'] for s in samples],
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=max_target_len,
    )
    labels = targets['input_ids'].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        'input_ids': inputs['input_ids'].cpu(),
        'attention_mask': inputs['attention_mask'].cpu(),
        'labels': labels.cpu(),
    }


def compute_losses_from_tokens(
    peft_model: PeftModel,
    tokenized: Dict[str, torch.Tensor],
    start: int = 0,
    end: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> List[float]:
    '''Forward-pass dari tensor yang sudah ditokenisasi; OOM fallback ke batch kecil.'''
    if batch_size is None:
        batch_size = EVAL_BATCH_SIZE
    if end is None:
        end = int(tokenized['input_ids'].shape[0])
    per_sample_losses: List[float] = []
    cursor = start
    while cursor < end:
        batch_end = min(cursor + batch_size, end)
        input_ids = tokenized['input_ids'][cursor:batch_end].to(DEVICE, non_blocking=True)
        attention_mask = tokenized['attention_mask'][cursor:batch_end].to(DEVICE, non_blocking=True)
        labels = tokenized['labels'][cursor:batch_end].to(DEVICE, non_blocking=True)
        try:
            with torch.no_grad():
                outputs = peft_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                logits = outputs.logits
                B, seq_len, vocab_size = logits.shape
                token_losses = LOSS_FN_NO_REDUCE(
                    logits.view(-1, vocab_size).float(),
                    labels.view(-1),
                ).view(B, seq_len)
                valid_mask = (labels != -100).float()
                sample_loss_vec = (
                    (token_losses * valid_mask).sum(dim=1)
                    / valid_mask.sum(dim=1).clamp(min=1.0)
                )
                per_sample_losses.extend(sample_loss_vec.detach().cpu().tolist())
        except torch.cuda.OutOfMemoryError:
            del input_ids, attention_mask, labels
            torch.cuda.empty_cache()
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            continue
        cursor = batch_end
    return per_sample_losses


def compute_support_loss_for_weights(
    peft_model: PeftModel,
    weight_bank: Dict[int, Dict[str, torch.Tensor]],
    selected_indices: Sequence[int],
    weights: Sequence[float],
    support_tokens: Dict[str, torch.Tensor],
) -> float:
    '''Rata-rata cross-entropy support untuk bobot komposisi tertentu.'''
    inject_composed_adapters(peft_model, selected_indices, weights, weight_bank)
    losses = compute_losses_from_tokens(peft_model, support_tokens)
    return float(np.mean(losses))
