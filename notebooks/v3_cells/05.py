# ==============================================================================
# KONFIGURASI KONTROL & VARIABEL OPERASIONAL PENELITIAN (v3 — BACS)
# ==============================================================================
BASE_MODEL_ID = 'google/flan-t5-large'
PRECISION_DTYPE = torch.float16

BBH_TASKS_V2 = [
    'reasoning_about_colored_objects',
    'boolean_expressions',
    'date_understanding',
    'logical_deduction_five_objects',
]
# Dua tugas tambahan. Ganti setelah menjalankan scripts/select_tasks_v3.py
# (pilot zero-shot 27 config BBH) dan pre-registrasikan pilihan sebelum run utama.
BBH_TASKS_V3_EXTRA = ['web_of_lies', 'movie_recommendation']
BBH_TASKS = BBH_TASKS_V2 + BBH_TASKS_V3_EXTRA
LOCKED_SEEDS = [42, 100, 2025, 777, 999, 1234]

M_CANDIDATES_MAIN = 64
K_COMPOSE = 8
N_SUPPORT_MAIN = 32
N_TEST_EVAL = 40                 # 6 seed x 40 = 240 <= 250 item per tugas
STAGED_SCHEDULE_32 = [4, 8, 16, 32]   # baseline Staged v2
SH_SCHEDULE = [8, 16, 32]             # SH dan BACS mulai dari 8
BACS_SCHEDULE = [8, 16, 32]
ADAPTER_SAMPLING_SEED = 20261215  # sampel deterministik lintas seluruh repo lorahub flan_t5_large

ALPHA_STAT = 0.05
CONFIDENCE_ALPHA = 0.10           # alpha keluarga per tahap (baseline Staged v2)
SELECTION_MULTIPLICITY = 'bonferroni'
NON_INFERIORITY_DELTA = 5.0       # poin persentase; ~2 item dari 40

# --- Optimasi komposisi ---
CMA_ES_BUDGET = 64                # anggaran referensi untuk Full
CMA_B_MIN = 8
CMA_B_MAX = 64                    # BACS dapat memakai sisa anggaran, tidak melebihi Full
CMA_PATIENCE = 8                  # early-stop: 8 evaluasi tanpa perbaikan
CMA_EPSILON = 1e-3                # ambang perbaikan objektif
L1_REG_LAMBDA = 0.05

# --- BACS ---
BACS_TAU = 0.05                   # toleransi posterior P(i in top-k)
BACS_BOOTSTRAP = 200              # resample bootstrap per tahap
BACS_SEL_COST_GUARD = 0.75        # seleksi maksimal 75% dari total budget
TOTAL_BUDGET_FORWARD_PASSES = 4096

# --- Evaluasi ---
EVAL_BATCH_SIZE = 32              # support; OOM fallback otomatis ke batch lebih kecil
TEST_BATCH_SIZE = 16
MAX_NEW_TOKENS = 16

EVALUATE_UNIFORM_BASELINE = True
EVALUATE_BASE_AND_BEST_SINGLE = True

# Mode eksekusi
EXECUTION_MODE = 'PILOT_VERIFY'   # 'PILOT_VERIFY' atau 'FULL_BENCHMARK'

if EXECUTION_MODE == 'PILOT_VERIFY':
    # Satu tugas v2 + satu tugas tambahan, supaya jalur data tugas baru ikut diuji.
    ACTIVE_TASKS = [BBH_TASKS_V2[0], BBH_TASKS_V3_EXTRA[0]]
    ACTIVE_SEEDS = LOCKED_SEEDS[:2]
    print('[MODE AKTIF] PILOT_VERIFY: 2 tugas x 2 seed, tanpa ablation (uji teknis; bukan konfirmatori)')
elif EXECUTION_MODE == 'FULL_BENCHMARK':
    ACTIVE_TASKS = BBH_TASKS
    ACTIVE_SEEDS = LOCKED_SEEDS
    print('[MODE AKTIF] FULL_BENCHMARK: 6 tugas x 6 seed (36 pasangan tugas-seed)')
else:
    raise ValueError('EXECUTION_MODE harus PILOT_VERIFY atau FULL_BENCHMARK')

# Ablation hanya untuk run utama; PILOT_VERIFY harus selesai cepat.
RUN_ABLATIONS = EXECUTION_MODE == 'FULL_BENCHMARK'

# Ablation anggaran CMA: 2 tugas x 3 seed (eksploratif).
ABLATION_TASKS = ACTIVE_TASKS[:2]
ABLATION_SEEDS = ACTIVE_SEEDS[:3]
ABLATION_CMA_BUDGETS = [8, 16, 32]


def set_all_seeds(seed: int) -> None:
    '''Mengunci generator acak Python, NumPy, PyTorch CPU & CUDA.'''
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_all_seeds(LOCKED_SEEDS[0])
