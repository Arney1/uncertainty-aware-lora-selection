# Pre-registrasi v3 (BACS) — templat

Isi dokumen ini **setelah** menjalankan `scripts/select_tasks_v3.py` dan
**sebelum** menjalankan blok utama v3. Setelah blok utama dimulai, pilihan tugas,
hipotesis, dan aturan analisis tidak boleh diubah berdasarkan hasil.

## 1. Identitas run

- Tanggal pre-registrasi:
- `RUN_VERSION`:
- Notebook: `notebooks/colab_experiment_v3.ipynb`
- Commit git saat pre-registrasi:
- Model: `google/flan-t5-large`, commit:
- Dataset: `lukaemon/bbh`, revision:
- GPU target: Google Colab T4
- File pilot: `task_selection_pilot.json` (lampirkan)

## 2. Pilot pemilihan dua tugas tambahan

- Perintah: `python scripts/select_tasks_v3.py --n 32 --out task_selection_pilot.json`
  (revisi dataset `982bb89fd79532a8ac676a61fc42eb1aeec63f99`)
- **Syarat kelayakan (dikunci):** tugas harus punya $\ge 6 \times 40 = 240$ item
  agar test fold 6 seed saling lepas. `penguins_in_a_table` (146), `snarks`
  (178), dan `causal_judgement` (187) otomatis dikecualikan oleh skrip.
- Empat tugas inti yang ditetapkan: `reasoning_about_colored_objects`,
  `boolean_expressions`, `date_understanding`,
  `logical_deduction_five_objects`
- Dua tugas tambahan terpilih (aturan: akurasi base 10–60%, item $\ge 240$,
  urut menurun):
  1. `web_of_lies` (base strict EM: 56.25%, 250 item)
  2. `movie_recommendation` (base strict EM: 53.12%, 250 item)
- Alasan pemilihan: keduanya lolos syarat ukuran dan berada di dalam rentang
  10–60% yang dikunci; keduanya juga menempati ujung atas pita sehingga set
  6 tugas membentang dari 12.50% (`date_understanding`) sampai 56.25%, bukan
  menumpuk di satu ujung. `causal_judgement` (53.12%) **tidak dipilih karena
  ukuran 187 < 240**, bukan karena akurasinya. `navigate` (68.75%) dan
  `snarks` (62.50%) dikecualikan karena ceiling/ukuran.
- Keterbatasan pilot: hanya 32 contoh pertama per tugas (bukan sampel acak),
  satu kali evaluasi tanpa ulangan seed, sehingga tidak mengestimasi variasi
  antar-seed. Pilot dipakai untuk skrining floor/ceiling, bukan estimasi efek.

## 3. Konfigurasi yang dikunci

- `M = 64`, `k = 8`, `Ns = 32`, `Ntest = 40`
- Seed: `42, 100, 2025, 777, 999, 1234`
- `BACS_TAU = 0.05`, `BACS_BOOTSTRAP = 200`, `BACS_SCHEDULE = [8, 16, 32]`,
  `BACS_SEL_COST_GUARD = 0.75`
- CMA: `CMA_ES_BUDGET = 64`, `CMA_B_MIN = 8`, `CMA_B_MAX = 64`,
  `CMA_PATIENCE = 8`, `CMA_EPSILON = 1e-3`, L1 `0.05 * mean(|w|)`
- Baseline: Full, Successive Halving, Random Subset, Staged confidence-bound;
  semuanya memakai CMA budget 64 dan harness yang sama
- `EVAL_BATCH_SIZE = 32`, `TEST_BATCH_SIZE = 16`

## 4. Hipotesis primer (Holm, alpha = 0.05)

- **H1:** total waktu adaptasi BACS < Full Evaluation.
- **H2:** strict EM BACS non-inferior terhadap Full; margin `delta = 5.0` poin,
  batas bawah 90% cluster-bootstrap CI > `-delta`.
- **H3:** elimination error BACS < Successive Halving.

H4–H6 (Pareto, optimizer, kriteria eliminasi) sekunder/eksploratif tanpa
koreksi multiplisitas.

## 5. Aturan pelaporan

- Laporkan semua hasil, termasuk yang tidak signifikan dan berlawanan arah.
- Jangan menghapus atau mengganti run karena hasilnya negatif.
- Simpan artefak run secara terpisah dan jangan mencampur keluaran dari eksperimen yang berbeda.
- Simpan prediksi mentah, trace, `run_config.json`, `summary_v3.json`, dan
  `splits_v3.json` bersama naskah.

## 6. Pernyataan

Dengan ini saya menyatakan bahwa pilihan tugas, hipotesis, dan aturan analisis
di atas dikunci sebelum melihat hasil utama v3.

Nama / NIM: ______________________________

Tanggal: ______________________________

---

## Catatan audit pasca-run

Arsip eksperimen v3 mencatat run signature `8aaf2580bbf314c0`, tetapi berkas ini masih memiliki kolom tanggal, commit, nama, dan tanda tangan kosong; JSON pilot pemilihan tugas juga tidak ada pada ZIP yang ditinjau. Karena itu dokumen ini diperlakukan sebagai **catatan protokol yang belum lengkap**, bukan bukti preregistrasi formal bertanggal. Jangan mengisi tanggal atau tanda tangan secara retrospektif seolah-olah dibuat sebelum hasil diketahui. Analisis utama pasca-run dikoreksi untuk memakai enam rerata tugas sebagai unit sign-flip dan Holm; perubahannya dicatat dalam `docs/results-v3-analysis.md`.
