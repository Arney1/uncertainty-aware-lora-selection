# Desain v3 — Budget-Aware Composition Selection (BACS)

Dokumen ini merancang eksperimen v3 setelah hasil v2 dianalisis
(`docs/results-v2-analysis.md`, run `ed3b757ab0bd7b32`). v3 adalah **eksperimen
baru**, bukan re-analisis v2. Hasil v2 tetap dibekukan sebagai bukti/pilot.

---

## 1. Ringkasan eksekutif

v2 menunjukkan bahwa *uncertainty-aware staged selection* mempertahankan top-8
dengan baik (elimination error 0,006) tetapi **tidak mengurangi waktu adaptasi
total** (Staged 114,2 dtk vs Full 109,2 dtk). Diagnosis yang diverifikasi dari
artefak v2:

- Optimasi komposisi CMA-ES memakai `64 evaluasi objek × 32 contoh support =
  2.048 forward-pass`, yaitu **50% dari total evaluasi Full** dan **52% dari
  waktu adaptasi Full**. Seleksi saja tidak bisa memangkas lebih dari ~50%.
- Metrik `eval_ratio_pct` v2 hanya menghitung evaluasi seleksi, sehingga
  menyembunyikan biaya optimasi. Klaim efisiensi harus memakai **total biaya
  adaptasi** (seleksi + optimasi), bukan rasio evaluasi seleksi.
- Eliminasi v2 terlalu konservatif: Bonferroni pada 64 kandidat memberi
  `t ≈ 8,37` pada `n = 4`, sehingga tahap pertama hanya membuang 2,5 dari 64
  kandidat.
- Batch kecil (4/8) membuat throughput seleksi Staged 26,2 eval/dtk vs Full
  39,1 eval/dtk, sehingga pengurangan evaluasi tidak sebanding dengan waktu.

v3 mengusulkan **BACS (Budget-Aware Composition Selection)**: satu anggaran
total forward-pass dibagi bersama antara (a) *racing* adapter berbasis
probabilitas retensi top-$k$ dan (b) optimasi komposisi CMA-ES yang
*warm-start* dan *early-stop*. Klaim yang diuji bukan "seleksi lebih pintar",
melainkan **"alokasi anggaran seleksi–optimasi yang sadar biaya menghasilkan
Pareto biaya–akurasi yang lebih baik"**.

---

## 2. Diagnosis v2 yang menjadi dasar desain

### 2.1 Biaya total, bukan hanya seleksi

| Kebijakan | Eval seleksi | Eval optimasi | Total eval | Waktu seleksi | Waktu optimasi | Total waktu | Hemat eval vs Full | Hemat waktu vs Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Evaluation | 2.048 | 2.048 | 4.096 | 52,44 s | 56,78 s | 109,22 s | 0% | 0% |
| Uncertainty Staged | 1.514,8 | 2.048 | 3.562,8 | 57,75 s | 56,47 s | 114,22 s | 13,0% | **−4,6%** |
| Successive Halving | 640 | 2.048 | 2.688 | 28,00 s | 56,62 s | 84,62 s | 34,4% | 22,5% |
| Random Subset | 0 | 2.048 | 2.048 | 0,00 s | 56,61 s | 56,61 s | 50,0% | 48,2% |

Sumber: `main_experiment_v2.csv` (rata-rata 20 pasangan task-seed). Perhatikan
bahwa Staged menghemat 13% evaluasi tetapi **lebih lambat 4,6%** — pengurangan
evaluasi tidak otomatis menjadi pengurangan waktu.

### 2.2 Diagnostik eliminasi v2

| Tahap support | Aktif sebelum | Tereliminasi | Sisa | $\alpha$ tahap | $t$ kritis |
|---:|---:|---:|---:|---:|---:|
| 4 | 64,0 | 2,5 | 61,5 | 0,002 | 8,374 |
| 8 | 61,5 | 7,1 | 54,4 | 0,002 | 4,257 |
| 16 | 54,4 | 18,3 | 36,1 | 0,002 | 3,332 |
| 32 | 36,1 | 12,9 | 23,2 | 0,006 | 2,774 |

Sumber: `traces_v2/*Uncertainty_Staged*.json`. Eliminasi baru berarti pada
`n = 16–32`, sehingga sebagian besar biaya seleksi sudah terlanjur dikeluarkan.

### 2.3 Pelajaran untuk v3

1. Menyerang seleksi saja tidak cukup; **optimasi harus ikut dipangkas**.
2. Kriteria eliminasi harus **mengukur risiko kehilangan top-$k$**, bukan
   sekadar signifikansi selisih rata-rata terhadap kandidat ke-$k$.
3. Evaluasi harus **di-batch dan di-pre-tokenize** agar pengurangan evaluasi
   benar-benar menjadi pengurangan waktu.
4. Perbandingan antar-kebijakan harus memakai **harness yang sama** dan
   **urutan acak** untuk mengurangi bias urutan.

---

## 3. Pertanyaan riset dan hipotesis v3

**RQ v3:** Dengan anggaran total forward-pass yang sama, dapatkah alokasi
anggaran seleksi–optimasi yang sadar biaya menghasilkan trade-off
biaya–akurasi yang lebih baik daripada seleksi penuh, *successive halving*,
subset acak, dan Staged confidence-bound?

### Hipotesis primer (Holm, $\alpha = 0,05$)

- **H1 (efisiensi):** BACS mengurangi **total waktu adaptasi** dibanding Full
  Evaluation pada anggaran total yang sama.
- **H2 (kualitas):** strict EM BACS **non-inferior** terhadap Full Evaluation
  dengan margin $\delta = 5,0$ poin persentase (batas bawah 90% CI > $-\delta$).
- **H3 (retensi):** elimination error BACS lebih rendah daripada Successive
  Halving pada biaya yang sebanding.

### Hipotesis sekunder/eksploratif (tanpa koreksi multiplisitas)

- **H4 (Pareto):** kurva biaya–akurasi BACS mendominasi atau menyamai
  Full/SH/Random pada beberapa anggaran optimasi
  $b \in \{8, 16, 32, 64\}$.
- **H5 (optimizer):** *warm-start* + *early-stop* CMA mengurangi biaya
  optimasi tanpa penurunan strict EM yang melebihi $\delta$.
- **H6 (kriteria eliminasi):** kriteria retensi top-$k$ berbasis bootstrap
  mengeliminasi lebih banyak kandidat daripada LCB-Bonferroni v2 pada
  elimination error yang sama atau lebih rendah.

---

## 4. Metode BACS

### 4.1 Gagasan inti

Berbeda dari v2 yang menetapkan jadwal seleksi dan anggaran CMA secara
terpisah, BACS memandang seleksi dan optimasi sebagai **satu batas anggaran**.
Seleksi berhenti ketika risiko kehilangan kandidat top-$k$ melewati ambang;
CMA memakai sisa anggaran tetapi dibatasi 64 iterasi agar tidak melebihi
protokol Full. Jika seleksi mahal, anggaran CMA dipangkas di bawah 64; jika
seleksi murah, CMA tetap 64 dan penghematan muncul sebagai **pengurangan total
biaya**. *Early-stop* CMA mengembalikan anggaran yang tidak terpakai sebagai
penghematan nyata.

### 4.2 Pseudocode

```
Input : pool C (|C| = M = 64), support S (|S| = Ns = 32), k = 8,
        total budget B (forward-pass), risk tau = 0.05,
        bootstrap B_boot = 200, patience P, epsilon
Output: selected top-k, weights w*, rincian biaya

1. schedule <- [8, 16, 32]            # mulai dari 8, bukan 4
   active <- C; history <- {}; prev <- 0; B_sel <- 0
2. for n in schedule:
       evaluasi active pada S[prev:n]  (batch besar, pre-tokenized)
       B_sel += |active| * (n - prev); prev <- n
       if |active| <= k: break
       # posterior probability of top-k via paired bootstrap
       for b in 1..B_boot:
           resample indices of S[:n] with replacement
           mean_b[i] <- mean(history[i][resample]) for i in active
           topk_b <- k candidates with smallest mean_b
       p_i <- frequency(i in topk_b) / B_boot
       # retain candidates whose top-k probability is not negligible,
       # plus always retain the current top-k by full-prefix mean
       survivors <- {i : p_i >= tau} U top-k(mean(history))
       active <- survivors
       if B_sel >= 0.75 * B: break        # cost guard
3. selected <- top-k(active by mean loss on all evaluated support)
4. B_opt <- B - B_sel
   b <- clip(floor(B_opt / Ns), b_min, b_max)
5. w0 <- argmin support loss among {uniform, one-hot best single}
6. run CMA(budget=b, init=w0) with early-stop:
       stop if best objective has not improved by > epsilon
       for P consecutive evaluations
7. return selected, w*, {B_sel, b_used, total cost}
```

### 4.3 Mengapa kriteria ini berbeda dari v2

- **Risiko top-$k$, bukan selisih rata-rata.** v2 mengeliminasi hanya jika
  `LCB_paired(i, b) > 0`, yang sangat konservatif pada $n$ kecil. BACS
  mengeliminasi jika posterior probability bahwa $i$ berada di top-$k$
  berada di bawah $\tau$. Kandidat yang jelas jauh di atas batas top-$k$
  dapat dieliminasi lebih awal meskipun variansnya lebar.
- **Mulai dari $n = 8$.** Menghindari $t$ kritis ekstrem pada $n = 4$.
- **Anggaran bersama.** Seleksi yang mahal mengurangi anggaran CMA dan
  sebaliknya, sehingga total biaya terkontrol.
- **Batch dan pre-tokenisasi.** Support ditokenisasi sekali per
  `(task, seed)`; evaluasi memakai batch besar (target 32) untuk meningkatkan
  utilisasi GPU.
- **Warm-start dan early-stop.** CMA dimulai dari titik yang lebih baik dan
  berhenti ketika tidak ada perbaikan, sehingga biaya optimasi turun.

### 4.4 Posisi terhadap literatur

| Pekerjaan | Seleksi | Optimasi komposisi | Akuntansi biaya total | Fokus |
|---|---|---|---|---|
| LoraHub (2024) | acak | CMA-ES pada seluruh support | tidak | komposisi few-shot |
| Successive Halving (2013/2016) | eliminasi fraksi tetap | tidak ada | tidak | seleksi kandidat |
| LoRAuter (2026, preprint) | SH untuk satu adapter terbaik per tugas | fusi ruang keluaran | sebagian | perutean tingkat tugas |
| Staged confidence-bound | LCB-Bonferroni | CMA budget tetap | seleksi saja | seleksi top-$k$ |
| **BACS (v3)** | **retensi top-$k$ berbasis bootstrap** | **CMA warm-start + early-stop** | **ya (seleksi + optimasi)** | **Pareto biaya–akurasi** |

Kebaruan BACS bukan satu komponen tunggal, melainkan **kombinasi dan
akuntansi**: (a) kriteria eliminasi berbasis risiko retensi top-$k$, (b)
alokasi anggaran bersama seleksi–optimasi, dan (c) evaluasi Pareto dengan
biaya total. Komponen individual (racing, SH, CMA) sudah ada di literatur dan
tidak diklaim sebagai yang pertama.

---

## 5. Perubahan implementasi

### 5.1 Wajib (core v3)

1. **Total-cost accounting.** Setiap baris mencatat `sel_evals`, `opt_evals`,
   `total_evals`, `sel_time`, `opt_time`, `total_time`, `b_used`,
   `early_stop_step`.
2. **Pre-tokenisasi.** `tokenize_samples()` sekali per split;
   `compute_losses_from_tokens()` menerima tensor, bukan teks. Menghilangkan
   tokenisasi berulang pada setiap kandidat dan setiap langkah CMA.
3. **Batch besar.** `EVAL_BATCH_SIZE = 32` (support) dan `TEST_BATCH_SIZE = 16`
   (uji memori; turunkan jika OOM).
4. **Kriteria BACS.** `select_bacs()` dengan bootstrap top-$k$ retention.
5. **Warm-start + early-stop CMA.** `optimize_composition_cma_gpu()` diberi
   `init_weights`, `patience`, `epsilon`, dan mengembalikan `b_used`.
6. **Urutan kebijakan acak per `(task, seed)`.** Mengurangi bias urutan.
7. **Checkpoint v3 terpisah.** `results_v3/`, `run_signature` berbeda; jangan
   mencampur dengan `results_v2/`.

### 5.2 Opsional (ablation/P1)

8. **Fusi ruang keluaran** $h' = Wx + \sum_i w_i B_i A_i x$ sebagai mode
   komposisi alternatif. Ini menghapus suku silang dan menyelaraskan dengan
   LoRAuter. Implementasi memerlukan hook per lapisan LoRA; jadwalkan sebagai
   ablation, bukan metode utama, agar scope tetap terkendali.
9. **Ridge/least-squares warm start** dari loss per-adapter (jika waktu
   memungkinkan).

---

## 6. Desain eksperimen

### 6.1 Tugas dan seed

- **Tugas (6):** 4 tugas v2 (`reasoning_about_colored_objects`,
  `boolean_expressions`, `date_understanding`,
  `logical_deduction_five_objects`) + 2 tugas baru yang dipilih lewat pilot
  zero-shot.
- **Pilot pemilihan tugas:** evaluasi base model pada 27 config
  `lukaemon/bbh`, 32 contoh/config. Pilih 2 tugas dengan akurasi base di
  rentang 10–60% (menghindari floor/ceiling) dan variasi antar-seed yang
  cukup. **Pre-registrasi pilihan sebelum run utama.**
- **Seed (6):** 42, 100, 2025, 777, 999, 1234.
- **Syarat kelayakan tugas (dikunci sebelum run):** setiap tugas harus punya
  $\ge 6 \times 40 = 240$ item agar test fold 6 seed dapat saling lepas. Tiga
  config `lukaemon/bbh` gagal syarat ini dan **tidak boleh dipilih**:
  `penguins_in_a_table` (146), `snarks` (178), `causal_judgement` (187).
  `scripts/select_tasks_v3.py` menyaring ketiganya secara otomatis; ini
  kriteria ketersediaan data, bukan hasil eksperimen.
- **Test fold:** 40 item/seed; $6 \times 40 = 240 \le 250$ item/tugas;
  fold saling lepas lintas seed.
- **Support:** $N_s = 32$, diambil dari sisa item; catat bahwa support dapat
  tumpang tindih lintas seed (keterbatasan yang dicatat untuk seluruh benchmark).

### 6.2 Kebijakan

| Kebijakan | Deskripsi |
|---|---|
| Full Evaluation | evaluasi 64 kandidat pada 32 support + CMA budget 64 |
| Successive Halving | jadwal [8,16,32], fraksi tetap + CMA budget 64 |
| Random Subset | 8 kandidat acak + CMA budget 64 |
| Staged confidence-bound | LCB-Bonferroni [4,8,16,32] + CMA budget 64 |
| **BACS (usulan)** | bootstrap top-$k$ retention [8,16,32] + alokasi anggaran + CMA warm-start/early-stop |

**Klarifikasi implementasi (2026-12-16).** "Anggaran total yang sama" pada RQ
berarti **batas atas bersama** $B = 4.096$ forward-pass untuk seleksi + CMA,
bukan pengeluaran yang dipaksa sama. Baseline memakai 64 iterasi CMA seperti
protokol pembanding; BACS memakai
`b = clip(floor((B - sel_evals) / Ns), 8, 64)`, sehingga total biaya BACS tidak
melebihi Full. Perbedaan total biaya antar-kebijakan karena itu **bagian dari
hasil**, bukan diseimbangkan secara paksa. Evaluasi warm-start (2 x $N_s$) dan
waktunya dihitung terpisah lalu dimasukkan ke total biaya dan total waktu
adaptasi. Sebagai konsekuensi, `TOTAL_BUDGET_FORWARD_PASSES` membatasi seleksi +
CMA; total dengan warm-start dilaporkan sebagai `total_evals`.

### 6.3 Matriks eksperimen dan estimasi runtime

| Blok | Tugas × Seed × Kebijakan | Baris | Estimasi |
|---|---:|---:|---:|
| Utama (B = 4.096) | 6 × 6 × 5 | 180 | ~3,5–5 jam |
| Baseline (base, best single, uniform) | 6 × 6 × 3 | 108 | ~1–1,5 jam |
| Ablation anggaran CMA $b \in \{8,16,32\}$ | 2 × 3 × 4 | 72 | ~1–1,5 jam |
| Ablation metode (tanpa warm-start, tanpa early-stop, $\tau$, iso-cost $b_{\max}=128$) | 2 × 3 × 5 | 30 | ~0,7 jam |
| **Total** | | **~390** | **~6–8 jam GPU** |

Estimasi memakai sekitar 1,2 menit/baris. Pre-tokenisasi dan batch besar
diharapkan menurunkan waktu, tetapi early-stop dan variasi tugas dapat
memengaruhi runtime. Jalankan bertahap dengan checkpoint; prioritaskan blok
utama, lalu ablation.

### 6.4 Kontrol

- Model: `google/flan-t5-large`, FP16, revision commit dicatat.
- Dataset: `lukaemon/bbh`, revision dicatat, fingerprint split.
- Adapter: 64 adapter `lorahub/flan_t5_large-*`, manifest dan checksum dicatat.
- $k = 8$, L1 $0,05 \times \mathrm{mean}(|w|)$, bounds $[-1.5, 1.5]$.
- Semua kebijakan memakai harness v3 yang sama (pre-tokenisasi, batch besar).
- Urutan kebijakan diacak per `(task, seed)` dengan seed turunan tetap.
- Peak VRAM diukur terpisah untuk seleksi dan optimasi.

---

## 7. Analisis statistik dan koreksi pasca-run

- **Data:** 36 pasangan `(task, seed)` pada 6 tugas. Seed berada di dalam tugas; karena itu 36 pasangan tidak diperlakukan sebagai 36 klaster independen.
- **Inferensi primer yang digunakan pada reanalisis:** selisih dirata-ratakan per tugas, exact sign-flip pada $2^6=64$ kemungkinan tanda, lalu koreksi Holm untuk tiga hipotesis. P-value seed-pair dari ekspor awal dipertahankan sebagai sensitivitas saja.
- **Interval:** percentile cluster bootstrap 90%/95% atas enam tugas. Tidak ada hierarchical bootstrap pada artefak yang dijalankan meskipun sempat tercantum pada rencana; metode tersebut tidak diklaim sebagai hasil.
- **Non-inferioritas:** margin $\delta=5,0$ poin; H2 membutuhkan uji satu arah setelah Holm dan batas bawah CI 90% raw di atas $-\delta$.
- **Item-level:** McNemar eksak pada prediksi mentah tersedia sebagai analisis sekunder; dependensi tugas tetap harus dipertimbangkan saat menafsirkan hasil keseluruhan.
- **Hasil reanalisis:** H1 waktu p task-level 0,0625, Holm 0,125 (tidak didukung); H2 EM p task-level 0,015625, Holm 0,046875 dan CI 90% raw [+0,69; +3,89] (didukung tipis pada enam tugas); H3 error p task-level 0,6875, Holm 0,6875 (tidak didukung).
- **Pelaporan:** hasil per tugas, arah selisih, biaya nyata, dan hipotesis yang tidak didukung dilaporkan apa adanya. JSON rinci ada di `docs/results-v3-reanalysis.json`.

---

## 8. Ancaman validitas dan mitigasi

| Ancaman | Mitigasi |
|---|---|
| Hanya 6 tugas; cluster bootstrap 6 klaster masih berdaya rendah | Laporkan per-tugas, exact task sign-flip, dan effect size; jangan klaim generalisasi populasi. Hierarchical bootstrap belum dijalankan. |
| Kebisingan waktu dan efek urutan | Urutan kebijakan diacak per `(task, seed)`; pengukuran berulang 3× yang direncanakan tidak tersedia, sehingga waktu satu kali per pasangan. |
| Realisasi anggaran berbeda antarkebijakan | Laporkan seleksi, warm-start, optimizer, evaluasi total, dan waktu; jangan menyebut desain iso-cost jika pengeluaran aktual berbeda. |
| Pemilihan tugas bias | Protokol menyebut pilot zero-shot; tugas tambahan tercatat, tetapi JSON pilot tidak ada dalam arsip dan dokumen preregistrasi belum bertanggal/ditandatangani. Klaim urutan waktu harus dibatasi. |
| Pool adapter $M = 64$ kecil | Nyatakan sebagai pool terkontrol; jangan klaim skala ribuan adapter |
| Komposisi ruang parameter memuat suku silang | Metode utama tetap ruang parameter (seperti LoraHub); fusi ruang keluaran sebagai ablation/P1 |
| Early-stop menurunkan akurasi | Uji sebagai ablation; jika merugikan, nonaktifkan dan andalkan alokasi anggaran |
| Banyak uji | Holm untuk primer; ablation dilabeli eksploratif tanpa koreksi |

---

## 9. Deliverables

1. `docs/v3-design.md` (dokumen ini).
2. `notebooks/colab_experiment_v3.ipynb` — notebook v3 yang dapat dijalankan,
   terpisah dari v2.
3. `tests/test_v3_pure.py` (atau `scripts/check_v3_pure.py`) — uji CPU untuk
   fungsi murni: bootstrap top-$k$ probability, alokasi anggaran, early-stop,
   pre-tokenisasi shape, dan total-cost accounting.
4. `docs/results-v3-analysis.md` — setelah run GPU.
5. Pembaruan `docs/research-portfolio.md`, `docs/research-audit.md`, dan
   `README.md` dengan status dan hasil v3.

---

## 10. Risiko dan fallback

- **Jika BACS tidak mendominasi Pareto:** laporkan sebagai temuan negatif
  yang jujur. Dalam kasus ini, kontribusi terkuat tetap **akuntansi biaya
  total** dan bukti bahwa optimasi mendominasi biaya; naskah dapat
  diposisikan sebagai studi benchmark/negative result (jalur SINTA 3/4).
- **Jika early-stop merugikan akurasi:** nonaktifkan early-stop, pertahankan
  alokasi anggaran dan warm-start.
- **Jika 6 tugas terlalu mahal:** turunkan ke 5 tugas atau 5 seed, tetapi
  jangan mengubah aturan setelah melihat hasil.
- **Jika fusi ruang keluaran tidak selesai:** tetap sebagai keterbatasan dan
  agenda lanjutan; jangan klaim kesetaraan dengan LoRAuter.

---

## 11. Penilaian pasca-run dan kesiapan publikasi

Kriteria awal di bawah adalah daftar kerja, bukan standar akreditasi resmi atau jaminan penerimaan jurnal.

| Kriteria internal | Status pada artefak v3 |
|---|---|
| Biaya total menjadi metrik utama | **Terpenuhi secara deskriptif:** BACS 36,19 s/1.476 evaluasi vs Full 44,35 s/2.656 evaluasi. H1 tidak melewati Holm pada enam rerata tugas. |
| Non-inferioritas strict EM, margin 5 poin | **Didukung tipis** pada reanalisis tingkat tugas: Holm p=0,046875; CI 90% raw [+0,69; +3,89]. Hanya enam klaster. |
| Error eliminasi lebih rendah daripada SH | **Tidak terpenuhi:** BACS 0,0347 vs SH 0,0313; Holm p=0,6875. |
| Ablation komponen | Artefak method/budget ablation tersedia, tetapi eksploratif, cakupan terbatas, dan tidak mengisolasi semua interaksi. |
| Reproducibility | CSV, prediksi, split, config, hash dan trace tersedia; `git_commit=null`, task-pilot JSON tidak ada dalam ZIP, dan dokumen preregistration tidak bertanggal/ditandatangani. |
| Replikasi waktu/eksternal | Belum ada pengukuran waktu berulang, model kedua, atau pustaka adapter kedua. |

**Kesimpulan:** proyek ini sudah cukup matang untuk portofolio praktikum yang jujur dan dapat menjadi draf naskah/benchmark. Paket yang ada belum cukup untuk menyebutnya siap SINTA 2. SINTA 3 mungkin target yang lebih masuk akal setelah penguatan metodologi, provenance, literatur, validasi tambahan, dan pemilihan jurnal; peringkat/penerimaan tidak dapat dijanjikan dari hasil ini saja.
