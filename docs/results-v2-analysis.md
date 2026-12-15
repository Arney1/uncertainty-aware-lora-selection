# Analisis Hasil v2 (run `ed3b757ab0bd7b32`)

Dokumen ini merangkum hasil eksekusi notebook v2 dari arsip
`results_v2-20261215T212648Z-1-001.zip`. Dokumen ini adalah **analisis teknis**,
bukan draf akhir artikel.

## 1. Provenance dan kelengkapan

- GPU: Tesla T4, VRAM total 14,56 GiB; ambang pelaporan 8.192 MB tidak di-*enforce*.
- Base model: `google/flan-t5-large`, commit `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`.
- Dataset: `lukaemon/bbh`, revision `982bb89fd79532a8ac676a61fc42eb1aeec63f99`.
- 4 tugas BBH × 5 seed = 20 pasangan `(task, seed)`.
- 4 kebijakan × 20 pasangan = **80 baris utama**; semuanya lengkap.
- 40 baris baseline tambahan dan 6 baris OFAT eksploratif tersedia.
- `git_commit` bernilai `null` karena run tidak dijalankan dari checkout git yang bersih.
  Simpan notebook, `run_config.json`, dan `summary_v2.json` bersama hasil.

## 2. Hasil utama

| Kebijakan | Evaluasi seleksi (rata-rata) | Rasio vs Full | Waktu adaptasi (detik) | Penghematan waktu vs Full | Elim. error | Strict EM | Relaxed EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Evaluation | 2.048 | 100,0% | 109,22 | 0,0% | 0,000 | 42,81% | 42,81% |
| Uncertainty Staged | 1.514,8 | 73,96% | 114,22 | **−4,59%** | 0,00625 | **44,58%** | 44,58% |
| Successive Halving | 640 | 31,25% | 84,62 | 22,52% | 0,1125 | 43,44% | 43,44% |
| Random Subset | 0 | 0,0% | 56,61 | 48,17% | 0,9125 | 41,56% | 41,88% |

Waktu adaptasi = waktu seleksi + waktu optimasi CMA-ES; generasi test diukur terpisah.
Peak VRAM rata-rata sekitar 2.050 MB dan maksimum sekitar 2.176 MB, jauh di bawah
ambang pelaporan 8.192 MB.

### Ringkasan per tugas (strict EM, waktu adaptasi)

| Tugas | Full | Staged | SH | Random |
|---|---:|---:|---:|---:|
| `reasoning_about_colored_objects` | 40,83% / 125,28 s | 41,67% / 119,84 s | 40,83% / 91,77 s | 42,92% / 63,10 s |
| `boolean_expressions` | 53,75% / 81,03 s | 54,17% / 94,28 s | **55,83%** / 69,38 s | 52,50% / 43,38 s |
| `date_understanding` | 36,67% / 94,04 s | **40,00%** / 90,58 s | 36,25% / 75,36 s | 30,83% / 49,06 s |
| `logical_deduction_five_objects` | 40,00% / 136,52 s | **42,50%** / 152,20 s | 40,83% / 101,96 s | 40,00% / 70,90 s |

Staged lebih akurat dari Full pada 3 dari 4 tugas, tetapi juga lebih lambat dari Full
pada 2 dari 4 tugas. Tidak ada keunggulan waktu yang konsisten.

### Baseline komposisi

| Baseline | Strict EM |
|---|---:|
| Base model tanpa adapter | 29,38% |
| Single adapter terbaik dari Full | 40,21% |
| Komposisi bobot seragam (Full/Staged) | 36,67% |
| Komposisi bobot seragam (SH) | 36,35% |
| Komposisi bobot seragam (Random) | 30,21% |

Optimasi bobot CMA-ES meningkatkan hasil dibanding komposisi seragam dan single
adapter, tetapi variasi antar-kebijakan seleksi tidak besar.

## 3. Uji hipotesis primer

### H1 — Staged lebih cepat daripada Full

- Rata-rata selisih: **+5,01 detik** (Staged lebih lambat).
- 95% cluster bootstrap CI: **[-4,45; 14,47]**.
- Sign-flip satu arah (`less`), 20 pasangan seed: **p = 0,973**.
- Sign-flip pada 4 rata-rata tugas: **p = 0,8125**.
- Holm: **p = 0,973**; **tidak didukung**.

Arah efek tidak konsisten: Staged lebih cepat pada `reasoning_about_colored_objects`
(−5,45 s) dan `date_understanding` (−3,46 s), tetapi lebih lambat pada
`boolean_expressions` (+13,26 s) dan `logical_deduction_five_objects` (+15,68 s).

### H2 — Non-inferioritas strict EM (margin δ = 5 poin)

- Selisih rata-rata mentah: **+1,77 poin** (Staged − Full).
- 95% cluster bootstrap CI: **[0,63; 2,92]**; 90% CI: **[0,73; 2,71]**.
- Sign-flip non-inferioritas, 20 pasangan seed: **p = 0,00015**.
- Sign-flip pada 4 rata-rata tugas: **p = 0,0625**.
- Holm: **p = 0,00045**; **didukung secara non-inferioritas**.

Ini **bukan bukti superioritas**: uji McNemar item-level Staged vs Full
(97 item hanya benar di Staged, 80 hanya benar di Full) memberi **p = 0,229**.
Kesimpulan yang tepat: “tidak terbukti lebih buruk dari margin 5 poin”, bukan
“Staged lebih akurat secara signifikan”.

### H3 — Eliminasi Staged lebih rendah daripada SH

- Rata-rata elimination error: Staged **0,00625** vs SH **0,1125**.
- Selisih: **−0,10625**; 95% CI **[-0,21875; −0,05]**.
- Sign-flip, 20 pasangan seed: **p = 0,0033**; 4 rata-rata tugas: **p = 0,0625**.
- Holm: **p = 0,0066**; **didukung pada uji pasangan seed**.

Namun, perbedaan elimination error tidak diterjemahkan menjadi perbedaan akurasi:
Staged vs SH strict EM hanya **+1,15 poin**, p = 0,55. SH juga hanya membuang
sebagian kecil top-8, dan pada banyak tugas akhirnya memiliki EM yang sama atau
sedikit lebih tinggi.

## 4. Mengapa Staged tidak menghemat waktu?

### 4.1 Eliminasi sangat konservatif

Rata-rata diagnostik tahap Staged:

| Tahap support | Kandidat aktif sebelum tahap | Kandidat dieliminasi | Sisa setelah tahap | t kritis (rata-rata) |
|---:|---:|---:|---:|---:|
| 4 | 64,0 | 2,5 | 61,5 | 8,37 |
| 8 | 61,5 | 7,1 | 54,4 | 4,26 |
| 16 | 54,4 | 18,3 | 36,1 | 3,33 |
| 32 | 36,1 | 12,9 | 23,2 | 2,77 |

Dengan koreksi Bonferroni pada 64 kandidat, `alpha_stage` di tahap awal sekitar
0,0018 dan `t` kritis sangat besar (8,37 pada df = 3). Akibatnya hampir tidak ada
kandidat yang berani dieliminasi sampai tahap 16–32. Metode mempertahankan top-8
dengan sangat baik, tetapi terutama karena **terlalu banyak kandidat yang
dipertahankan**, bukan karena pemeringkatan yang sangat tepat.

### 4.2 Batch kecil tidak efisien di GPU

Throughput seleksi:

- Full: sekitar **39,1 evaluasi/detik**.
- Staged: sekitar **26,2 evaluasi/detik**.
- SH: sekitar **22,9 evaluasi/detik**.

Staged mengevaluasi tahap awal dengan batch 4/8 contoh, sehingga GPU kurang
terpakai dan overhead injeksi adapter/tokenisasi relatif besar. Karena itu,
pengurangan jumlah evaluasi tidak proporsional dengan pengurangan waktu.

### 4.3 Optimasi CMA-ES mendominasi waktu total

Waktu optimasi sekitar **56,5 detik** untuk semua kebijakan. Full menghabiskan
sekitar 52,4 detik untuk seleksi, sedangkan Staged 57,8 detik; total waktu Staged
justru lebih besar. Untuk memperbaiki klaim efisiensi, redesign harus menyerang
**total biaya adaptasi**, bukan hanya jumlah evaluasi seleksi.

## 5. OFAT eksploratif (2 seed, 1 tugas)

| Kondisi | Rasio evaluasi | Penghematan waktu | Selisih strict EM (Staged − Full) |
|---|---:|---:|---:|
| M=32, Ns=32 | 68,75% / 64,84% | −0,19% / +0,99% | −2,08 / −2,08 |
| M=64, Ns=16 | 100,0% / 99,22% | −21,03% / −21,64% | −6,25 / −8,33 |
| M=64, Ns=32 | 78,91% / 69,14% | −5,74% / +0,84% | +6,25 / +2,08 |

Hasil OFAT tidak konsisten dan hanya 2 seed; jangan dijadikan inferensi
konfirmatori. Mengurangi `Ns` menjadi 16 membuat Staged hampir tidak memangkas
dan menurunkan EM.

## 6. Interpretasi jujur

1. **H1 gagal**: tidak ada bukti bahwa Staged mengurangi waktu adaptasi total.
2. **H2 didukung secara non-inferioritas**, tetapi bukan superioritas; efek
   akurasi kecil dan tidak signifikan secara item-level.
3. **H3 didukung**, tetapi terutama karena Staged sangat konservatif; ini tidak
   otomatis berarti komposisi akhir lebih baik.
4. **Random Subset tetap baseline yang kuat**: paling cepat, 0 evaluasi seleksi,
   dan EM tidak jauh berbeda secara statistik.
5. **SH adalah kompromi yang kuat**: 31,25% evaluasi, 22,5% lebih cepat dari Full,
   dengan elimination error kecil dan EM setara Staged secara statistik.
6. **Komposisi tetap berguna**: CMA-ES mengungguli komposisi seragam dan single
   adapter, tetapi pemilihan subset belum terbukti menjadi sumber utama
   keunggulan.

## 7. Implikasi untuk publikasi

- Sebagai **paper metode yang menjanjikan kemenangan efisiensi**, hasil v2 belum
  cukup: H1 gagal dan tidak ada superioritas akurasi.
- Sebagai **paper benchmark/negative result**, hasil ini cukup kuat dan jujur:
  “uncertainty-aware staged selection preserves top-8 retention but does not
  reduce end-to-end wall-clock cost; simple SH/random baselines remain strong.”
- Untuk **SINTA 2**, diperlukan v3 dengan redesain metode yang menyerang total
  biaya (top-k racing adaptif, batch efisien, budget optimization) dan evaluasi
  yang lebih luas. Untuk **SINTA 3/4 atau venue lokal**, v2 dapat diposisikan
  sebagai studi terkontrol dengan temuan campuran/negatif.

## 8. Rekomendasi tindak lanjut

1. Bekukan hasil v2 dan simpan artefak apa adanya.
2. Perbarui portofolio: ganti tabel pilot/v1 dengan hasil v2 dan tambahkan
   diskusi H1 gagal, H2 non-inferioritas, H3 konservatif.
3. Jika target SINTA 2: rancang v3 dengan (a) top-k racing/adaptive allocation,
   (b) pengukuran total biaya termasuk optimizer, (c) batch/pre-tokenisasi,
   (d) perluasan tugas/pool/baseline, dan (e) analisis output-space vs
   parameter-space composition.
4. Jika target cepat: siapkan manuskrip benchmark/negative result untuk SINTA 3/4
   atau konferensi lokal, lalu gunakan v2 sebagai pilot untuk v3.
