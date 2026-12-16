# Portofolio Praktikum Metodologi Penelitian

## Modul 01–14 mengikuti panduan; Modul 15 adalah paket UAS

- **Mata kuliah:** Metodologi Penelitian (25TI3102)
- **Program Studi:** Sarjana Terapan (D4) Teknik Informatika
- **Jurusan:** Teknik Komputer dan Informatika, Politeknik Negeri Bandung
- **Kelas:** 3B-D4
- **Penyusun:** Arkan Ramadhan Nugraha (241524033) dan Ihsan Fauzi (241524048)
- **Versi dokumen:** 16 Desember 2026

> **Status dan batas klaim.** Eksperimen v3 sudah dijalankan di Tesla T4 dan tersimpan dalam arsip `v3-results/uncertainty-aware-lora-selection-20261216T063229Z-1-001.zip` (run signature `8aaf2580bbf314c0`). Hasil utama mengarah pada penghematan biaya dan waktu, tetapi bukti statistik lebih terbatas daripada yang tersirat dalam ringkasan awal. Reanalisis tingkat klaster menggunakan enam tugas sebagai unit inferensi: H1 (waktu) tidak lolos Holm; H2 (non-inferioritas strict EM) lolos tipis; H3 (error eliminasi vs Successive Halving) tidak didukung. Rincian dan skrip koreksi tersedia di `docs/results-v3-analysis.md`, `docs/results-v3-reanalysis.json`, dan `scripts/reanalyze_v3_clusters.py`.
>
> Modul 15 merangkum pekerjaan UAS: proposal final 5–10 halaman, Research Canvas satu halaman, repositori, dan log evaluasi. Defense dan peer review tidak pernah terlaksana selama praktikum, jadi tidak ada masukan atau revisi pasca-defense yang dapat dilaporkan. Portofolio menyatakan kondisi itu secara terbuka dan tidak mengarang umpan balik.

---

## Lembar Kerja Modul 01: Eksplorasi Komponen dan Alur Riset

**Domain:** Natural Language Processing (NLP), khususnya adaptasi model bahasa menggunakan pustaka adapter LoRA.

1. **Pertanyaan awal.** Dapatkah sistem memilih beberapa adapter LoRA dari pustaka besar dengan biaya lebih rendah, tanpa kehilangan terlalu banyak kualitas setelah adapter digabungkan?
2. **Mengapa perlu penelitian.** Tutorial dapat menjelaskan cara memuat dan menggabungkan adapter. Tutorial tidak menjawab apakah penilaian loss setiap adapter pada sedikit contoh support dapat memprediksi kualitas gabungan, atau apakah penghematan evaluasi benar-benar mengurangi waktu total. Jawabannya perlu eksperimen berpasangan dengan baseline dan data test yang terpisah. Hasil negatif juga mungkin.
3. **Alur riset yang dipakai.** Masalah biaya seleksi → literatur tentang komposisi LoRA dan racing kandidat → desain BACS → benchmark BBH → analisis biaya, strict EM, dan batasan → pelaporan artefak dan temuan.

Prinsip yang dijaga sejak awal: pertanyaan penelitian menentukan metode dan metrik; bukan memilih metode lebih dulu lalu mencari pertanyaan yang cocok.

---

## Lembar Kerja Modul 02: Problem Statement dan Bukti Empiris

### A. Kondisi ideal
Pada adaptasi few-shot, sistem dapat menyaring kandidat dan mengoptimalkan komposisi dengan anggaran terbatas. Penghematan harus tampak pada **biaya adaptasi total** dan kualitas test yang tetap dapat diterima, bukan hanya pada penghitung evaluasi seleksi.

### B. Kondisi aktual dan masalah
Dengan 64 kandidat dan 32 contoh support, Full Evaluation melakukan 2.048 evaluasi kandidat–contoh pada tahap seleksi, sebelum biaya warm-start dan optimasi komposisi dihitung. Penyaringan agresif berpotensi menghapus kandidat berguna; penyaringan konservatif dapat menghabiskan waktu tanpa mengurangi biaya total. Karena itu, penelitian ini mengukur seleksi, warm-start, optimasi CMA, waktu adaptasi, dan kualitas test sebagai satu rangkaian, bukan menilai efisiensi dari penghitung seleksi saja.

Masalah ini adalah **masalah metodologis pada benchmark**, bukan klaim bahwa suatu layanan atau kelompok pengguna tertentu saat ini mengalami kerugian terukur. Penelitian tidak mengukur dampak sosial, biaya cloud rupiah, atau beban pengguna akhir.

### C. Bukti dan batas interpretasi

| Bukti | Temuan | Batas klaim |
|---|---|---|
| Perhitungan desain | `64 × 32 = 2.048` evaluasi kandidat–support pada seleksi penuh. | Jumlah operasi, bukan pengukuran waktu dengan sendirinya. |
| Hasil benchmark | BACS: 1.476 evaluasi total, 36,19 detik, strict EM 47,71%; Full: 2.656 evaluasi, 44,35 detik, strict EM 45,49%. | Rerata deskriptif dari enam tugas × enam seed; H1 waktu tidak didukung setelah koreksi Holm pada enam klaster, dan waktu tidak diulang pada kondisi identik. |
| Literatur LoraHub | Ablasi pre-filter loss pada *Reasoning about Colored Objects* turun dari 40,0% menjadi 33,3%, walaupun rerata BBH di tabel ablasi naik tipis 34,7% menjadi 35,4%. | Ini ablasi robustness; pipeline utama LoraHub memilih kandidat secara acak. Bukan benchmark waktu adaptasi terkontrol. |

---

## Lembar Kerja Modul 03: Tujuan, Research Questions, dan Indikator

**Tujuan umum:** Menguji apakah BACS—seleksi adapter berbasis peluang retensi Top-8 yang dipadukan dengan warm-start dan early-stop CMA—memberi trade-off biaya adaptasi dan strict EM yang lebih baik daripada Full Evaluation dan baseline pembanding pada enam tugas BBH.

| RQ | Pertanyaan | Indikator dan cara menjawab |
|---|---|---|
| **RQ1 – efisiensi dan kualitas** | Bagaimana perbedaan waktu adaptasi total dan strict EM BACS terhadap Full Evaluation pada `M=64`, `k=8`, `Ns=32`? | Selisih waktu dan strict EM, CI klaster, serta uji sign-flip pada rerata enam tugas. |
| **RQ2 – trade-off biaya** | Bagaimana BACS bertukar biaya evaluasi, waktu, strict EM, dan error eliminasi dibanding SH, Random Subset, dan Staged confidence-bound? | Evaluasi seleksi + warm-start + optimasi, detik, strict EM, dan ketidakcocokan Top-8. Analisis utama bersifat deskriptif/eksploratif di luar tiga hipotesis primer. |
| **RQ3 – retensi kandidat** | Apakah error eliminasi BACS lebih rendah daripada Successive Halving? | `1 − |S_metode ∩ S_full|/8`, dihitung pada pasangan tugas-seed yang sama; uji primer H3. |

Semua RQ dapat dijawab oleh log komputasi dan prediksi mentah. RQ2 tidak ditafsirkan sebagai generalisasi ke model, hardware, atau dataset lain.

---

## Lembar Kerja Modul 04: Penelusuran dan Matriks Literatur

### A. Strategi penelusuran

**Sumber yang relevan:** ACL Anthology, prosiding ICLR/ICML/NeurIPS/COLM, PMLR, IEEE Xplore, ACM Digital Library, Google Scholar, dan arXiv untuk preprint terbaru. Kata kunci disusun dalam tiga kelompok:

1. `("LoRA" OR "low-rank adaptation" OR adapter*) AND (composition OR merging OR routing OR retrieval) AND (few-shot OR cross-task)`
2. `(adapter* OR LoRA OR "model selection") AND ("successive halving" OR racing OR "best arm identification" OR uncertainty OR "confidence bound")`
3. `(LoRA OR adapter*) AND (routing OR "task representation" OR retrieval) AND (composition OR fusion)`

Bibliografi inti diperiksa terhadap naskah lengkap dan metadata venue sebagaimana dicatat dalam audit literatur proyek. **Log jumlah hasil per database, ekspor Zotero/Mendeley, dan tanggal pencarian per query belum tersimpan**, sehingga tidak dibuat angka PRISMA atau klaim bahwa penelusuran ini sistematis. Sebelum artikel jurnal diajukan, pencarian perlu diulang, dicatat tanggalnya, dan diekspor melalui reference manager.

### B. Matriks sintesis inti

Sepuluh karya pertama adalah publikasi primer 2022–2025; sembilan di antaranya terbit 2023–2025. LoRAuter ditambahkan sebagai preprint 2026 dan tidak dihitung sebagai publikasi peer-reviewed.

| Karya | Metode dan evaluasi | Hubungan dengan penelitian / batas yang relevan |
|---|---|---|
| Huang et al. (2024), **LoraHub**, COLM | Komposisi parameter LoRA dengan CMA-ES; FLAN-T5-large, few-shot BBH. | Dasar paling dekat. Pipeline utama menyampel kandidat acak; pre-filter loss ada sebagai ablasi dan dampaknya berbeda antar-tugas. Tidak mengisolasi wall-clock seleksi bertahap seperti studi ini. |
| Zhao et al. (2024), **LoraRetriever**, Findings of ACL | Embedding input mengambil top-k LoRA untuk tugas campuran; evaluasi pada Flan-v2. | Menyeleksi berdasarkan kemiripan input, bukan loss berlabel pada support sasaran yang sama. |
| Wang et al. (2024), **LoRA-Flow**, ACL | Gerbang fusi dinamis per lapisan/langkah token; sekitar 200 contoh latih. | Mengatur fusi setelah adapter relevan diketahui; rezim datanya lebih besar daripada 16–32 support. |
| Ostapenko et al. (2024), **Arrow / library of LoRAs**, ICML | Clustering pustaka dan routing zero-shot berbasis struktur spektral; tugas Flan-v2. | Routing tidak memakai loss few-shot berlabel untuk mempertahankan subset Top-8. |
| Sun et al. (2025), **Transformer-Squared**, ICLR | Adaptasi singular-value dan optimasi campuran vektor ahli dengan CEM/CEM-light. | Mengurangi biaya pencarian koefisien/prompt; bukan pruning pustaka adapter statis. |
| Yadav et al. (2023), **TIES-Merging**, NeurIPS | Trim, Elect Sign, dan Disjoint Merge untuk mengurangi interferensi parameter. | Membahas cara menggabungkan modul, bukan biaya memilih sejumlah adapter dari puluhan kandidat. |
| Chronopoulou et al. (2023), **AdapterSoup**, Findings of EACL | Rata-rata adapter domain berdasarkan kemiripan/clustering teks domain; GPT-2 dan perplexity. | Seleksi memanfaatkan teks domain baru tanpa label; bukan evaluasi support loss dan CMA-ES. |
| Ponti et al. (2023), **Combining Parameter-efficient Modules for Task-level Generalisation**, EACL | Pembelajaran bersama alokasi task–skill dengan relaksasi kontinu pada CrossFit/BabyAI. | Menunjukkan komposisi modul yang dipelajari, tetapi membutuhkan pelatihan bersama. Venue yang benar EACL, bukan ICLR. |
| Suzgun et al. (2023), **Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them**, Findings of ACL | Memperkenalkan BBH; membandingkan prompting answer-only/CoT pada model besar. | Landasan dataset. Paper BBH tidak mengevaluasi FLAN-T5-large. |
| Hu et al. (2022), **LoRA: Low-Rank Adaptation of Large Language Models**, ICLR | Adaptasi low-rank dengan jumlah parameter terlatih kecil. | Landasan teknis LoRA; bukan algoritma seleksi. |
| Dhasade et al. (2026), **LoRAuter**, arXiv preprint | Representasi tugas dan Successive Halving untuk routing adapter; fusi dilakukan pada ruang keluaran. | Pekerjaan terbaru yang dekat, tetapi memilih adapter per tugas dengan set validasi lebih besar; belum menguji paired uncertainty untuk subset Top-8 few-shot FLAN-T5/BBH. Statusnya preprint, bukan venue peer-reviewed. |
| Jamieson & Talwalkar (2016), **Non-stochastic Best Arm Identification and Hyperparameter Optimization**, AISTATS | Analisis Successive Halving untuk alokasi budget. | Fondasi lama untuk baseline racing; tidak dihitung dalam sepuluh publikasi terbaru. Successive Halving berasal dari garis kerja best-arm identification, termasuk Karnin et al. (2013). |

### C. Sintesis

Literatur ini memperlihatkan tiga kelompok keputusan yang sering dibahas terpisah: menemukan adapter yang relevan, menggabungkan parameter/keluaran beberapa adapter, dan membagi budget evaluasi kandidat. BACS menguji kombinasi keputusan tersebut pada satu setup terbatas: kandidat Top-8, support 32 contoh, optimasi CMA, dan pengukuran waktu nyata. Ini adalah kontribusi evaluatif/metodologis dalam konteks spesifik, bukan klaim bahwa konsep racing atau uncertainty-aware selection baru secara umum.

---

## Lembar Kerja Modul 05: Research Gap dan Kebaruan

### Kelemahan yang dituju

1. Mengurangi evaluasi seleksi belum tentu mengurangi biaya total ketika optimasi komposisi tetap mahal.
2. Ranking loss individual tidak otomatis memprediksi kualitas gabungan adapter.
3. Menghentikan kandidat terlalu dini dapat membuang pilihan yang berguna; mempertahankan terlalu banyak kandidat mempertahankan biaya.
4. Hasil benchmark yang hanya menghitung jumlah evaluasi dapat melewatkan perbedaan throughput dan waktu aktual.

### Jenis gap

- **Methodological gap:** pengalokasian biaya seleksi dan optimasi komposisi sebagai satu anggaran, dievaluasi lewat benchmark berpasangan.
- **Empirical gap:** hubungan antara biaya total, kualitas strict EM, dan ketepatan Top-8 belum cukup jelas pada setup FLAN-T5-large/BBH ini.

### Pernyataan kontribusi

Penelitian mengimplementasikan Budget-Aware Composition Selection (BACS): kandidat dievaluasi bertahap, peluang retensi Top-8 diperkirakan dengan bootstrap, dan anggaran yang tersisa dipakai untuk warm-start serta optimasi CMA yang dapat berhenti dini. Kontribusi empirisnya adalah membandingkan biaya total, strict EM, penggunaan VRAM, dan error eliminasi dengan Full, Successive Halving, Random Subset, dan Staged confidence-bound pada enam tugas BBH. Hasil mendukung pembahasan trade-off, tetapi tidak membuktikan seluruh hipotesis dan tidak memberikan jaminan teoretis false-elimination.

---

## Lembar Kerja Modul 06: Variabel dan Definisi Operasional

| Variabel | Peran | Operasionalisasi |
|---|---|---|
| Kebijakan seleksi | Bebas/kategorikal | Full Evaluation, BACS, Successive Halving, Random Subset, Staged confidence-bound. |
| Pustaka kandidat `M` | Kontrol utama | 64 adapter LoRA kompatibel dengan `google/flan-t5-large`; daftar, revision dan hash manifest dicatat. |
| Ukuran komposisi `k` | Kontrol | 8 adapter per kebijakan. |
| Support `Ns` | Kontrol utama | 32 contoh per tugas-run; digunakan seleksi, warm-start dan optimasi. |
| Waktu adaptasi | Terikat | Detik seleksi + warm-start + optimasi; tidak termasuk generasi test. Sinkronisasi GPU dicatat oleh notebook. |
| Biaya evaluasi total | Terikat | Jumlah evaluasi seleksi + warm-start + optimasi; metrik dan komponen dilaporkan terpisah. |
| Strict EM | Terikat utama kualitas | Persentase prediksi test yang sama persis setelah normalisasi yang ditetapkan di pipeline; prediksi per item disimpan. |
| Error eliminasi | Terikat seleksi | `1 − (|S_metode ∩ S_full| / 8)`; ukuran kesesuaian terhadap Top-8 Full, bukan oracle kualitas gabungan. |
| Peak VRAM | Terikat sumber daya | `torch.cuda.max_memory_allocated()`; maksimum yang tercatat dilaporkan terhadap ambang 8.192 MB, bukan kapasitas fisik. |
| Model, presisi, hardware, data | Kontrol | FLAN-T5-large, FP16, Tesla T4, revisi dataset terkunci, test fold sama untuk seluruh kebijakan pada pasangan task-seed. |

**Instrumen:** notebook v3, PyTorch/Transformers/PEFT, Nevergrad CMA, penghitung evaluasi, timer tersinkron CUDA, pencatat VRAM, log optimizer, split manifest, dan prediksi JSONL. Analisis sensitivitas dilakukan melalui ablation budget dan komponen; hasilnya bersifat eksploratif dan tidak menggantikan inferensi primer.

---

## Lembar Kerja Modul 07: Desain Eksperimen dan Hipotesis

### A. Desain

Eksperimen komputasional terkontrol dan berpasangan. Lima kebijakan dijalankan dengan dataset, support/test fold, model dasar, pustaka adapter, dan perangkat yang sama untuk setiap pasangan `(task, seed)`. Urutan kebijakan diacak dalam pasangan. Desain utama mencakup 6 tugas × 6 seed = 36 pasangan; `M=64`, `k=8`, `Ns=32`, `Ntest=40`.

**BACS:** tahap support `[8, 16, 32]`; bootstrap 200 resampling; ambang retensi `τ=0,05`; kandidat mean Top-8 dipertahankan; guard biaya seleksi 75%; warm-start membandingkan komposisi seragam dengan single-adapter terbaik di support; CMA-ES dibatasi maksimum 64 iterasi dan dapat early-stop (patience 8, `epsilon=0,001`). Anggaran 4.096 adalah batas desain, bukan pemakaian aktual yang sama untuk setiap kebijakan.

### B. Hipotesis primer

- **H1:** waktu adaptasi total BACS lebih kecil daripada Full Evaluation.
- **H2:** strict EM BACS non-inferior terhadap Full dengan margin `δ=5` poin persentase; batas bawah CI 90% harus lebih besar dari `−5` poin.
- **H3:** error eliminasi BACS lebih kecil daripada Successive Halving.

Ketiga uji dikoreksi Holm pada `α=0,05`. Unit inferensi primer adalah **rerata tugas** (enam klaster); enam seed dalam tugas bukan enam klaster tambahan. Keputusan setelah reanalisis: H1 tidak didukung setelah koreksi, H2 didukung tipis secara kondisional pada enam tugas ini, dan H3 tidak didukung.

### C. Diagram alur

```text
Dataset BBH + manifest 64 adapter
             ↓
  6 tugas × 6 seed; support/test disjoint per run
             ↓
 Full | BACS | Successive Halving | Random | Staged confidence-bound
             ↓
  warm-start + optimasi CMA (maksimum 64; dapat berhenti dini)
             ↓
 test terkunci → strict EM + prediksi mentah
             ↓
 biaya, VRAM, error Top-8 → analisis berklaster pada tugas
```

### D. Hasil primer v3 (mean 36 pasangan)

| Kebijakan | Evaluasi total | Waktu total (detik) | Strict EM | Error eliminasi |
|---|---:|---:|---:|---:|
| Full | 2.656,0 | 44,35 | 45,49% | 0,000 |
| BACS | 1.476,4 | 36,19 | 47,71% | 0,0347 |
| Successive Halving | 1.613,3 | 40,73 | 46,81% | 0,0313 |
| Random Subset | 631,1 | 11,42 | 44,86% | 0,8819 |
| Staged confidence-bound | 2.096,9 | 65,90 | 47,92% | 0,000 |

Hasil bukan “semua hipotesis berhasil”: Random paling cepat; Staged confidence-bound sedikit lebih tinggi strict EM; BACS tidak mengalahkan SH pada error Top-8 secara statistik.

---

## Lembar Kerja Modul 08: Populasi, Sampling, dan Partisi

| Atribut | Protokol yang dijalankan |
|---|---|
| Dataset | `lukaemon/bbh`, revisi `982bb89fd79532a8ac676a61fc42eb1aeec63f99`, fingerprint `80ad451c05b2999684d27030f4800545bfe256c417a8670f169af5e29addf284`. |
| Tugas | `reasoning_about_colored_objects`, `boolean_expressions`, `date_understanding`, `logical_deduction_five_objects`, `web_of_lies`, `movie_recommendation`. Setiap tugas memiliki 250 item. |
| Seed | 42, 100, 2025, 777, 999, 1234. |
| Support/test | 32 support dan 40 test per seed-run. Enam test fold dalam tugas saling lepas: 240 item unik per tugas. Support dan test disjoint di dalam run; support dapat beririsan dengan test fold seed lain. |
| Adapter | 64 repositori `lorahub/flan_t5_large-*`, sampel deterministik dari manifest; hash manifest `5b1d5f7d01b0e362809865fb9c0aa50f0fdabb0e61ee62786fb06945eeaa6856`. |
| Pemilihan dua tugas tambahan | Protokol menyebut pilot zero-shot 32 item untuk skrining rentang akurasi dan ukuran dataset. Dua tugas yang tercatat: `web_of_lies` dan `movie_recommendation`. Pilot bukan sampel acak dan tidak mengestimasi variasi. Berkas pilot terpisah belum ditemukan di arsip yang ditinjau; lampirkan bila tersedia. |

Partisi tidak menggunakan training/validation/test konvensional karena penelitian bukan melatih model dasar. Support dipakai untuk seleksi/optimasi; test ditahan sampai komposisi dikunci. Hasil per seed tetap tidak dianggap independen penuh karena support lintas seed dapat tumpang tindih.

---

## Lembar Kerja Modul 09: Kualitas Data, Validitas, dan Leakage

1. **Pemisahan support–test.** Pipeline membangun split sebelum seleksi dan memeriksa irisan kosong dalam setiap run. Prediksi test mentah disimpan. Test fold antar-seed dibuat saling lepas, tetapi keterkaitan support lintas-seed tidak dihilangkan.
2. **Perbandingan berpasangan.** Kelima kebijakan memakai task, seed, support dan test fold yang sama pada satu pasangan.
3. **Metrik.** Strict EM menjadi metrik utama; relaxed EM hanya sekunder. Error eliminasi mengukur kesamaan himpunan Top-8 dengan Full, bukan kualitas oracle komposisi.
4. **Waktu dan memori.** Timer menyinkronkan CUDA; waktu seleksi, warm-start, optimasi dan generasi test tersedia terpisah. Total adaptasi didefinisikan sebagai seleksi + warm-start + optimasi. Peak VRAM adalah alokasi proses yang dilaporkan, bukan seluruh memori GPU yang digunakan sistem.
5. **Ancaman validitas.** Hanya enam tugas dan satu model dasar; satu GPU; satu pengukuran waktu per task-seed; hanya enam klaster; support overlap lintas seed; pemilihan tugas tambahan berdasarkan pilot; komposisi LoRA dalam ruang parameter tidak ekuivalen dengan fusi ruang keluaran; dan ranking adapter individual belum tentu merefleksikan kualitas komposisi.

Tidak ada klaim “bebas leakage” atau “bebas bias”. Yang dapat dinyatakan adalah leakage test langsung dicegah dalam setiap run, sementara ketergantungan lintas-seed dan generalisasi tetap menjadi batasan.

---

## Lembar Kerja Modul 10: Analysis Plan dan Hasil

| RQ/hipotesis | Data | Analisis | Hasil ringkas |
|---|---|---|---|
| H1 / RQ1 | Waktu adaptasi per pasangan | Selisih BACS–Full, percentile cluster bootstrap, sign-flip eksak pada enam rerata tugas, Holm tiga hipotesis. | −8,16 detik (−18,4%) secara deskriptif; 95% CI bootstrap [−14,48; −1,54]; `p_task=0,0625`, `p_Holm=0,125`. Tidak didukung setelah Holm. |
| H2 / RQ1 | Strict EM per pasangan + prediksi | Selisih mentah BACS–Full; non-inferiority `δ=5`; CI 90% klaster dan sign-flip pada enam rerata setelah penyesuaian margin; Holm. | +2,22 poin; CI 90% [ +0,69; +3,89 ]; p satu-arah task-level `0,015625`, Holm `0,046875`. Didukung tipis untuk enam tugas ini. |
| H3 / RQ3 | Himpunan adapter terpilih | Error Top-8 berpasangan; sign-flip tugas; Holm. | BACS 0,0347 vs SH 0,0313; selisih +0,00347; `p_task=0,6875`, Holm `0,6875`. Tidak didukung. |
| RQ2 | Biaya seleksi, warm-start, optimasi, total, EM, VRAM, Pareto | Ringkasan per kebijakan/tugas; analisis ablation budget/komponen bersifat eksploratif. | BACS memangkas rerata evaluasi total 44,4% terhadap Full; Random paling cepat tetapi error Top-8 tinggi. Peak VRAM maksimum 4.402 MB. |

**Catatan reanalisis.** Ekspor awal menerapkan Holm pada p seed-pair. Karena seed tersarang pada tugas, skrip analisis dan notebook sumber telah diperbaiki agar uji primer memakai enam rerata tugas. Nilai dari analisis awal tidak dihapus dari arsip, tetapi tidak dipakai untuk menyatakan signifikansi. Bootstrap enam klaster juga punya keterbatasan; hasil harus dibaca bersama nilai per tugas dan bukan sebagai bukti universal.

---

## Lembar Kerja Modul 11: Etika, Data Management, dan Reproducibility

- **Subjek manusia:** tidak ada partisipan manusia; data yang dianalisis adalah benchmark publik dan bobot adapter publik.
- **Privasi:** tidak mengumpulkan PII dari responden. Isi dataset tetap perlu ditinjau sebelum redistribusi.
- **Lisensi:** metadata FLAN-T5 mencantumkan Apache-2.0. Lisensi beberapa adapter `lorahub` dan dataset `lukaemon/bbh` tidak jelas pada pemeriksaan sebelumnya; jangan mendistribusikan ulang bobot/data sebelum verifikasi lisensi.
- **Lingkungan run:** Tesla T4; Python 3.13.18; PyTorch 2.14.1+cu130; Transformers 5.24.1; Datasets 4.8.5; PEFT 0.22.0; Nevergrad 1.0.12; NumPy 2.4.6; SciPy 1.18.1. Versi ini berasal dari `summary_v3.json` dan perlu dicocokkan kembali bila environment dijalankan ulang.
- **Provenance:** model commit `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`; revisi dataset dan fingerprint dicatat; kandidat punya manifest hash; run signature `8aaf2580bbf314c0`. `git_commit` bernilai `null`, sehingga kode persis yang menghasilkan arsip tidak tertaut pada commit.
- **Artefak:** arsip menyediakan CSV, JSON konfigurasi/ringkasan, split, prediksi, baseline, budget/method ablation, dan trace terkait. Arsip asli tidak ditimpa oleh reanalisis.
- **Preregistrasi:** `docs/v3-preregistration.md` mencatat hipotesis dan konfigurasi tetapi kolom tanggal, commit, nama, dan tanda tangan kosong. File pilot pemilihan tugas juga belum ditemukan di arsip yang diperiksa. Maka istilah “preregistrasi formal bertanda waktu” tidak digunakan.
- **Repositori publik:** URL GitHub belum ditetapkan di paket ini. Jangan menuliskan URL yang belum ada atau mempublikasikan identitas/NIM tanpa persetujuan semua penyusun.
- **Bantuan perangkat/AI:** sebelum pengumpulan, lengkapi pernyataan penggunaan alat sesuai aturan mata kuliah dan jelaskan kontribusi masing-masing penyusun secara akurat.

---

## Lembar Kerja Modul 12: Research Canvas 22 Komponen dan Peer Review

### A. Research Canvas ringkas

| No. | Komponen | Ringkasan |
|---:|---|---|
| 1 | Topik | Seleksi adapter LoRA untuk komposisi model bahasa few-shot. |
| 2 | Masalah | Seleksi kandidat menghabiskan biaya; pruning terlalu dini dapat membuang adapter berguna. |
| 3 | Bukti | BACS 36,19 s vs Full 44,35 s secara deskriptif pada benchmark ini; uji tingkat tugas tidak mendukung H1 setelah Holm. |
| 4 | Tujuan | Menilai trade-off biaya total dan strict EM BACS pada BBH. |
| 5 | RQ | Perbedaan waktu/EM; trade-off biaya; error eliminasi terhadap SH. |
| 6 | Literatur | LoraHub, LoraRetriever, LoRA-Flow, Arrow, Transformer², TIES, AdapterSoup, Polytropon, BBH, LoRA; LoRAuter sebagai preprint terbaru. |
| 7 | Model/teori | Seleksi kandidat bertahap + bootstrap peluang retensi Top-8 + CMA-ES dengan warm-start/early-stop. |
| 8 | Gap | Biaya seleksi dan optimasi perlu dihitung bersama; retensi kandidat bukan oracle komposisi. |
| 9 | Kontribusi | Implementasi dan benchmark BACS yang mengukur waktu aktual, total evaluasi, strict EM, dan error Top-8. |
| 10 | Variabel | Kebijakan seleksi; `M=64`, `k=8`, `Ns=32`; model, data, GPU sebagai kontrol. |
| 11 | Definisi operasional | Detik adaptasi; strict EM; evaluasi total; error `1−overlap/8`; peak VRAM. |
| 12 | Hipotesis | H1 BACS lebih cepat; H2 EM non-inferior margin 5; H3 error lebih rendah dari SH. |
| 13 | Desain | Benchmark komputasional berpasangan, 5 kebijakan. |
| 14 | Populasi/data | 6 tugas BBH × 6 seed; 40 test item per seed, disjoint antar-seed per tugas. |
| 15 | Instrumen | Notebook v3, timer CUDA, penghitung evaluasi, recorder VRAM, prediction JSONL. |
| 16 | Kualitas | Split support/test disjoint per run; prediksi mentah; keterbatasan overlap support lintas seed dicatat. |
| 17 | Analysis plan | Cluster bootstrap + sign-flip enam task means; Holm tiga uji; ablation eksploratif. |
| 18 | Etika/repo | Tidak ada subjek manusia; lisensi adapter/dataset perlu verifikasi; `git_commit` belum terekam. |
| 19 | Expected | Sebelum run, targetnya penghematan biaya tanpa penurunan EM melebihi margin; bukan hasil yang dijamin. |
| 20 | Results | BACS 36,19 s / 47,71% strict EM; Full 44,35 s / 45,49%; SH 40,73 s / 46,81%. |
| 21 | Diskusi | Waktu/EM mendukung trade-off BACS, tetapi H1 tidak lolos Holm dan H3 tidak didukung; enam klaster saja. |
| 22 | Kesimpulan/agenda | BACS layak diuji lebih luas; tambah tugas/model/replikasi waktu, verifikasi provenance, dan bandingkan fusi ruang parameter vs keluaran. |

### B. Log peer-review

Panduan meminta review sejawat, tetapi **peer review tidak pernah terlaksana selama praktikum**. Tidak ada sesi, reviewer, tanggal, atau umpan balik untuk dicatat. Karena itu, bagian ini mencatat bahwa persyaratan tersebut tidak terlaksana; tidak ada review fiktif yang ditambahkan.

---

## Lembar Kerja Modul 13: Mini Proposal Penelitian (Versi Pasca-Eksperimen)

### Judul

**Budget-Aware Composition Selection untuk Adaptasi Few-Shot Berbasis LoRA: Evaluasi Biaya dan Strict Exact Match pada Enam Tugas BIG-Bench Hard**

**Penyusun:** Arkan Ramadhan Nugraha dan Ihsan Fauzi · D4 Teknik Informatika, Politeknik Negeri Bandung

### Ringkasan

Penelitian ini menguji Budget-Aware Composition Selection (BACS), yaitu kebijakan yang membagi komputasi antara seleksi adapter LoRA, pemilihan titik awal bobot, dan optimasi komposisi CMA. Benchmark dilakukan pada FLAN-T5-large, 64 adapter, delapan adapter terpilih, 32 contoh support, enam tugas BBH, dan enam seed. Rerata BACS adalah 36,19 detik, 1.476 evaluasi total, dan 47,71% strict EM; Full Evaluation mencatat 44,35 detik, 2.656 evaluasi, dan 45,49% strict EM. Analisis berklaster pada enam tugas memberi dukungan tipis pada non-inferioritas EM, tetapi tidak mendukung H1 setelah Holm dan tidak menunjukkan error eliminasi BACS lebih rendah dari Successive Halving. Karena itu hasil dibaca sebagai bukti awal trade-off, bukan keunggulan universal. Keterbatasan utama ialah enam klaster, satu model/GPU, pengukuran waktu tunggal, dan provenance yang belum lengkap.

### BAB I — Pendahuluan

#### 1.1 Latar belakang

Komposisi LoRA memberi cara untuk memakai kembali adapter yang sudah dilatih ketika model menghadapi tugas baru. Dalam setup few-shot, beberapa contoh berlabel dipakai untuk memilih kandidat dan mengatur bobot komposisi tanpa melatih ulang seluruh model dasar. Tahap seleksi, warm-start, dan optimasi komposisi sama-sama memakai komputasi. Karena itu efisiensi perlu dinilai dari keseluruhan adaptasi, bukan dari jumlah evaluasi seleksi saja.

Penelitian ini menguji **Budget-Aware Composition Selection (BACS)**, yang mengalokasikan biaya antara seleksi adapter, warm-start, dan optimasi CMA. Secara deskriptif, BACS memakai rata-rata 1.476 evaluasi total dan 36,19 detik, sedangkan Full memakai 2.656 evaluasi dan 44,35 detik; strict EM masing-masing 47,71% dan 45,49%. Namun uji klaster enam tugas tidak mendukung seluruh hipotesis, sehingga temuan harus dibaca sebagai trade-off terbatas, bukan bukti keunggulan umum.

#### 1.2 Rumusan masalah dan RQ

Masalah yang diteliti adalah cara mengurangi biaya adaptasi total tanpa menurunkan kualitas test secara bermakna. RQ1 membandingkan waktu dan strict EM BACS terhadap Full; RQ2 memetakan trade-off biaya, EM, dan error eliminasi terhadap SH, Random Subset, dan Staged confidence-bound; RQ3 menguji apakah error Top-8 BACS lebih rendah daripada SH.

#### 1.3 Tujuan dan manfaat

Tujuan penelitian adalah mengimplementasikan dan mengevaluasi BACS pada FLAN-T5-large/BBH, menyimpan prediksi dan konfigurasi run, serta melaporkan hasil yang mendukung maupun yang tidak mendukung hipotesis. Luaran yang dapat dipakai ulang ialah benchmark dan protokol audit biaya, bukan klaim bahwa metode berlaku bagi semua model atau tugas.

#### 1.4 Batasan

Penelitian memakai satu model dasar, satu pustaka adapter, satu GPU Tesla T4, enam tugas BBH, enam seed, dan maksimum 40 item test per seed. Pengukuran waktu tidak diulang pada run identik; jumlah klaster hanya enam; test fold antar-seed disjoint tetapi support dapat overlap dengan test seed lain. Lisensi beberapa artefak perlu verifikasi. Komposisi dilakukan di ruang parameter LoRA dan tidak setara dengan fusi ruang keluaran.

### BAB II — Tinjauan Pustaka dan Kerangka Konsep

LoraHub (Huang et al., 2024) adalah titik berangkat untuk komposisi LoRA dengan optimasi bebas gradien pada contoh few-shot. Pipeline utamanya memilih subset secara acak; pre-filter loss adalah eksperimen robustness dan memberikan dampak tidak seragam per tugas. LoraRetriever dan Arrow menyeleksi/routing adapter memakai embedding atau struktur parameter, sementara LoRA-Flow mengatur bobot dinamis setelah subset relevan tersedia. AdapterSoup dan TIES-Merging membahas strategi penggabungan dan interferensi. LoRAuter adalah pekerjaan terbaru yang relevan untuk routing, tetapi merupakan preprint dan memakai representasi tugas, Successive Halving untuk pencarian adapter per tugas, serta fusi ruang keluaran. Metode-metode tersebut tidak identik dengan masalah BACS.

Gap penelitian bukan ketiadaan algoritma racing secara umum. Fokusnya adalah evaluasi terkontrol terhadap alokasi biaya seleksi–optimasi pada konteks komposisi Top-8 few-shot. BACS memperkirakan peluang kandidat bertahan di Top-8 melalui bootstrap; kandidat dengan peluang melewati ambang dipertahankan bersama mean Top-8. Warm-start memilih titik awal antara bobot seragam dan adapter tunggal terbaik berdasarkan support, kemudian CMA berhenti dini bila perbaikan kecil.

#### 2.1 Landasan komputasi

LoRA merepresentasikan pembaruan bobot dengan faktor berperingkat rendah. Untuk adapter ke-$i$, pembaruan efektif dapat ditulis $\Delta W_i = B_iA_i$. Dalam komposisi ruang parameter yang dipakai eksperimen ini, faktor A dan B adapter digabungkan secara terpisah. Hasil tersebut tidak identik dengan penjumlahan pembaruan fungsi $\sum_i w_iB_iA_i x$, karena menggabungkan A dan B dapat membentuk suku silang. Perbedaan ini penting: eksperimen menguji kebijakan seleksi di bawah implementasi ruang parameter tertentu, bukan membuktikan bahwa semua bentuk fusi setara.

Misalkan $\mathcal{A}_t$ adalah kandidat aktif pada tahap $t$ dan $S_k$ adalah delapan kandidat dengan rerata loss terendah. Pada BACS, bootstrap atas riwayat loss support memperkirakan peluang $P(i\in S_k)$. Kandidat mean Top-8 dijaga; kandidat lain dipertahankan bila peluang retensinya melewati $\tau=0,05$. Jadwal support adalah $8\rightarrow16\rightarrow32$ dengan 200 resampling. Guard biaya seleksi membatasi belanja pada seleksi agar anggaran adaptasi masih tersedia untuk optimasi.

#### 2.2 Posisi kontribusi

BACS bukan jaminan PAC atau batas false-elimination formal. Ambang peluang retensi merupakan aturan komputasional yang diuji secara empiris. Kesalahan eliminasi dihitung sebagai $1-|S_{metode}\cap S_{Full}|/8$. Ukuran ini menjawab apakah metode cepat meniru Top-8 Full; ia tidak membuktikan bahwa subset Full menghasilkan komposisi terbaik. Kontribusi yang dapat dipertahankan adalah protokol pengukuran yang memasukkan seleksi, warm-start, optimasi, waktu nyata dan strict EM dalam benchmark yang sama.

### BAB III — Metodologi dan Temuan

#### 3.1 Data dan prosedur

Dataset `lukaemon/bbh` revisi `982bb89fd79532a8ac676a61fc42eb1aeec63f99` mencakup `reasoning_about_colored_objects`, `boolean_expressions`, `date_understanding`, `logical_deduction_five_objects`, `web_of_lies`, dan `movie_recommendation`. Setiap tugas mempunyai 250 item. Enam test fold berisi 40 item disjoint per seed (240 item unik per tugas); 32 item support dipakai pada tiap run. Pustaka terdiri dari 64 adapter LoRA, `k=8`, model FLAN-T5-large FP16, dan satu Tesla T4. Seluruh kebijakan berbagi pasangan support/test yang sama. Test hanya dipakai setelah optimasi selesai.

#### 3.2 Perlakuan dan metrik

Kebijakan yang dibandingkan ialah Full Evaluation, BACS, Successive Halving, Random Subset, dan Staged confidence-bound. Biaya dilaporkan sebagai evaluasi seleksi, warm-start, optimasi, total evaluasi dan total waktu adaptasi. Kualitas utama adalah strict EM; error eliminasi adalah ketidaksesuaian subset terpilih terhadap Top-8 Full. Penggunaan puncak VRAM diukur terpisah dari kapasitas fisik GPU.

**Rincian perlakuan.** Full mengevaluasi seluruh 64 adapter pada seluruh support. SH membagi support bertahap dan memangkas kandidat berdasarkan loss. Random Subset memilih delapan kandidat tanpa seleksi loss. Staged confidence-bound memakai paired confidence-bound pruning. BACS memakai retensi Top-8 bootstrap dan warm-start, lalu menjalankan CMA dengan budget maksimum 64 iterasi, patience 8, serta ambang perubahan objektif $10^{-3}$. Semua metode memakai model dasar, komposisi delapan adapter, dan harness yang sama. Pemakaian aktual tidak sama: early-stop dapat menghentikan optimizer sebelum batas maksimum. Oleh sebab itu, `4.096` adalah ceiling anggaran konfigurasi dan bukan biaya realisasi yang disamakan antarkebijakan.

**Analisis primer.** Untuk setiap kebijakan, waktu adaptasi adalah seleksi + warm-start + optimasi; waktu generasi test dikecualikan. Strict EM dihitung pada 40 item test per seed. H1 memakai selisih waktu BACS–Full; H2 memakai selisih strict EM mentah dengan margin non-inferioritas lima poin; H3 memakai selisih error eliminasi BACS–SH. Karena enam seed tersarang dalam masing-masing tugas, inferensi primer dirangkum pada enam rerata tugas. P-value exact sign-flip atas enam tugas dikoreksi Holm. Interval bootstrap klaster 90%/95% dilaporkan, dengan catatan bahwa enam klaster menghasilkan interval yang rapuh. Analisis item-level dan ablation tidak menggantikan inferensi tingkat tugas.

#### 3.3 Hasil utama

| Kebijakan | Evaluasi total | Waktu (s) | Strict EM | Error eliminasi |
|---|---:|---:|---:|---:|
| Full | 2.656,0 | 44,35 | 45,49% | 0,000 |
| BACS | 1.476,4 | 36,19 | 47,71% | 0,0347 |
| SH | 1.613,3 | 40,73 | 46,81% | 0,0313 |
| Random | 631,1 | 11,42 | 44,86% | 0,8819 |
| Staged confidence-bound | 2.096,9 | 65,90 | 47,92% | 0,000 |

Dengan enam tugas sebagai klaster, H1 memiliki selisih waktu −8,16 detik dan CI bootstrap 95% [−14,48; −1,54], tetapi sign-flip eksak menghasilkan `p=0,0625`, Holm `p=0,125`; H1 tidak didukung setelah koreksi. Untuk H2, BACS unggul +2,22 poin strict EM; CI bootstrap 90% selisih mentah [+0,69; +3,89], task-level exact sign-flip untuk margin non-inferioritas memberi `p=0,015625`, Holm `p=0,046875`. H2 didukung tipis hanya dalam batas enam tugas ini. H3 tidak didukung: error eliminasi BACS sedikit lebih besar daripada SH, selisih +0,00347, Holm `p=0,6875`.

**Pembacaan antar-kebijakan.** Random Subset adalah yang tercepat (11,42 detik) tetapi memiliki error eliminasi rata-rata 0,8819, sehingga ia menghemat waktu dengan mengambil subset yang jarang sama dengan Top-8 Full. BACS lebih cepat daripada SH secara deskriptif (36,19 vs 40,73 detik) dan strict EM-nya lebih tinggi (47,71% vs 46,81%), tetapi error eliminasi BACS sedikit lebih tinggi (0,0347 vs 0,0313). Staged confidence-bound memiliki strict EM rata-rata tertinggi, 47,92%, tetapi waktu 65,90 detik. Tidak ada satu kebijakan yang mendominasi seluruh metrik.

**Catatan VRAM.** Alokasi puncak maksimum lintas kebijakan adalah 4.401,9 MB, sekitar 4,30 GiB, pada Tesla T4. Angka ini di bawah ambang pelaporan 8.192 MB; ambang tersebut tidak diterapkan sebagai batas eksekusi. T4 dilaporkan memiliki kapasitas sekitar 14,56 GiB.

#### 3.4 Kesimpulan sementara

BACS tampak menjanjikan untuk mengurangi pengeluaran evaluasi dan waktu dibanding Full pada eksperimen ini, sambil menjaga strict EM dalam margin non-inferioritas yang ditetapkan. Namun evidence untuk penghematan waktu tidak melewati signifikansi setelah koreksi Holm pada enam unit tugas, dan BACS tidak lebih baik daripada SH dalam error eliminasi. Temuan ini mendukung studi lanjutan, bukan klaim final keunggulan umum.

#### 3.5 Batasan validitas dan langkah berikutnya

Enam tugas tidak mewakili seluruh ragam BBH. Penambahan dua tugas dilakukan untuk memperlebar rentang kesulitan berdasarkan pilot 32 item; sampel pilot itu bukan sampel acak dan JSON-nya tidak ada pada arsip hasil. Metadata run tidak menyimpan commit Git. Waktu satu kali per pasangan dapat dipengaruhi variasi runtime; pengukuran berulang dan randomisasi urutan belum menghasilkan median timing independen. Support lintas seed mungkin tumpang tindih dengan test fold seed lain. Semua hal ini membatasi interpretasi kausal dan generalisasi.

Replikasi berikutnya sebaiknya mengarsipkan kode/commit sebelum run, pilot task-selection, dan pernyataan protokol bertanggal; menambah tugas dan model; mengulang pengukuran waktu pada kondisi tetap; memeriksa lisensi dataset/adapter; serta membandingkan komposisi ruang parameter dengan fusi ruang keluaran. Hasil negatif terhadap H1/H3 juga harus tetap dilaporkan.

### Referensi mini proposal

1. Chronopoulou, A., Peters, M. E., Fraser, A., & Dodge, J. (2023). AdapterSoup: Weight averaging to improve generalization of pretrained language models. *Findings of EACL 2023*, 2054–2063. https://arxiv.org/abs/2302.07027
2. Dhasade, A., Kermarrec, A.-M., Pavlovic, I., Petrescu, D., Pires, R., Randl, M., & de Vos, M. (2026). Effective LoRA adapter routing using task representations. *arXiv preprint arXiv:2601.21795*. https://arxiv.org/abs/2601.21795
3. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*. https://arxiv.org/abs/2106.09685
4. Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024). LoraHub: Efficient cross-task generalization via dynamic LoRA composition. *COLM 2024*. https://arxiv.org/abs/2307.13269
5. Jamieson, K., & Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *AISTATS 2016, PMLR 51*, 240–248. https://arxiv.org/abs/1502.07943
6. Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., Caccia, L., & Sordoni, A. (2024). Towards modular LLMs by building and reusing a library of LoRAs. *ICML 2024, PMLR 235*. https://arxiv.org/abs/2405.11157
7. Ponti, E. M., Sordoni, A., Bengio, Y., & Reddy, S. (2023). Combining parameter-efficient modules for task-level generalisation. *EACL 2023*, 687–702. https://arxiv.org/abs/2202.13914
8. Sun, Q., Cetin, E., & Tang, Y. (2025). Transformer-Squared: Self-adaptive LLMs. *ICLR 2025*. https://arxiv.org/abs/2501.06252
9. Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., et al. (2023). Challenging BIG-Bench tasks and whether chain-of-thought can solve them. *Findings of ACL 2023*, 13003–13051. https://arxiv.org/abs/2210.09261
10. Wang, H., Ping, B., Wang, S., Han, X., Chen, Y., Liu, Z., & Sun, M. (2024). LoRA-Flow: Dynamic LoRA fusion for large language models in generative tasks. *ACL 2024*, 12871–12882. https://arxiv.org/abs/2402.11455
11. Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). TIES-Merging: Resolving interference when merging models. *NeurIPS 2023, 36*. https://arxiv.org/abs/2306.01708
12. Zhao, Z., Gan, L., Wang, G., Zhou, W., Yang, H., Kuang, K., & Wu, F. (2024). LoraRetriever: Input-aware LoRA retrieval and composition for mixed tasks in the wild. *Findings of ACL 2024*, 4447–4462. https://arxiv.org/abs/2402.09997

---

## Lembar Kerja Modul 14: Simulasi Presentasi dan Defense

**Rencana simulasi:** 7 slide inti, sekitar 10 menit presentasi, lalu 10 menit tanya jawab. Ini adalah bahan latihan, bukan bukti bahwa defense berlangsung. Tidak ada sesi defense formal selama praktikum, sehingga tidak ada masukan panel yang dapat dirangkum.

### Slide 1 — Judul dan identitas

Budget-Aware Composition Selection untuk Adaptasi Few-Shot Berbasis LoRA. Arkan Ramadhan Nugraha dan Ihsan Fauzi, D4 Teknik Informatika, POLBAN. Model: FLAN-T5-large; dataset: enam tugas BBH.

### Slide 2 — Masalah dan bukti

Seleksi penuh berarti 2.048 evaluasi kandidat–support sebelum optimasi. Karena warm-start dan CMA juga memerlukan komputasi, slide ini mengajukan pertanyaan apakah alokasi anggaran antara seleksi dan optimasi dapat menekan biaya total tanpa menurunkan kualitas test.

### Slide 3 — RQ dan hipotesis

Tampilkan RQ1–RQ3 dan H1/H2/H3. Jelaskan margin H2 lima poin dan bahwa H3 menilai kesesuaian Top-8 terhadap Full, bukan oracle.

### Slide 4 — Literatur, gap, kontribusi

LoraHub untuk komposisi few-shot; statistical racing/SH sebagai baseline; LoRAuter sebagai preprint terkait routing. Kontribusi: mengukur seleksi + warm-start + optimasi bersama dalam konteks benchmark terbatas. Hindari klaim “metode pertama”.

### Slide 5 — Metode dan kualitas data

Enam tugas × enam seed; 32 support dan 40 test per run; 64 adapter; `k=8`; Tesla T4. Test fold antar-seed disjoint; support dapat overlap dengan test seed lain. Jelaskan BACS, baseline, metrik dan batas budget.

### Slide 6 — Hasil dan analisis

Tampilkan tabel ringkasan lima kebijakan. BACS vs Full: 36,19 vs 44,35 detik; strict EM 47,71% vs 45,49%. H1 tidak didukung setelah Holm tingkat tugas; H2 non-inferioritas lolos tipis; H3 tidak didukung. Random tercepat, tetapi error Top-8 tinggi.

### Slide 7 — Kesimpulan dan batasan

BACS memberi trade-off menarik pada setup ini, belum cukup untuk generalisasi. Sebut enam klaster, satu model/GPU, satu waktu per pasangan, provenance commit kosong, pilot task-selection yang perlu dilampirkan, dan lisensi yang harus dicek. Agenda: task/model tambahan, pengukuran waktu berulang, dan replikasi fusi parameter vs keluaran.

### Pertanyaan panel untuk latihan

1. Mengapa waktu adaptasi mengecualikan generasi test?
2. Mengapa 36 pasangan seed tidak diperlakukan sebagai 36 unit independen?
3. Mengapa nilai error eliminasi BACS vs SH tidak membuktikan kualitas komposisi?
4. Apa konsekuensi pemilihan adapter dalam ruang parameter dibanding ruang keluaran?
5. Bukti tambahan apa yang diperlukan sebelum menyebut hasil ini siap untuk jurnal?

---

## Lembar Kerja Modul 15: UAS — Proposal Final, Refleksi, dan Penutupan Portofolio

> Modul 15 adalah lembar kerja **UAS**. Paket ini memuat proposal final 5–10 halaman, Research Canvas satu halaman, repositori, dan log evaluasi. Defense maupun peer review tidak pernah terlaksana selama praktikum; karena itu, proposal ini bukan revisi pasca-defense dan tidak ada umpan balik panel/reviewer yang diklaim.

### A. Ringkasan berkas UAS

| Luaran | Lokasi/status |
|---|---|
| Proposal final 5–10 halaman | PDF Modul 13 berisi proposal pasca-eksperimen sepanjang 6 halaman. Tidak ada revisi pasca-defense karena defense tidak berlangsung. |
| Research Canvas satu halaman | `docs/canvas/Research-Canvas-1-Halaman.pdf`. |
| Repositori dan artefak | Folder proyek ini memuat kode, analisis, dan sumber dokumen; tautan repositori publik belum dicantumkan di berkas ini. Tambahkan tautan yang benar-benar dapat diakses sebelum pengumpulan. |
| Log evaluasi | Arsip run v3 dan analisis tersimpan di `v3-results/` dan `docs/results-v3-analysis.md`. Metadata mencatat `git_commit: null`, jadi keterkaitan run dengan commit kode belum dapat diverifikasi. |
| Catatan defense dan peer review | Defense dan peer review tidak pernah terlaksana selama praktikum. Tidak ada masukan atau revisi pasca-kegiatan untuk dilaporkan. |

### B. Catatan refleksi kelompok — draf untuk divalidasi penulis

Hal yang perlu dijaga saat membaca hasil ini adalah tidak menyamakan lebih sedikit evaluasi seleksi dengan adaptasi yang pasti lebih efisien. Pada run ini BACS mencatat rerata evaluasi dan waktu lebih rendah daripada Full, tetapi setelah enam tugas dipakai sebagai unit inferensi, hipotesis pengurangan waktu tidak lolos koreksi Holm. Non-inferioritas strict EM hanya didukung tipis, sementara keunggulan error eliminasi terhadap Successive Halving tidak terbukti. Kesimpulan yang didukung data adalah trade-off ini layak diuji lebih luas, bukan bahwa BACS sudah unggul.

Defense dan peer review tidak berlangsung. Karena itu, refleksi ini terbatas pada hasil eksperimen dan tidak mengklaim adanya masukan panel, review sejawat, atau revisi setelah defense.

### B. Catatan defense dan peer review

Tidak ada sesi defense formal maupun peer review selama praktikum. Tidak ada masukan panel/reviewer atau perubahan pasca-defense yang dapat dicatat.

### C. Checklist UAS

- [x] Proposal Modul 13 tersedia dalam PDF 6 halaman.
- [x] Research Canvas 22 komponen tersedia dalam PDF satu halaman.
- Defense dan peer review tidak terlaksana; tidak ada umpan balik atau revisi pasca-defense yang diklaim.
- [x] Hasil v3 dan reanalisis tingkat tugas konsisten di semua berkas.
- [ ] Repo/tautan tersedia dan dapat diakses; tidak memuat bobot/data yang lisensinya belum jelas.
- [ ] Identitas/NIM hanya dipublikasikan dengan persetujuan penyusun.
- [ ] Pernyataan penggunaan alat bantu dan pembagian kontribusi sesuai kebijakan kampus dan fakta.
- [ ] Sitasi, tabel, PDF, dan metadata diperiksa ulang sebelum pengumpulan.

---

## Daftar Pustaka (APA ringkas)

1. Chronopoulou, A., Peters, M. E., Fraser, A., & Dodge, J. (2023). AdapterSoup: Weight averaging to improve generalization of pretrained language models. *Findings of EACL 2023*, 2054–2063. https://arxiv.org/abs/2302.07027
2. Dhasade, A., Kermarrec, A.-M., Pavlovic, I., Petrescu, D., Pires, R., Randl, M., & de Vos, M. (2026). Effective LoRA adapter routing using task representations. *arXiv preprint arXiv:2601.21795*. https://arxiv.org/abs/2601.21795
3. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*. https://arxiv.org/abs/2106.09685
4. Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024). LoraHub: Efficient cross-task generalization via dynamic LoRA composition. *COLM 2024*. https://arxiv.org/abs/2307.13269
5. Jamieson, K., & Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *AISTATS 2016, PMLR 51*, 240–248. https://arxiv.org/abs/1502.07943
6. Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., Caccia, L., & Sordoni, A. (2024). Towards modular LLMs by building and reusing a library of LoRAs. *ICML 2024, PMLR 235*. https://arxiv.org/abs/2405.11157
7. Ponti, E. M., Sordoni, A., Bengio, Y., & Reddy, S. (2023). Combining parameter-efficient modules for task-level generalisation. *EACL 2023*, 687–702. https://arxiv.org/abs/2202.13914
8. Sun, Q., Cetin, E., & Tang, Y. (2025). Transformer-Squared: Self-adaptive LLMs. *ICLR 2025*. https://arxiv.org/abs/2501.06252
9. Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., et al. (2023). Challenging BIG-Bench tasks and whether chain-of-thought can solve them. *Findings of ACL 2023*, 13003–13051. https://arxiv.org/abs/2210.09261
10. Wang, H., Ping, B., Wang, S., Han, X., Chen, Y., Liu, Z., & Sun, M. (2024). LoRA-Flow: Dynamic LoRA fusion for large language models in generative tasks. *ACL 2024*, 12871–12882. https://arxiv.org/abs/2402.11455
11. Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). TIES-Merging: Resolving interference when merging models. *NeurIPS 2023, 36*. https://arxiv.org/abs/2306.01708
12. Zhao, Z., Gan, L., Wang, G., Zhou, W., Yang, H., Kuang, K., & Wu, F. (2024). LoraRetriever: Input-aware LoRA retrieval and composition for mixed tasks in the wild. *Findings of ACL 2024*, 4447–4462. https://arxiv.org/abs/2402.09997
