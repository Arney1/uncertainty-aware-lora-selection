# Portofolio Praktikum Metodologi Penelitian (Lengkap: Modul 01 – Modul 14)

**Program Studi:** Sarjana Terapan (D4) Teknik Informatika  
**Jurusan:** Teknik Komputer dan Informatika, Politeknik Negeri Bandung  
**Kelas:** 3B-D4  
**Nama Penyusun:**  
- Arkan Ramadhan Nugraha (241524033)  
- Ihsan Fauzi (241524048)  

---

## Lembar Kerja Modul 01: Bedah Komponen Awal

**Topik/domain minat riset:**  
Natural Language Processing, khususnya adaptasi model bahasa dengan parameter tambahan yang kecil.

1. **Sebutkan domain spesifik minat Anda (misal: Computer Vision, NLP, Software Quality, IoT):**  
   *Jawab:* seleksi adapter LoRA untuk komposisi model pada adaptasi *few-shot*, yaitu adaptasi menggunakan sedikit contoh berlabel.

2. **Tuliskan satu pertanyaan awal yang menurut Anda penting untuk dijawab dalam domain tersebut:**  
   *Jawab:* Seberapa besar evaluasi bertahap berbasis ketidakpastian dapat mengurangi waktu adaptasi model dibandingkan penilaian lengkap seluruh kandidat, tanpa menurunkan akurasi jawaban secara berarti?

3. **Mengapa pertanyaan tersebut memerlukan penelitian ilmiah dan tidak cukup diselesaikan dengan tutorial biasa?**  
   *Jawab:* Tutorial dapat menunjukkan cara memasang dan menggabungkan adapter, tetapi tidak menentukan kapan kandidat aman dihentikan. Seleksi yang lebih singkat bisa menghasilkan gabungan yang lebih buruk; mempertahankan terlalu banyak kandidat bisa menghapus penghematan. Hubungan antara peringkat adapter individual, kualitas gabungan, dan waktu aktual harus dibuktikan melalui eksperimen terkontrol. Hasil negatif juga mungkin terjadi.

---

## Lembar Kerja Modul 02: Perumusan Masalah dan Bukti

### A. Deskripsi Kondisi Ideal
Sistem memilih subset adapter yang menghasilkan komposisi berkualitas dengan evaluasi sesedikit mungkin. Keputusan penghentian mempertimbangkan keterbatasan bukti dari contoh yang sedikit. Perbaikan harus mengurangi waktu adaptasi total, bukan hanya penghitung evaluasi, dan berjalan dalam memori GPU yang tersedia.

### B. Fakta Kondisi Aktual & Kerugian yang Timbul
Literatur telah menunjukkan adanya pertukaran biaya adaptasi dan kinerja serta adanya manfaat penyaringan adapter, tetapi tidak membuktikan bahwa kebijakan yang diusulkan di sini akan lebih baik. Pemeriksaan penuh memakai komputasi untuk semua kandidat; eliminasi dini dapat menghematnya tetapi berpotensi salah memilih. Pada konfigurasi rancangan 64 kandidat × 32 contoh, biaya seleksi lengkap adalah 2.048 evaluasi. Angka ini perhitungan desain, bukan pengukuran perangkat pengguna.

Kerugian yang hendak diukur adalah waktu evaluasi yang sebenarnya dapat dihindari dan penurunan kualitas akibat kandidat berguna terbuang. Besarnya kedua kerugian pada GPU 8 GB masih membutuhkan pilot. Tidak ada klaim bahwa sistem pengguna telah terbukti lambat atau bahwa eliminasi dini selalu salah.

### C. Bukti Empiris Pendukung (Data/Statistik/Sitasi Laporan)

| Bentuk bukti | Sumber dan tahun | Temuan/data kuantitatif serta batas interpretasi |
| :--- | :--- | :--- |
| **Eksperimen adaptasi** | Transformer², ICLR 2025;<br>**Sun, Q., Cetin, E., & Tang, Y. (2025). *Transformer-Squared: Self-Adaptive LLMs*. ICLR 2025.**<br>[Paper Conference](https://proceedings.iclr.cc/paper_files/paper/2025/file/244da015b91e64f2d9362703fa2a902b-Paper-Conference.pdf) | Pada ARC-Challenge, skor Llama3-8B-Instruct 80,63; CEM 10-shot 82,61; CEM-light 82,08. Varian light memakai 3% jumlah sampel evaluasi konfigurasi awal dan dilaporkan sekitar 11 menit. Bukan bukti percepatan waktu 97%, dan bukan hasil GPU pengguna. |
| **Eksperimen penyaringan kandidat** | LoraHub, COLM 2024;<br>**Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024). *LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition*. COLM 2024.**<br>[arXiv:2307.13269](https://arxiv.org/html/2307.13269v3) | Penyaringan berbasis loss menaikkan rerata skor BBH dari 34,7 menjadi 35,4. Pada *Reasoning about Colored Objects*, skor turun dari 40,0 menjadi 33,3. Manfaat rerata tidak menjamin manfaat setiap tugas; tabel ini tidak membuktikan penyebabnya adalah ketidakpastian peringkat. |

---

## Lembar Kerja Modul 03: Matriks Keselarasan Masalah– RQ– Tujuan

| Komponen | Rumusan teks | Indikator ketercapaian |
| :--- | :--- | :--- |
| **Tujuan utama** | Mengembangkan dan mengevaluasi seleksi adapter bertahap berbasis ketidakpastian untuk mengurangi biaya adaptasi few-shot FLAN-T5-large pada GPU 8 GB dengan kualitas komposisi yang dipertahankan. | Implementasi dapat direproduksi; biaya dan kualitas seluruh baseline terukur; hipotesis dinilai meskipun hasilnya negatif. |
| **RQ1 - Pengaruh** | Seberapa besar metode usulan mengurangi waktu adaptasi total dan mengubah akurasi exact match pada empat tugas BBH, dengan 64 kandidat, delapan adapter terpilih, dan 32 contoh support, dibandingkan seleksi lengkap? | Penghematan waktu (%), selisih akurasi (poin persentase), dan interval ketidakpastiannya. |
| **RQ2 - Efisiensi** | Bagaimana perubahan jumlah kandidat dari 32 menjadi 64 dan jumlah support dari 16 menjadi 32 memengaruhi penghematan evaluasi serta waktu metode usulan dibandingkan seleksi lengkap, pada model dan GPU yang sama? | Rasio evaluasi, detik adaptasi, dan peak VRAM setiap kondisi; perubahan satu faktor pada satu waktu. |
| **RQ3 - Trade-off** | Bagaimana pertukaran biaya evaluasi, kesalahan eliminasi, dan akurasi komposisi metode usulan dibandingkan successive halving serta subset acak, pada konfigurasi utama yang sama? | Kurva biaya–akurasi; proporsi kandidat top-8 referensi yang terbuang; keuntungan atau kerugian pada setiap tugas. |

---

## Lembar Kerja Modul 04: Penelusuran Database Ilmiah & Matriks Literatur

### A. Strategi Penelusuran Database Ilmiah & Search Query

1. **Reference Manager:** Zotero / Mendeley (sinkronisasi metadata BibTeX/RIS, gaya sitasi APA/IEEE).
2. **Database Ilmiah:** ACL Anthology, ICLR / ICML / NeurIPS / COLM Proceedings, IEEE Xplore, ACM Digital Library, dan arXiv.
3. **Rumusan Search Query (Operator Boolean & Wildcards):**
   - **Query 1 (Komposisi & Penyaringan LoRA):**  
     `("LoRA" OR "low-rank adaptation" OR "adapter*") AND ("composition" OR "merging" OR "routing" OR "retriev*") AND ("few-shot" OR "cross-task")`
   - **Query 2 (Seleksi Bertahap & Ketidakpastian):**  
     `("adapter*" OR "LoRA" OR "model selection") AND ("successive halving" OR "multi-armed bandit" OR "uncertainty" OR "confidence bound" OR "early stopping") NOT ("hardware synthesis")`

### B. Matriks Ekstraksi Literatur (10 Artikel Primer Bereputasi)

| Penulis & Thn | Tujuan Penelitian | Metode / Algoritma | Dataset / Evaluasi | Kelemahan / Gap |
| :--- | :--- | :--- | :--- | :--- |
| **Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024)**<br>*LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition*<br>COLM 2024<br>[arXiv:2307.13269](https://arxiv.org/abs/2307.13269) | Menggabungkan sejumlah adapter LoRA terlatih secara dinamis untuk adaptasi few-shot pada tugas baru tanpa pelatihan gradien penuh. | Komposisi linier bobot adapter LoRA menggunakan optimasi bebas gradien (CMA-ES via Nevergrad) serta penyaringan awal kandidat berbasis loss. | FLAN-T5-large pada 27 tugas BBH dengan sedikit contoh *support*; metrik Exact Match (EM) dan waktu adaptasi. | Pemilihan kandidat awal memakai *point estimate loss* tanpa batas ketidakpastian sampel kecil; pada tugas *Reasoning about Colored Objects*, penyaringan berbasis loss menurunkan akurasi dari 40,0 menjadi 33,3. |
| **Sun, Q., Cetin, E., & Tang, Y. (2025)**<br>*Transformer-Squared: Self-Adaptive LLMs*<br>ICLR 2025<br>[Paper Conference](https://proceedings.iclr.cc/paper_files/paper/2025/file/244da015b91e64f2d9362703fa2a902b-Paper-Conference.pdf) | Mengembangkan mekanisme adaptasi mandiri waktu-inferensi dengan menyesuaikan singular value (SVF) dan penggabungan vektor ahli. | Singular Value Fine-Tuning (SVF) dipadu optimasi Cross-Entropy Method (CEM) dan varian CEM-light dengan sub-sampling contoh evaluasi. | Llama3-8B-Instruct dan Mistral-7B pada ARC-Challenge, GSM8K, MBPP; metrik akurasi dan waktu adaptasi. | Varian CEM-light memangkas sampel evaluasi hingga 3% (~11 menit), namun sub-sampling bersifat statis tanpa batas kepercayaan per kandidat sehingga risiko salah eliminasi belum dikendalikan. |
| **Zhao, Z., Gan, L., Wang, G., Zhou, W., Yang, H., Kuang, K., & Wu, F. (2024)**<br>*LoraRetriever: Input-Aware LoRA Retrieval and Composition*<br>Findings of ACL 2024<br>[arXiv:2402.09997](https://arxiv.org/abs/2402.09997) | Mengambil dan menggabungkan adapter LoRA relevan secara dinamis berdasarkan kemiripan input untuk skenario tugas campuran. | Retriever berbasis sentence embedding untuk memilih top-k LoRA dari pustaka, diikuti fusi/komposisi bobot pada saat inferensi. | Llama-2-7B dan 13B pada benchmark NLU dari Super-NI dan FLAN; metrik Rouge-L dan Exact Match. | Kualitas seleksi bergantung pada kemiripan teks input dengan data latih retriever; tidak mengevaluasi loss/kinerja aktual pada contoh support tugas sasaran yang mengalami distribution shift. |
| **Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., et al. (2024)**<br>*Towards Modular LLMs by Building and Reusing a Library of LoRAs*<br>ICML 2024<br>[arXiv:2405.11157](https://arxiv.org/abs/2405.11157) | Membangun pustaka adapter LoRA modular dan merancang perutean zero-shot tanpa pelatihan tambahan untuk tugas baru. | Model-Based Clustering (MBC) pada parameter adapter dan perutean zero-shot Arrow berbasis dekomposisi spektral (SVD) per lapisan. | Phi-2 dan Mistral-7B pada benchmark penalaran BBH dan multi-task; metrik akurasi rata-rata. | Perutean Arrow bersifat zero-shot murni berbasis keselarasan bobot spektral, sehingga belum memanfaatkan sinyal evaluasi few-shot terpandu untuk menekan kesalahan pemilihan adapter. |
| **Wang, H., Ping, B., Wang, S., Han, X., Chen, Y., Liu, Z., & Sun, M. (2024)**<br>*LoRA-Flow: Dynamic LoRA Fusion in Generative Tasks*<br>ACL 2024<br>[arXiv:2402.13908](https://arxiv.org/abs/2402.13908) | Mengatasi kelemahan bobot komposisi statis tingkat-tugas dengan mengatur bobot fusi LoRA secara dinamis pada setiap token. | Dynamic fusion gate ringan per lapisan dan langkah generasi token yang dilatih memakai ~200 contoh berlabel. | Llama-2 pada 6 tugas generatif penalaran dan multilingual (MGSM, dsb.); metrik akurasi dan Rouge. | Mengasumsikan subset adapter relevan telah diketahui (pre-selected) dan membutuhkan ~200 contoh latih; tidak dapat diterapkan langsung pada rezim few-shot ketat (16–32 contoh) dengan 64 kandidat. |
| **Chronopoulou, A., Peters, M. E., Fraser, A., & Dodge, J. (2023)**<br>*AdapterSoup: Weight Averaging to Improve Generalization*<br>EACL 2023<br>[arXiv:2302.07027](https://arxiv.org/abs/2302.07027) | Meningkatkan generalisasi lintas domain model bahasa melalui perataan bobot (weight averaging) sejumlah adapter domain. | Seleksi top-k adapter via kemiripan kalimat atau clustering teks, kemudian dirata-ratakan secara seragam di ruang bobot. | GPT-2 dengan adapter pada 21 domain teks; metrik perplexity pada out-of-domain evaluation. | Perataan bobot seragam tanpa optimasi koefisien dan tanpa evaluasi performa lokal rentan mengalami interferensi negatif bila ada adapter yang tidak selaras dengan tugas target. |
| **Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023)**<br>*TIES-Merging: Resolving Interference When Merging Models*<br>NeurIPS 2023<br>[arXiv:2306.01708](https://arxiv.org/abs/2306.01708) | Menyelesaikan interferensi parameter (redundansi magnitudo dan konflik tanda/sign) ketika menggabungkan banyak modul model. | Tiga tahap penggabungan: Trim (pangkas parameter kecil), Elect Sign (konsensus tanda), dan Disjoint Merge. | T5-base, T5-large, dan ViT pada 7–8 tugas NLP (QASC, WikiQA, PAWS, Winogrande); metrik akurasi (+3,6% pada T5-large). | Berfokus pada algoritma resolusi interferensi bobot setelah modul ditetapkan, namun tidak menyediakan mekanisme seleksi hemat komputasi dari pustaka puluhan kandidat. |
| **Ponti, E. M., Sordoni, A., Bengio, Y., & Reddy, S. (2023)**<br>*Combining Modular Skills in Multitask Learning (Polytropon)*<br>ICLR 2023<br>[arXiv:2202.13914](https://arxiv.org/abs/2202.13914) | Mempelajari inventaris modul keahlian (LoRA) dan matriks alokasi penugasan modul secara terpadu dalam multi-task learning. | Variational inference atas matriks biner penugasan modul (Indian Buffet Process prior) yang dilatih bersama adapter. | T5 / FLAN-T5 pada benchmark adaptasi few-shot; metrik akurasi lintas tugas dan efisiensi sampel. | Membutuhkan pelatihan bersama (joint training) atau optimasi gradien saat adaptasi; kurang efisien untuk penyaringan pustaka adapter lepas secara cepat pada GPU 8 GB. |
| **Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., et al. (2023)**<br>*Challenging BIG-Bench Tasks (BBH)*<br>Findings of ACL 2023<br>[arXiv:2210.09261](https://arxiv.org/abs/2210.09261) | Mengkurasi 23 tugas tersulit dari BIG-Bench (BIG-Bench Hard) dan mengevaluasi penalaran model bahasa multi-skala. | Evaluasi terstandarisasi few-shot prompting standar dan Chain-of-Thought (CoT) pada PaLM, Codex, dan FLAN-T5. | 23 tugas BIG-Bench Hard (BBH) dengan metrik Exact Match (EM), termasuk baseline evaluasi pada FLAN-T5-large. | Menyediakan protokol tolok ukur baku, namun model diuji dalam bobot statis (prompting) tanpa komposisi adapter maupun analisis biaya waktu seleksi kandidat. |
| **Jamieson, K., & Talwalkar, A. (2016)**<br>*Non-stochastic Best Arm Identification and Hyperparameter Optimization*<br>AISTATS 2016<br>[arXiv:1502.07943](https://arxiv.org/abs/1502.07943) | Memformulasikan identifikasi konfigurasi/kandidat terbaik pada anggaran komputasi terbatas melalui Successive Halving. | Algoritma Successive Halving: alokasi evaluasi bertahap, eliminasi separuh kandidat terburuk di tiap ronde, dan perbanyakan alokasi bagi kandidat tersisa. | Eksperimen optimasi hiperparameter dan best-arm identification; metrik rasio anggaran komputasi dan kualitas kandidat. | Aturan pemangkasan bersifat deterministik terhadap peringkat skor parsial tanpa batas ketidakpastian (confidence bound) sampel, sehingga rentan salah eliminasi pada ukuran sampel awal yang sangat kecil. |

---

## Lembar Kerja Modul 05: Analisis Research Gap & Formulasi Kebaruan (Novelty)

### 1. Kelemahan Utama Metode Mutakhir Saat Ini
Metode komposisi adapter LoRA mutakhir menghadapi dilema antara biaya evaluasi kandidat dan ketepatan penyaringan pada rezim *few-shot*:
1. **Biaya Evaluasi Penuh:** Evaluasi penuh seluruh kandidat pada semua contoh *support* (misalnya 64 kandidat × 32 contoh *support* = 2.048 evaluasi kandidat-contoh sebelum komposisi) menuntut waktu komputasi yang tinggi pada GPU kelas konsumen (8 GB).
2. **Risiko Pemangkasan Dini Tanpa Batas Ketidakpastian:** Penyaringan cepat berbasis sub-sampling statis (seperti CEM-light pada *Transformer²* yang memakai 3% sampel evaluasi) atau penyaringan berbasis peringkat *loss* titik / *successive halving* standar memangkas kandidat hanya berdasarkan rata-rata sampel yang sangat kecil tanpa memperhitungkan lebarnya ketidakpastian estimasi. Akibatnya, kandidat yang sebenarnya berguna bagi komposisi rentan terbuang terlalu dini; sebagaimana terlihat pada laporan *LoraHub*, penyaringan berbasis loss menaikkan rerata BBH secara tipis (34,7 menjadi 35,4), tetapi menurunkan skor secara tajam pada tugas tertentu seperti *Reasoning about Colored Objects* (dari 40,0 menjadi 33,3).
3. **Keterbatasan Metode Alternatif:** Di sisi lain, perutean tanpa evaluasi tugas (*LoraRetriever*, *AdapterSoup*, *Arrow*) tidak mengukur loss aktual kandidat pada contoh *support* sasaran, sedangkan metode fusi dinamis per-token (*LoRA-Flow*) membutuhkan sekitar 200 contoh berlabel yang melampaui ketersediaan data adaptasi *few-shot* (16–32 contoh).

### 2. Jenis Research Gap yang Diangkat
- [x] **Methodological Gap**  
  Belum adanya aturan penghentian/penyaringan bertahap pada komposisi LoRA *few-shot* yang secara eksplisit menggunakan batas ketidakpastian (*uncertainty bound* / varians selisih loss per contoh support) untuk menahan eliminasi kandidat ketika bukti sampel masih terlalu bising, dan hanya mengeliminasi kandidat ketika batas kepercayaan kinerjanya terpisah secara nyata dari kandidat peringkat ke-$k$ ($k = 8$).
- [x] **Empirical / Performance Gap**  
  Belum adanya bukti eksperimental terkontrol yang mengukur secara langsung pertukaran (*trade-off*) antara waktu adaptasi aktual (detik *wall-clock* pada GPU 8 GB), proporsi kesalahan eliminasi terhadap himpunan *top-8* referensi, dan akurasi *Exact Match* hasil komposisi akhir antara seleksi berbasis ketidakpastian, *successive halving*, *subset* acak, dan seleksi lengkap.
- [ ] Contextual
- [ ] Data

### 3. Pernyataan Kebaruan (Novelty) Usulan
Penelitian ini mengusulkan dan mengevaluasi secara ketat kebijakan **Seleksi Adapter LoRA Bertahap Berbasis Ketidakpastian (*Uncertainty-Aware Staged Adapter Selection*)** untuk komposisi model *few-shot* pada FLAN-T5-large, dengan dua kontribusi utama:
1. **Kontribusi Metodologis:** Merumuskan kriteria eliminasi bertahap pada blok contoh *support* bertumbuh ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh) yang membandingkan rata-rata loss kandidat beserta margin ketidakpastian berpasangan (*paired confidence bound* pada contoh *support* yang sama) terhadap ambang kandidat peringkat ke-8, sebelum menjalankan optimasi bobot komposisi bebas gradien.
2. **Kontribusi Empiris:** Menyajikan evaluasi komparatif yang dapat direproduksi pada GPU 8 GB lintas empat tugas *BIG-Bench Hard* (BBH) yang mengukur waktu adaptasi aktual (detik), rasio penghematan evaluasi, *peak* VRAM, tingkat kesalahan eliminasi (proporsi kandidat *top-8* referensi yang terbuang), serta akurasi *Exact Match* dibandingkan seleksi lengkap, *successive halving*, dan *subset* acak—termasuk pelaporan objektif apabila pada kondisi tertentu metode usulan menghasilkan hasil negatif.

---

## Lembar Kerja Modul 06: Identifikasi Variabel, Konstruk, & Definisi Operasional

| Nama Variabel | Definisi Konseptual | Indikator / Metrik | Skala / Satuan | Alat Ukur / Script |
| :--- | :--- | :--- | :--- | :--- |
| **Var. Bebas 1:**<br>Kebijakan Seleksi Adapter | Mekanisme algoritmik untuk menyaring dan memilih subset $k = 8$ adapter dari pustaka $M$ kandidat sebelum optimasi bobot komposisi. | 4 kategori perlakuan: (1) Seleksi Lengkap, (2) Seleksi Berbasis Ketidakpastian (Usulan), (3) Successive Halving, (4) Subset Acak. | Nominal<br>(4 kategori) | Fungsi `select_full_evaluation()`, `select_uncertainty_staged()`, `select_successive_halving()`, dan `select_random_subset()` pada notebook Colab. |
| **Var. Bebas 2:**<br>Jumlah Kandidat Awal ($M$) | Banyaknya adapter LoRA terlatih di pustaka awal yang menjadi ruang pencarian seleksi pada satu tugas (diuji pada RQ2). | Cacah kandidat adapter LoRA yang dimuat (variasi satu faktor pada satu waktu / OFAT: $M = 32$ dan $M = 64$). | Rasio<br>(32 & 64) | Konstanta `M_CANDIDATES_MAIN`, `ofat_configs`, dan `candidate_repositories.json` di Drive. |
| **Var. Bebas 3:**<br>Jumlah Support Set ($N_s$) | Banyaknya contoh input-target berlabel dari tugas sasaran untuk menilai kandidat dan mengoptimalkan komposisi (diuji pada RQ2). | Cacah sampel *support set* per tugas BBH (variasi satu faktor pada satu waktu / OFAT: $N_s = 16$ dan $N_s = 32$). | Rasio<br>(16 & 32) | Konstanta `N_SUPPORT_MAIN`, `ofat_configs`, dan fungsi `create_disjoint_partition()`. |
| **Var. Terikat 1:**<br>Waktu Adaptasi Total | Durasi waktu nyata (*wall-clock time*) sejak seleksi kandidat dimulai, dilanjutkan optimasi bobot komposisi top-8, hingga model siap diuji. | Waktu eksekusi total (detik) dan persentase penghematan waktu relatif terhadap Seleksi Lengkap (%). | Rasio<br>(detik & %) | `time.perf_counter()` tersinkron `torch.cuda.synchronize()`. |
| **Var. Terikat 2:**<br>Akurasi Komposisi (EM) | Ketepatan jawaban generasi model komposisi LoRA pada *test set* yang terpisah dari data *support*. | Persentase contoh uji yang keluarannya cocok persis dengan label referensi (*Exact Match*) dan selisihnya (poin persentase). | Rasio<br>(% / poin) | Fungsi `evaluate_bbh_exact_match_gpu()` pada notebook Colab. |
| **Var. Terikat 3:**<br>Biaya & Rasio Evaluasi | Volume komputasi *forward-pass* selama tahap penyaringan kandidat sebelum optimasi bobot komposisi. | Jumlah total pasangan (kandidat, contoh support) yang dievaluasi ($C_{\text{eval}}$) dan rasionya terhadap biaya penuh $M \times N_s$ (2.048 eval). | Rasio<br>(cacah & %) | Penghitung internal `eval_counter` pada fungsi evaluasi loss. |
| **Var. Terikat 4:**<br>Kesalahan Eliminasi | Proporsi kandidat dalam *top-8* referensi (hasil Seleksi Lengkap, $S_{\text{full}}$) yang terbuang oleh metode seleksi cepat. | Proporsi ketidakcocokan top-8: $1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$ pada tugas dan seed yang sama. | Rasio<br>(proporsi 0–1, kelipatan 12,5%) | Fungsi audit `compute_elimination_error()` pada script log. |
| **Var. Terikat 5:**<br>Peak VRAM Usage | Alokasi memori GPU proses tertinggi selama seleksi dan optimasi komposisi. | `torch.cuda.max_memory_allocated()` (MB/GB) dan indikator apakah memenuhi anggaran 8.192 MB; kapasitas fisik T4 dicatat terpisah. | Rasio<br>(MB / GB) | `torch.cuda.max_memory_allocated()` setelah reset stats. |
| **Var. Kontrol 1:**<br>Base Model & Presisi | Arsitektur model bahasa utama dan representasi angka titik ambang yang dijaga seragam di semua pengujian. | `google/flan-t5-large` (~780M parameter) dengan bobot dasar dibekukan (*frozen*) dan presisi tetap (FP16/BF16). | Nominal<br>(Konstan) | Pemuat HuggingFace `AutoModelForSeq2SeqLM` checkpoint terkunci. |
| **Var. Kontrol 2:**<br>Ukuran Komposisi & Optimizer | Banyaknya adapter yang digabungkan serta hiperparameter optimasi koefisien penggabungan. | $k = 8$ adapter terpilih; Nevergrad NGOpt dengan anggaran 25 evaluasi dan regularisasi L1 $10^{-3}$ di notebook Colab. | Rasio<br>($k = 8$ konstan) | Fungsi `optimize_composition_cmaes_gpu()` dan konstanta notebook. |
| **Var. Kontrol 3:**<br>Hardware, Data, & Seed | Spesifikasi mesin eksekusi, pembagian data support-test pada 4 tugas BBH, serta benih bilangan acak. | Satu GPU Google Colab T4 yang sama; anggaran alokasi VRAM 8.192 MB; 4 tugas BBH dan 5 seed terkunci (`{42, 100, 2025, 777, 999}`). Kapasitas GPU fisik dilaporkan terpisah. | Nominal<br>(Konstan) | Fungsi `set_all_seeds()`, manifest kandidat, log runtime/GPU. |

---

## Lembar Kerja Modul 07: Perancangan Desain Penelitian & Formulasi Hipotesis

### A. Desain Penelitian yang Dipilih
- [x] **Eksperimen Murni**
- [ ] Quasi-Eksperimen
- [x] **Benchmark Komparatif**

Penelitian ini menggunakan **Desain Eksperimen Komputasional Terkontrol Berpasangan (*Paired Controlled Computational Experiment*)** dan **Benchmark Komparatif** pada perangkat keras dan partisi data yang identik:
1. **Skenario Baseline (Metode Pembanding Standar):**
   - **Baseline 1 — Seleksi Lengkap (*Full Evaluation*):** Mengevaluasi seluruh $M$ kandidat pada seluruh $N_s$ contoh support ($64 \times 32 = 2.048$ evaluasi pada konfigurasi utama), memilih 8 adapter dengan rata-rata loss terendah (sebagai himpunan referensi $S_{\text{full}}$), lalu mengoptimalkan bobot komposisi.
   - **Baseline 2 — Successive Halving (SH):** Mengevaluasi kandidat pada tahapan ukuran sampel bertumbuh ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh support) dan memangkas separuh kandidat berperingkat loss terburuk secara deterministik di setiap akhir ronde hingga tersisa $k = 8$ adapter, tanpa memperhitungkan ketidakpastian estimasi.
   - **Baseline 3 — Subset Acak (*Random Subset*):** Memilih $k = 8$ adapter secara acak dari $M$ kandidat (mengikuti baseline pemilihan default LoraHub) tanpa evaluasi penyaringan awal, lalu langsung mengoptimalkan bobot komposisi pada $N_s$ contoh support.
2. **Skenario Usulan (*Proposed Enhancement*):**
   - **Seleksi Adapter Bertahap Berbasis Ketidakpastian (*Uncertainty-Aware Staged Selection*):** Mengevaluasi kandidat secara bertahap pada jadwal contoh support yang sama ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh). Pada setiap tahap, dihitung rata-rata loss dan batas kepercayaan selisih berpasangan (*paired confidence bound*) tiap kandidat terhadap kandidat peringkat ke-8. Kandidat hanya dieliminasi apabila batas bawah kerugiannya melampaui batas atas kandidat peringkat ke-8; kandidat yang masih berada dalam rentang ketidakpastian dipertahankan ke tahap berikutnya hingga anggaran support selesai atau tersisa 8 kandidat, dilanjutkan optimasi bobot komposisi yang identik.
3. **Rancangan Variasi Faktor (RQ1, RQ2, RQ3):**
   - **Konfigurasi Utama (RQ1 & RQ3):** $M = 64$ kandidat, $k = 8$ adapter terpilih, $N_s = 32$ contoh support pada 4 tugas BBH × 5 random seed (20 pengamatan berpasangan per metode).
   - **Perubahan Satu Faktor pada Satu Waktu / OFAT (RQ2):** (i) Variasi jumlah kandidat $M = 32$ vs $M = 64$ pada $N_s = 32$ tetap; (ii) Variasi jumlah support $N_s = 16$ vs $N_s = 32$ pada $M = 64$ tetap.

### B. Formulasi Hipotesis Statistik (Taraf Signifikansi $\alpha = 0,05$)
Pengujian dilakukan secara berpasangan (*paired t-test* bila sebaran selisih normal berdasarkan Shapiro-Wilk, atau *Wilcoxon signed-rank test* serta *paired bootstrap* 95% CI bila tidak normal):

1. **Hipotesis Efisiensi Waktu Adaptasi (Terkait RQ1 & RQ2):**
   - $H_{0,1}$ (Hipotesis Nol): $\mu(T_{\text{usulan}}) \ge \mu(T_{\text{lengkap}})$ — Tidak terdapat pengurangan waktu adaptasi total yang signifikan secara statistik antara metode seleksi bertahap berbasis ketidakpastian dibandingkan seleksi lengkap.
   - $H_{1,1}$ (Hipotesis Alternatif): $\mu(T_{\text{usulan}}) < \mu(T_{\text{lengkap}})$ — Metode seleksi bertahap berbasis ketidakpastian mengurangi waktu adaptasi total secara signifikan dibandingkan seleksi lengkap pada $\alpha = 0,05$.
2. **Hipotesis Pemeliharaan Akurasi Komposisi (Terkait RQ1):**
   - $H_{0,2}$ (Hipotesis Nol): $\mu(EM_{\text{usulan}} - EM_{\text{lengkap}}) \le -\delta$ (margin non-inferioritas $\delta = 2,0$ poin persentase) — Metode usulan menyebabkan penurunan akurasi *Exact Match* yang melebihi batas toleransi dibandingkan seleksi lengkap.
   - $H_{1,2}$ (Hipotesis Alternatif): $\mu(EM_{\text{usulan}} - EM_{\text{lengkap}}) > -\delta$ — Metode usulan mempertahankan akurasi *Exact Match* komposisi di dalam batas toleransi terhadap seleksi lengkap pada $\alpha = 0,05$.
3. **Hipotesis Ketepatan Seleksi terhadap Successive Halving (Terkait RQ3):**
   - $H_{0,3}$ (Hipotesis Nol): $\mu(Err_{\text{usulan}}) \ge \mu(Err_{\text{SH}})$ — Tidak terdapat penurunan tingkat kesalahan eliminasi (proporsi kandidat top-8 referensi yang terbuang) yang signifikan antara metode berbasis ketidakpastian dibandingkan successive halving.
   - $H_{1,3}$ (Hipotesis Alternatif): $\mu(Err_{\text{usulan}}) < \mu(Err_{\text{SH}})$ — Metode berbasis ketidakpastian menghasilkan tingkat kesalahan eliminasi yang lebih rendah secara signifikan dibandingkan successive halving pada $\alpha = 0,05$.

> *Catatan Objektivitas:* Sesuai komitmen Modul 01–03, apabila pengujian menunjukkan $H_0$ gagal ditolak (hasil negatif), seluruh data waktu aktual, rasio evaluasi, kesalahan eliminasi, dan akurasi tetap dilaporkan apa adanya.

### C. Diagram Alur Desain Eksperimen (Tahapan Alur Proses Penelitian)

![Diagram Alur Desain Eksperimen](./assets/flowchart_desain_eksperimen.png)

*Gambar 1: Diagram Alur Desain Eksperimen Komputasional Terkontrol*

```mermaid
flowchart TD
    subgraph S1["Tahap 1: Persiapan & Partisi Data Terkunci"]
        A1["Base Model FLAN-T5-large (Frozen, FP16/BF16, GPU 8 GB)"] --> A3["Partisi Disjoint per Seed: Support Set (Ns=32/16) & Test Set"]
        A2["Pustaka M Adapter LoRA (M=64 / M=32)"] --> A3
    end

    subgraph S2["Tahap 2: Eksekusi 4 Kebijakan Seleksi (k=8)"]
        A3 --> B1["Baseline 1: Seleksi Lengkap (M x Ns = 2048 eval) => Himpunan S_full"]
        A3 --> B2["Baseline 2: Successive Halving (Pangkas 50% terburuk tiap ronde)"]
        A3 --> B3["Baseline 3: Subset Acak (Pilih 8 adapter acak, 0 eval)"]
        A3 --> B4["Metode Usulan: Seleksi Bertahap Berbasis Ketidakpastian (Paired Bound)"]
    end

    subgraph S3["Tahap 3: Optimasi Bobot Komposisi LoRA"]
        B1 --> C1["Optimasi Bebas-Gradien CMA-ES pada Contoh Support => Bobot w*"]
        B2 --> C1
        B3 --> C1
        B4 --> C1
    end

    subgraph S4["Tahap 4: Evaluasi Test Set & Audit Eliminasi"]
        C1 --> D1["Evaluasi Exact Match pada Test Set BBH yang Terkunci"]
        C1 --> D2["Hitung Kesalahan Eliminasi vs S_full: 1 - (Jumlah Irisan S_metode & S_full / 8)"]
        C1 --> D3["Rekam Waktu Total (detik), Rasio Evaluasi, & Peak VRAM"]
    end

    subgraph S5["Tahap 5: Analisis Statistik & Uji Hipotesis"]
        D1 --> E1["Uji Hipotesis H0_1, H0_2, H0_3 (Paired t-test / Wilcoxon, alpha=0.05)"]
        D2 --> E1
        D3 --> E1
        E1 --> E2["Analisis Sensitivitas OFAT (RQ2) & Pemetaan Kurva Trade-Off (RQ3)"]
    end
```

| Tahap Eksperimen | Prosedur & Skenario Perlakuan Komputasional | Luaran / Parameter Terukur |
| :--- | :--- | :--- |
| **Tahap 1:**<br>Persiapan & Partisi Data | 1. Muat base model FLAN-T5-large (bobot *frozen*, presisi FP16/BF16) pada GPU 8 GB.<br>2. Siapkan pustaka $M$ adapter LoRA ($M = 64$ utama; $M = 32$ untuk RQ2).<br>3. Kunci partisi *disjoint* Support Set ($N_s = 32 / 16$) dan Test Set pada 4 tugas BBH untuk tiap seed. | Indeks JSON partisi data, state GPU bersih, seed terinisialisasi. |
| **Tahap 2:**<br>Eksekusi 4 Kebijakan Seleksi ($k = 8$) | Jalankan 4 skenario seleksi pada pasangan (Tugas, Seed) yang identik:<br>• Baseline 1 (Seleksi Lengkap): Evaluasi penuh $M \times N_s$ (2.048 eval) $\rightarrow$ himpunan referensi $S_{\text{full}}$.<br>• Baseline 2 (Successive Halving): Evaluasi bertahap $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh; pangkas 50% terburuk tiap ronde secara deterministik.<br>• Baseline 3 (Subset Acak): Ambil $k = 8$ adapter acak tanpa evaluasi loss (0 eval penyaringan).<br>• Skenario Usulan: Evaluasi bertahap $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh; hitung *confidence bound* selisih loss; pangkas hanya kandidat yang pasti kalah dari peringkat ke-8. | Subset 8 adapter terpilih ($S_{\text{metode}}$), biaya evaluasi penyaringan ($C_{\text{eval}}$), detik seleksi. |
| **Tahap 3:**<br>Optimasi Bobot Komposisi LoRA | 1. Ambil $k = 8$ adapter terpilih dari masing-masing kebijakan seleksi.<br>2. Jalankan algoritma optimasi bebas gradien (CMA-ES via Nevergrad) pada contoh support yang sama dengan batas iterasi dan regularisasi L1 identik untuk menemukan koefisien bobot ($w_1 \dots w_8$).<br>3. Terapkan bobot linier pada modul LoRA FLAN-T5-large. | Bobot komposisi $w^*$, Waktu Adaptasi Total (detik), dan Peak VRAM (MB/GB). |
| **Tahap 4:**<br>Evaluasi Test Set & Audit Eliminasi | 1. Evaluasi model gabungan pada Test Set BBH yang independen (tidak pernah disentuh selama seleksi dan optimasi).<br>2. Bandingkan anggota $S_{\text{metode}}$ terhadap $S_{\text{full}}$ untuk menghitung kesalahan eliminasi: $1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$. | Skor Exact Match (EM %), selisih EM (poin), dan Tingkat Kesalahan Eliminasi. |
| **Tahap 5:**<br>Analisis Statistik & Uji Hipotesis | 1. Uji RQ1: Paired test efisiensi waktu dan selisih EM metode usulan vs Seleksi Lengkap.<br>2. Uji RQ2: Analisis sensitivitas OFAT ($M$: 32 vs 64; $N_s$: 16 vs 32) terhadap rasio evaluasi, waktu, dan peak VRAM.<br>3. Uji RQ3: Petakan kurva pertukaran Biaya Evaluasi vs Kesalahan Eliminasi vs Akurasi EM terhadap SH dan Subset Acak. | Keputusan uji $H_{0,1}, H_{0,2}, H_{0,3}$ ($\alpha = 0,05$), tabel komparasi, dan grafik trade-off. |

---

## Lembar Kerja Modul 08: Populasi, Protokol Sampling, & Partisi Dataset

| Atribut Dataset | Spesifikasi Penelitian (Berbasis Data Eksperimen Aktual) |
| :--- | :--- |
| **Sumber / Repositori Data** | 1. **Dataset Benchmark Tugas:** `lukaemon/bbh` (*BIG-Bench Hard*, Suzgun dkk., 2023) dari Hugging Face Hub (sub-tugas utama: `reasoning_about_colored_objects`, serta `boolean_expressions`, `date_understanding`, `logical_deduction_five_objects`).<br>2. **Pustaka Kandidat Adapter:** Organisasi `lorahub` di Hugging Face Hub (196 repositori `lorahub/flan_t5_large-*` tersedia; diambil $M = 64$ adapter berurutan secara deterministik). |
| **Total Jumlah Sampel** | • **Populasi Tugas BBH (`reasoning_about_colored_objects`):** 250 sampel soal penalaran pilihan ganda (`(A)` s.d. `(R)`).<br>• **Sampel Aktif per Seed:** 96 sampel per pengulangan (`32` sampel *Support Set* + `64` sampel *Test Set* terkunci).<br>• **Populasi Kandidat Adapter:** $M = 64$ adapter LoRA (`r = 16`, `lora_alpha = 32`, `target_modules = ["q", "v"]`, ukuran ~18,1 MB/adapter). |
| **Kriteria Inklusi & Eksklusi** | • **Inklusi Adapter:** Memiliki berkas `adapter_config.json` dan `adapter_model.bin` valid untuk arsitektur `google/flan-t5-large` (`SEQ_2_SEQ_LM`).<br>• **Eksklusi Adapter:** Adapter yang ditujukan untuk model selain `flan-t5-large` (sebanyak 141 dari 337 repositori `lorahub` dieksklusi).<br>• **Inklusi/Eksklusi Data Soal:** Sampel dengan pasangan teks `input` dan `target` utuh diikutsertakan; 154 sampel sisa per *seed* di luar kuota $N_s + N_{\text{test}}$ dieksklusi agar ukuran batch evaluasi seragam. |
| **Rasio Pembagian Data** | **Skema Adaptasi Few-Shot (Dari 96 Sampel Aktif per Seed):**<br>• **Training / Support Set ($\mathcal{D}_{\text{sup}}$):** **33,3%** ($N_s = 32$ sampel) — digunakan untuk evaluasi seleksi kandidat bertahap ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$) dan optimasi bobot komposisi CMA-ES.<br>• **Validation Set:** **0%** (Tidak menggunakan pemisahan validasi terpisah karena berada pada rezim *few-shot* 16–32 contoh; penghentian dini dikendalikan langsung oleh *Paired Confidence Bound* pada $\mathcal{D}_{\text{sup}}$).<br>• **Testing Set ($\mathcal{D}_{\text{test}}$):** **66,7%** ($N_{\text{test}} = 64$ sampel) — dikunci rapat untuk evaluasi akhir *Exact Match* (EM). |
| **Penanganan Data Imbalance** | Tidak menggunakan sintesis sampel buatan (seperti SMOTE) karena data berupa teks pertanyaan-jawaban diskrit. Potensi bias urutan sampel dan distribusi kelas opsi jawaban dikendalikan melalui **pengacakan berbenih terkunci (*seeded random shuffling*)** lintas *random seed* (`42, 100, 2025, 777, 999`) dengan evaluasi berpasangan (*paired evaluation*) pada partisi yang identik untuk seluruh metode. |

---

## Lembar Kerja Modul 09: Penjaminan Kualitas Data, Validitas, & Mitigasi Leakage

- [x] **Pencegahan Data Leakage:**  
  Partisi *Support Set* ($\mathcal{D}_{\text{sup}}$, 32 sampel) dan *Test Set* ($\mathcal{D}_{\text{test}}$, 64 sampel) dipisahkan sebelum seleksi kandidat dimulai dan diverifikasi secara terprogram menggunakan `assert len(sup_ids.intersection(test_ids)) == 0`. Seluruh perhitungan rata-rata *loss*, *Standard Error* ($SE$), batas kepercayaan ($LCB_{\text{paired}}$), serta pencarian bobot komposisi CMA-ES hanya mengakses $\mathcal{D}_{\text{sup}}$. Data $\mathcal{D}_{\text{test}}$ hanya diakses satu kali pada fungsi `evaluate_bbh_exact_match_gpu()` setelah bobot komposisi $w^*$ dikunci.

- [x] **Group Splitting / Isolasi Sampel Berpasangan:**  
  Setiap sampel soal diberikan identitas unik (`{task_name}_{idx}`). Pada setiap *random seed*, keempat kebijakan seleksi (*Full Evaluation*, *Uncertainty Staged*, *Successive Halving*, dan *Random Subset*) menerima indeks sampel $\mathcal{D}_{\text{sup}}$ dan $\mathcal{D}_{\text{test}}$ yang 100% identik, sehingga perbandingan antar-metode bebas dari bias perbedaan tingkat kesulitan soal.

- [x] **Penanganan Missing Values & Normalisasi Token:**  
  Seluruh sampel `lukaemon/bbh` telah diperiksa tidak memiliki nilai kosong (*null/missing*). Pada saat tokenisasi target menggunakan `AutoTokenizer` (`google/flan-t5-large`), token *padding* (`pad_token_id = 0`) diubah menjadi label `-100` (`labels[labels == tokenizer.pad_token_id] = -100`) dan dihitung menggunakan `nn.CrossEntropyLoss(ignore_index=-100, reduction="none")`. Langkah ini mencegah token *padding* mengaburkan nilai *cross-entropy loss* per contoh.

- [x] **Uji Reliabilitas Instrumen & Kalibrasi Alat Ukur Komputasional:**  
  1. **Kalibrasi Waktu Eksekusi:** Pengukuran *wall-clock time* menggunakan `time.perf_counter()` yang didahului dan diakhiri oleh `torch.cuda.synchronize()` untuk memastikan seluruh antrean *kernel* asinkron pada GPU NVIDIA GeForce RTX 5050 benar-benar selesai sebelum pencatatan waktu.  
  2. **Kalibrasi Memori Fisik GPU:** Setiap siklus pengujian diawali dengan `torch.cuda.reset_peak_memory_stats()` dan diukur dengan `torch.cuda.max_memory_allocated()`.  
  3. **Konsistensi Presisi:** Seluruh bobot model dasar dan 64 adapter LoRA diseragamkan ke `torch.float16` dengan `requires_grad = False` dan mode evaluasi `PEFT_MODEL.eval()`.

---

## Lembar Kerja Modul 10: Matriks Rencana Analisis Data (*Analysis Plan*)

| Pertanyaan Riset | Data Diperlukan | Metode / Algoritma Analisis | Output / Metrik Evaluasi |
| :--- | :--- | :--- | :--- |
| **RQ1 (Pengaruh Efisiensi & Akurasi):**<br>Pengurangan waktu adaptasi total dan perubahan akurasi *Exact Match* metode usulan vs Seleksi Lengkap pada $M=64, k=8, N_s=32$. | • Log durasi seleksi & optimasi CMA-ES (detik).<br>• Log jumlah evaluasi forward-pass ($C_{\text{eval}}$).<br>• Skor prediksi vs label pada $\mathcal{D}_{\text{test}}$ ($N_{\text{test}}=64$). | • Perhitungan rasio penghematan waktu (%) dan selisih EM ($\Delta\text{EM} = \text{EM}_{\text{usulan}} - \text{EM}_{\text{lengkap}}$).<br>• Uji normalitas Shapiro-Wilk.<br>• *Paired Student's t-test* (1-arah, $\alpha=0,05$) & *Paired Bootstrap* 95% CI (10.000 sampel ulang).<br>• Uji non-inferioritas akurasi dengan margin $\delta = 2,0$ poin persentase. | • Waktu Adaptasi Total (detik) & Penghematan (%).<br>• Akurasi *Exact Match* (%) & $\Delta\text{EM}$ (poin).<br>• Nilai $t$-statistik, $p$-value, dan 95% CI.<br>• Grafik batang komparasi waktu dan akurasi EM. |
| **RQ2 (Sensitivitas & Efisiensi OFAT):**<br>Pengaruh variasi jumlah kandidat ($M: 32 \rightarrow 64$) dan jumlah support ($N_s: 16 \rightarrow 32$) terhadap penghematan evaluasi, waktu, dan memori GPU. | • Log $C_{\text{eval}}$ dan waktu adaptasi pada 3 kondisi OFAT: $(M=32, N_s=32)$, $(M=64, N_s=16)$, dan $(M=64, N_s=32)$.<br>• Log alokasi memori puncak GPU. | • Eksperimen *One-Factor-At-A-Time* (OFAT) dengan menjaga faktor lain konstan.<br>• Analisis rasio evaluasi $C_{\text{eval}} / (M \times N_s)$ dan persentase penghematan waktu relatif terhadap Seleksi Lengkap di tiap kondisi.<br>• Verifikasi batas kepatuhan perangkat keras ($\text{Peak VRAM} \le 8.192\text{ MB}$). | • Rasio Evaluasi (%).<br>• Detik Adaptasi & Persentase Penghematan Waktu per kondisi OFAT.<br>• *Peak VRAM Usage* (MB dan GB).<br>• Tabel perbandingan sensitivitas OFAT. |
| **RQ3 (Trade-off Biaya, Kesalahan Eliminasi, & Akurasi):**<br>Pertukaran biaya evaluasi, kesalahan eliminasi Top-8, dan akurasi EM metode usulan vs *Successive Halving* & *Random Subset*. | • Himpunan 8 adapter terpilih dari tiap metode ($S_{\text{metode}}$) dan referensi Seleksi Lengkap ($S_{\text{full}}$).<br>• Nilai $C_{\text{eval}}$ dan skor EM tiap metode. | • Audit himpunan terpilih menggunakan rumus ketidakcocokan Top-8: $\text{Err} = 1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$.<br>• *Paired t-test* (1-arah, $\alpha=0,05$) pada $\text{Err}_{\text{usulan}}$ vs $\text{Err}_{\text{SH}}$.<br>• Pemetaan diagram pencar (*scatter plot*) 2D/3D antara $C_{\text{eval}}$, $\text{Err}$, dan EM. | • Proporsi Kesalahan Eliminasi (skala $0,000 - 1,000$, kelipatan $0,125$).<br>• Nilai $t$-statistik dan $p$-value uji $H_{0,3}$.<br>• Kurva *Trade-Off* Biaya Evaluasi vs Kesalahan Eliminasi vs Akurasi EM. |

---

## Lembar Kerja Modul 11: Etika Penelitian, Anonimisasi Data, & Reproducibility

1. **Berkas Eksperimen & Artefak Kode (*Reproducible Package*):**  
   - **Notebook Colab:** `notebooks/colab_experiment.ipynb` (pipa seleksi, optimasi CMA-ES, evaluasi, analisis, checkpoint dan ekspor artefak).  
   - **Dependensi:** `requirements-colab.txt`; versi Python/PyTorch dan GPU aktual direkam pada `summary.json` setiap run. Versi paket runtime Colab dapat berubah, sehingga manifest run harus disimpan bersama hasil.

2. **Spesifikasi Lingkungan Eksekusi:**  
   - **Pilot terdahulu:** Windows 11, Python 3.11.9, NVIDIA GeForce RTX 5050 Laptop GPU (VRAM sekitar 8 GB); hasil ini merupakan pilot yang dilaporkan sebelumnya.  
   - **Target run lengkap:** Google Colab T4 GPU. RAM sistem Colab dan VRAM GPU adalah sumber daya terpisah; notebook mencatat GPU dan kapasitas VRAM yang benar-benar dilaporkan runtime. T4 bukan perangkat keras 8 GB, sehingga hasil timing T4 tidak digabungkan dengan pilot RTX 5050.  
   - **Penguncian determinisme (*Random Seed*):** `set_all_seeds()` mengunci `random.seed`, `np.random.seed`, `torch.manual_seed`, dan `torch.cuda.manual_seed_all` pada daftar `{42, 100, 2025, 777, 999}`.

3. **Protokol Anonimisasi, Privasi Data, & Kepatuhan Lisensi:**  
   - **Privasi & PII (*Personally Identifiable Information*):** Penelitian ini menggunakan dataset tolok ukur penalaran logika publik (*BIG-Bench Hard*) dan bobot model bahasa terbuka yang **sama sekali tidak mengandung data pribadi, rekam medis, atau identitas subjek manusia**, sehingga bebas dari risiko pelanggaran privasi data.  
   - **Kepatuhan Lisensi Terbuka:** Model dasar `google/flan-t5-large`, pustaka adapter `lorahub`, dan dataset `lukaemon/bbh` digunakan sesuai lisensi sumber terbuka (*Apache-2.0 / MIT License*) dengan sitasi akademik penuh kepada penulis aslinya.  
   - **Integritas Ilmiah (*Anti-Manipulasi & Pelaporan Hasil Negatif*):** Seluruh metrik waktu, penggunaan VRAM, tingkat kesalahan eliminasi, dan skor akurasi dilaporkan langsung dari keluaran perangkat keras tanpa fabrikasi data maupun penghapusan hasil negatif (*null/negative findings*).

---

## Lembar Kerja Modul 12: Integrasi Final Research Canvas (22 Komponen) & Log Peer-Review

### A. Dokumen Final Research Canvas 1 Halaman (22 Komponen)

| No & Komponen | Isi Ringkas Berbasis Bukti & Data Eksperimen | No & Komponen | Isi Ringkas Berbasis Bukti & Data Eksperimen |
| :--- | :--- | :--- | :--- |
| **1. Topik & Bidang Riset** | *Natural Language Processing* (NLP) — Seleksi adapter LoRA untuk komposisi model bahasa pada adaptasi *few-shot*. | **12. Hipotesis Statistik ($\alpha=0,05$)** | • $H_{1,1}: \mu(T_{\text{usulan}}) < \mu(T_{\text{lengkap}})$<br>• $H_{1,2}: \mu(\text{EM}_{\text{usulan}} - \text{EM}_{\text{lengkap}}) > -2,0\%$<br>• $H_{1,3}: \mu(\text{Err}_{\text{usulan}}) < \mu(\text{Err}_{\text{SH}})$ |
| **2. Masalah Penelitian** | Seleksi lengkap $M=64$ adapter pada $N_s=32$ contoh menuntut 2.048 evaluasi (lambat), sedangkan pemangkasan deterministik membuang kandidat berguna akibat *noise* sampel kecil. | **13. Desain Penelitian** | Eksperimen Komputasional Terkontrol Berpasangan (*True Experiment*) & *Benchmark Komparatif* pada perangkat keras dan partisi data identik. |
| **3. Bukti Masalah Empiris** | • *LoraHub* (COLM 2024): Penyaringan berbasis *loss* menurunkan akurasi *Reasoning about Colored Objects* dari 40,0% ke 33,3%.<br>• *Transformer²* (ICLR 2025): Sub-sampling statis 3% sampel (~11 menit) tidak mengendalikan batas ketidakpastian kandidat. | **14. Populasi & Dataset** | • Dataset `lukaemon/bbh` (`reasoning_about_colored_objects`, $N=250$ soal; diambil $N_s=32$ support & $N_{\text{test}}=64$ test per *seed*).<br>• Pustaka $M=64$ adapter `lorahub/flan_t5_large-*`. |
| **4. Tujuan Penelitian** | Mengevaluasi seleksi adapter bertahap berbasis ketidakpastian pada `FLAN-T5-large` dengan target anggaran alokasi memori ≤8 GB; benchmark lengkap di Colab T4. | **15. Instrumen & Koleksi Data** | Notebook Colab PyTorch/PEFT; perekam waktu tersinkron CUDA, `eval_counter`, GPU/VRAM aktual, dan `max_memory_allocated()`. T4 bukan kartu fisik 8 GB. |
| **5. Pertanyaan Penelitian (RQ)** | • **RQ1:** Pengurangan waktu & perubahan EM vs Seleksi Lengkap?<br>• **RQ2:** Efek variasi $M (32 \rightarrow 64)$ & $N_s (16 \rightarrow 32)$?<br>• **RQ3:** *Trade-off* biaya, salah eliminasi, & EM vs SH dan Acak? | **16. Kontrol Kualitas Data** | Partisi *disjoint* terverifikasi (`assert` irisan 0), pengabaian token *padding* (`ignore_index=-100`), dan penguncian 5 *random seed*. |
| **6. Tinjauan Literatur Kunci** | 10 artikel primer: Huang dkk. (2024), Sun dkk. (2025), Zhao dkk. (2024), Ostapenko dkk. (2024), Wang dkk. (2024), Chronopoulou dkk. (2023), Yadav dkk. (2023), Ponti dkk. (2023), Suzgun dkk. (2023), Jamieson & Talwalkar (2016). | **17. Analysis Plan** | Uji Shapiro-Wilk, *Paired t-test* / Wilcoxon ($\alpha=0,05$), *Paired Bootstrap* 95% CI, analisis sensitivitas OFAT, dan pemetaan kurva *trade-off*. |
| **7. Teori / Model Komputasi** | Komposisi linier LoRA via optimasi bebas gradien CMA-ES (*Nevergrad*) dipadukan dengan *Paired Lower Confidence Bound* ($t$-Student) pada jadwal bertahap. | **18. Etika & Repositori** | Dataset/model publik dengan lisensi yang perlu diverifikasi, tanpa subjek manusia; notebook Colab dan manifest hasil disimpan di repository/Drive. Versi runtime dicatat, tetapi tidak dijamin deterministik bit-per-bit. |
| **8. Research Gap** | **Methodological & Empirical Gap:** Belum adanya aturan penghentian bertahap komposisi LoRA yang memakai batas kepercayaan selisih berpasangan pada contoh *support* yang sama beserta audit kesalahan eliminasinya di GPU 8 GB. | **19. Target Hasil (Expected)** | Penghematan evaluasi & waktu $\ge 40\%$, penggunaan Peak VRAM $\le 8\text{ GB}$, kesalahan eliminasi lebih rendah dari SH, dan penurunan EM $\le 2,0\%$. |
| **9. Kebaruan (Novelty)** | Kriteria eliminasi bertahap ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$) berbasis *Paired Confidence Bound* terhadap kandidat peringkat ke-8 ($LCB_{\text{paired}}(i, b) > 0$) sebelum optimasi CMA-ES. | **20. Status Hasil** | Pilot RTX 5050 yang dilaporkan sebelumnya (satu tugas, dua seed) memberi indikasi penghematan waktu/evaluasi; H1 nominal $p=0,0346$ tetapi belum konfirmatori. H2/H3 belum signifikan. Angka pilot tidak mewakili benchmark Colab T4 yang belum dijalankan. |
| **10. Variabel Penelitian** | • **Bebas:** Kebijakan seleksi (4 metode), $M \in \{32, 64\}$, $N_s \in \{16, 32\}$.<br>• **Terikat:** Waktu adaptasi, EM (%), $C_{\text{eval}}$, Kesalahan Eliminasi, Peak VRAM.<br>• **Kontrol:** `flan-t5-large` FP16, $k=8$, konfigurasi CMA-ES terkunci, Google Colab T4; anggaran memori yang diuji ≤8 GB. | **21. Diskusi & Keterbatasan** | Pilot dua seed menunjukkan pola yang menarik, tetapi tidak membuktikan keunggulan populasi atau mekanisme interferensi. T4 dan RTX 5050 adalah lingkungan berbeda; simpulan utama menunggu hasil Colab dan harus menyebutkan keterbatasan jumlah tugas/seed. |
| **11. Definisi Operasional** | • $C_{\text{eval}}$: Cacah forward-pass pasangan (kandidat, support).<br>• $\text{Err} = 1 - (\|S_{\text{metode}} \cap S_{\text{full}}\|/8)$.<br>• EM: Persentase kecocokan jawaban pada $\mathcal{D}_{\text{test}}$. | **22. Kesimpulan & Agenda Lanjutan** | Kesimpulan belum ditetapkan. Setelah run lengkap, laporkan ukuran efek dan interval kepercayaan, termasuk hipotesis yang tidak didukung; selidiki interferensi komposisi sebagai kemungkinan, bukan fakta kausal. |

---

### B. Log Peer-Review Research Canvas

- **Pemilik Canvas:** Arkan Ramadhan Nugraha (241524033) & Ihsan Fauzi (241524048)  
- **Reviewer:** Rekan Sejawat Kelompok Laboratorium Kelas 3B-D4  

| Kriteria Evaluasi Logika | Status (Ya/Tidak) | Catatan Masukan Reviewer & Tindak Lanjut Perbaikan |
| :--- | :---: | :--- |
| **Apakah masalah didukung bukti nyata?** | **[x] Ya** [ ] Tdk | Bukti kuantitatif dari literatur *LoraHub* (penurunan skor 40,0 ke 33,3) dan pengukuran langsung 2.048 evaluasi (80,84 detik pada RTX 5050) sudah sangat konkret dan bebas asumsi. |
| **Apakah RQ selaras dengan metode analisis?** | **[x] Ya** [ ] Tdk | Ketiga RQ terhubung langsung dengan pengujian *Paired t-test* (RQ1 & RQ3), skema OFAT (RQ2), serta metrik waktu, *Exact Match*, dan *Elimination Error*. |
| **Apakah Novelty dinyatakan secara eksplisit?** | **[x] Ya** [ ] Tdk | Penggunaan *Paired Lower Confidence Bound* ($LCB_{\text{paired}} > 0$) terhadap kandidat peringkat ke-8 pada jadwal $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ sudah dirumuskan secara matematis dan dibedakan tegas dari *Successive Halving*. |
| **Apakah ada risiko data leakage?** | [ ] Ya **[x] Tdk** | Risiko *data leakage* telah dimitigasi sepenuhnya melalui partisi *disjoint* terkunci (`assert` irisan nol antara 32 sampel *support* dan 64 sampel *test*) serta mask `-100` pada token *padding*. |

---

## Lembar Kerja Modul 13: Draf Mini Proposal Penelitian

# SELEKSI ADAPTER LORA BERTAHAP BERBASIS KETIDAKPASTIAN DENGAN ANGGARAN MEMORI GPU 8 GB

**Penyusun:** Arkan Ramadhan Nugraha (241524033), Ihsan Fauzi (241524048)  
**Program Studi Sarjana Terapan (D4) Teknik Informatika — Politeknik Negeri Bandung**

---

### BAB I: PENDAHULUAN

#### 1.1 Latar Belakang dan Bukti Masalah Empiris
Adaptasi model bahasa besar (*Large Language Models*) pada tugas baru dengan sedikit contoh berlabel (*few-shot learning*) dapat dilakukan secara efisien tanpa pelatihan gradien penuh melalui komposisi linier beberapa modul *Low-Rank Adaptation* (LoRA), sebagaimana diperkenalkan oleh *LoraHub* (Huang dkk., 2024). Dalam skenario pustaka terbuka yang memiliki puluhan kandidat adapter terlatih ($M = 64$), sistem harus memilih subset kecil ($k = 8$ adapter) sebelum mengoptimalkan koefisien penggabungannya menggunakan algoritma bebas gradien *Covariance Matrix Adaptation Evolution Strategy* (CMA-ES).

Masalah utama terletak pada tahap penyaringan kandidat awal. Evaluasi penuh (*Full Evaluation*) atas 64 kandidat pada 32 contoh *support* membutuhkan $64 \times 32 = 2.048$ operasi *forward-pass*. Berdasarkan pengukuran aktual pada perangkat keras konsumen NVIDIA GeForce RTX 5050 (8 GB VRAM) dengan model `google/flan-t5-large`, proses seleksi lengkap ini menghabiskan rata-rata waktu **80,84 detik** per tugas. Sebaliknya, metode pemangkasan cepat seperti sub-sampling statis (*CEM-light* pada *Transformer²*, Sun dkk., 2025) atau *Successive Halving* (Jamieson & Talwalkar, 2016) memangkas kandidat secara deterministik berdasarkan rata-rata *loss* titik pada ukuran sampel awal yang sangat kecil ($n = 4$). Pada ukuran sampel sekecil itu, varians kesalahan per soal sangat lebar sehingga kandidat yang sebenarnya unggul rentan tereliminasi secara prematur (*false pruning*). Bukti empiris pada laporan *LoraHub* (Huang dkk., 2024) juga menunjukkan bahwa penyaringan kasar berbasis *loss* titik bersifat inkonsisten: meskipun menaikkan rerata skor *BIG-Bench Hard* (BBH) dari 34,7% menjadi 35,4%, metode tersebut justru menurunkan akurasi pada tugas *Reasoning about Colored Objects* dari **40,0% menjadi 33,3%**.

#### 1.2 Rumusan Masalah dan Pertanyaan Penelitian (Research Questions)
Bagaimana merancang kebijakan penyaringan kandidat adapter LoRA secara bertahap yang mampu memangkas biaya evaluasi dan waktu adaptasi dalam anggaran memori GPU 8 GB, sembari mengendalikan risiko kesalahan eliminasi akibat derau sampel kecil? Pertanyaan penelitian ini dijabarkan menjadi:
1. **RQ1 (Pengaruh):** Seberapa besar metode seleksi bertahap berbasis ketidakpastian mengurangi waktu adaptasi total dan mengubah akurasi *Exact Match* pada tugas BBH ($M = 64, k = 8, N_s = 32$) dibandingkan Seleksi Lengkap?
2. **RQ2 (Efisiensi & Sensitivitas):** Bagaimana perubahan jumlah kandidat ($M: 32 \rightarrow 64$) dan jumlah contoh *support* ($N_s: 16 \rightarrow 32$) memengaruhi rasio evaluasi, waktu adaptasi, dan pemakaian puncak VRAM metode usulan dibandingkan Seleksi Lengkap?
3. **RQ3 (Trade-Off):** Bagaimana pertukaran antara biaya evaluasi, tingkat kesalahan eliminasi terhadap Top-8 referensi, dan akurasi komposisi metode usulan dibandingkan *Successive Halving* serta *Subset* Acak?

#### 1.3 Tujuan Penelitian
Mengembangkan, mengimplementasikan, dan mengevaluasi secara terkontrol algoritma *Uncertainty-Aware Staged Adapter Selection* untuk komposisi *few-shot* `google/flan-t5-large` dengan anggaran alokasi memori GPU maksimum 8 GB. Pengukuran direncanakan pada Google Colab T4; kapasitas perangkat dan penggunaan aktual dilaporkan terpisah. Tujuan analisis adalah mengestimasi efisiensi waktu, ketepatan retensi kandidat Top-8, dan profil pertukaran akurasi terhadap tiga metode pembanding, tanpa mengasumsikan hipotesis akan terbukti.

#### 1.4 Batasan Masalah
1. Model dasar dikunci pada `google/flan-t5-large` (~780M parameter) dengan bobot dibekukan (*frozen*) dalam presisi `FP16`.
2. Ruang kandidat diambil dari repositori publik `lorahub/flan_t5_large-*` ($M \le 64$) dengan ukuran komposisi tetap $k = 8$ adapter dan optimizer CMA-ES (`nevergrad`).
3. Pilot terdahulu dijalankan pada NVIDIA GeForce RTX 5050; benchmark lengkap direncanakan pada satu Google Colab T4. T4 memiliki kapasitas VRAM lebih besar dari 8 GB, sehingga batas 8 GB pada run baru adalah anggaran penggunaan terukur, bukan spesifikasi fisik GPU.

#### 1.5 Manfaat Penelitian
Menyediakan protokol penyaringan adapter LoRA yang hemat komputasi dan dapat dijalankan langsung pada perangkat keras kelas konsumen (VRAM $\le 8\text{ GB}$), serta memberikan bukti empiris yang transparan mengenai hubungan antara ketepatan seleksi berbasis *loss* individual dengan akurasi komposisi akhir.

---

### BAB II: TINJAUAN PUSTAKA DAN KERANGKA TEORI

#### 2.1 Sintesis State-of-the-Art dan Penelitian Terdahulu
Metode komposisi model modular terkini dapat dikelompokkan ke dalam tiga pendekatan:
1. **Komposisi Berbasis Optimasi Few-Shot:** *LoraHub* (Huang dkk., 2024) menggabungkan bobot LoRA secara linier menggunakan CMA-ES bebas gradien pada sedikit contoh *support*. *Transformer²* (Sun dkk., 2025) mengadaptasi komponen nilai singular matriks bobot menggunakan *Cross-Entropy Method* (CEM). Keduanya terkendala oleh mahalnya evaluasi kandidat jika seluruh pustaka diuji penuh, atau risiko penurunan kualitas jika sampel dipangkas secara statis.
2. **Perutean Tanpa Evaluasi Loss Tugas (*Zero-Shot Routing*):** *LoraRetriever* (Zhao dkk., 2024) dan *AdapterSoup* (Chronopoulou dkk., 2023) memilih adapter berdasarkan kemiripan *embedding* teks, sedangkan *Arrow* (Ostapenko dkk., 2024) menggunakan dekomposisi spektral (SVD) bobot. Pendekatan ini cepat tetapi tidak mengukur *loss* aktual kandidat pada distribusi contoh *support* sasaran.
3. **Fusi Dinamis & Resolusi Interferensi:** *LoRA-Flow* (Wang dkk., 2024) melatih gerbang fusi per token namun membutuhkan ~200 contoh berlabel (di luar rezim *few-shot* 16–32 contoh). *TIES-Merging* (Yadav dkk., 2023) dan *Polytropon* (Ponti dkk., 2023) berfokus pada penggabungan parameter atau pelatihan bersama, bukan pada penyaringan hemat biaya dari pustaka adapter lepas.

#### 2.2 Identifikasi Research Gap dan Kontribusi (Novelty)
*Successive Halving* (Jamieson & Talwalkar, 2016) memangkas 50% kandidat terburuk di tiap ronde secara deterministik tanpa memperhitungkan lebarnya varians sampel kecil.
- **Methodological Gap:** Belum adanya aturan penghentian bertahap untuk komposisi LoRA yang memanfaatkan batas kepercayaan dari selisih kerugian berpasangan (*paired loss differences*) pada contoh *support* yang sama guna mencegah eliminasi dini kandidat yang masih kompetitif.
- **Empirical / Performance Gap:** Belum adanya bukti eksperimental terkontrol mengenai rasio penghematan evaluasi, waktu adaptasi nyata, tingkat kesalahan eliminasi terhadap Top-$k$ seleksi lengkap, dan akurasi *Exact Match* komposisi `FLAN-T5-large` dalam anggaran alokasi VRAM 8 GB.
- **Kebaruan (Novelty):** Merumuskan kriteria eliminasi bertahap ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh *support*) berbasis *Paired Lower Confidence Bound* ($LCB_{\text{paired}} > 0$) terhadap kandidat ambang peringkat ke-$k$ ($k=8$) sebelum optimasi CMA-ES, serta mengaudit langsung proporsi kesalahan eliminasinya terhadap Seleksi Lengkap.

#### 2.3 Kerangka Konseptual / Landasan Teori
Pada pos evaluasi ke-$t$ dengan ukuran sampel kumulatif $n \in \{4, 8, 16, 32\}$, setiap kandidat aktif $i \in \mathcal{A}_t$ memiliki catatan kerugian per contoh $L_{i,1}, \dots, L_{i,n}$ dan rata-rata $\bar{L}_i = \frac{1}{n}\sum_{j=1}^n L_{i,j}$. Kandidat aktif diurutkan berdasarkan $\bar{L}_i$, dan kandidat pada peringkat ke-$k$ ($k = 8$) ditetapkan sebagai kandidat ambang patokan $b$. Karena seluruh kandidat dievaluasi pada contoh *support* $j$ yang identik, selisih kerugian berpasangan dihitung sebagai:
$$d_{i,b,j} = L_{i,j} - L_{b,j}, \quad \bar{d}_{i,b} = \frac{1}{n}\sum_{j=1}^{n} d_{i,b,j}, \quad SE_d(i,b) = \frac{\sqrt{\frac{1}{n-1}\sum_{j=1}^n (d_{i,b,j} - \bar{d}_{i,b})^2}}{\sqrt{n}}$$
Batas bawah kepercayaan satu arah pada tingkat signifikansi $\alpha_{\text{sel}} = 0,10$ (derajat bebas $df = n - 1$) adalah:
$$LCB_{\text{paired}}(i, b) = \bar{d}_{i,b} - t_{1 - \alpha_{\text{sel}}, \, n-1} \cdot SE_d(i,b)$$
Kandidat $i$ dieliminasi secara dini jika dan hanya jika $LCB_{\text{paired}}(i, b) > 0$ dan jumlah kandidat bertahan $\ge k$. Setelah tahap seleksi menghasilkan 8 adapter, matriks bobot digabungkan secara linier $\Phi(w) = \sum_{m=1}^8 w_m \Phi_{s_m}$ dan dioptimalkan menggunakan CMA-ES untuk meminimalkan $\frac{1}{N_s}\sum_{j=1}^{N_s} \mathcal{L}_{\text{CE}}(f_{\Phi(w)}(x_j), y_j) + \lambda \sum_{m=1}^8 |w_m|$.

---

### BAB III: METODOLOGI PENELITIAN DAN HASIL EKSPERIMEN

#### 3.1 Desain Penelitian dan Tahapan Alur Riset
Penelitian menggunakan **Desain Eksperimen Komputasional Terkontrol Berpasangan (*Paired Controlled Experiment*)** dan **Benchmark Komparatif**. Pilot awal dilaporkan berjalan pada RTX 5050; run lengkap direncanakan pada Google Colab T4. Karena kelas GPU berbeda, hasil waktu dan memori dari kedua lingkungan dilaporkan terpisah dan tidak dipool. Empat perlakuan kebijakan seleksi diuji pada kondisi perangkat keras dan partisi data yang identik dalam masing-masing run: (1) *Full Evaluation* (Baseline 1), (2) *Uncertainty-Aware Staged Selection* (Metode Usulan), (3) *Successive Halving* (Baseline 2), dan (4) *Random Subset* (Baseline 3). Alur riset meliputi: penyiapan pustaka $M=64$ adapter, partisi data *disjoint* per *seed*, eksekusi penyaringan kandidat hingga terpilih $k=8$ adapter, optimasi bobot komposisi CMA-ES pada $\mathcal{D}_{\text{sup}}$, evaluasi *Exact Match* pada $\mathcal{D}_{\text{test}}$ yang terkunci, serta pengujian hipotesis statistik dan analisis sensitivitas OFAT.

#### 3.2 Populasi, Sampel, Dataset, dan Protokol Pengumpulan Data
- **Populasi & Sampel Tugas:** Dataset `lukaemon/bbh` (Suzgun dkk., 2023) sub-tugas `reasoning_about_colored_objects` ($N = 250$ sampel). Pada setiap *random seed*, diambil sampel aktif secara acak terkunci sebanyak $N_s = 32$ contoh untuk *Support Set* ($\mathcal{D}_{\text{sup}}$, 33,3%) dan $N_{\text{test}} = 64$ contoh untuk *Test Set* ($\mathcal{D}_{\text{test}}$, 66,7%).
- **Populasi Kandidat Adapter:** $M = 64$ modul LoRA publik dari repositori `lorahub/flan_t5_large-*` (`r=16`, `lora_alpha=32`, `target_modules=["q", "v"]`, ukuran ~18,1 MB/adapter) yang kompatibel dengan model dasar `google/flan-t5-large`.

#### 3.3 Operasionalisasi Variabel dan Instrumen Penelitian
- **Variabel Bebas (Independen):** Kebijakan seleksi kandidat (4 metode), jumlah kandidat awal $M \in \{32, 64\}$, dan jumlah contoh *support* $N_s \in \{16, 32\}$.
- **Variabel Terikat (Dependen):**
  1. *Jumlah Evaluasi Adapter–Contoh ($C_{\text{eval}}$):* Cacah forward-pass pasangan `(adapter, sampel support)` selama seleksi.
  2. *Waktu Adaptasi Total ($T_{\text{adapt}}$):* Durasi *wall-clock* (detik) dari awal seleksi hingga optimasi CMA-ES selesai, diukur dengan `time.perf_counter()` setelah `torch.cuda.synchronize()`.
  3. *Tingkat Kesalahan Eliminasi ($\text{Err}$):* Proporsi kandidat Top-8 referensi ($S_{\text{full}}$) yang gagal dipertahankan oleh metode cepat, dihitung dengan $\text{Err} = 1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$.
  4. *Akurasi Tugas (*Exact Match* / EM):* Persentase kecocokan tepat teks prediksi model gabungan terhadap label target pada $\mathcal{D}_{\text{test}}$.
  5. *Pemakaian Memori Puncak GPU (*Peak VRAM*):* Alokasi memori maksimum (MB) yang dicatat oleh `torch.cuda.max_memory_allocated()`.
- **Variabel Kontrol:** Model dasar `google/flan-t5-large` (`torch.float16`, beku), subset terpilih $k=8$, anggaran CMA-ES 25 evaluasi (Nevergrad NGOpt), regularisasi $L_1$ $\lambda=10^{-3}$ sesuai notebook Colab, dan satu GPU T4 untuk benchmark lengkap. Konfigurasi ini perlu dipastikan sebelum eksekusi; angka pilot lama berasal dari versi lingkungan/kode terdahulu.

#### 3.4 Penjaminan Kualitas Data dan Mitigasi Risiko Bias/Leakage
1. **Isolasi Anti-Leakage:** Partisi $\mathcal{D}_{\text{sup}}$ dan $\mathcal{D}_{\text{test}}$ dipisahkan secara *disjoint* dan diverifikasi dengan `assert len(sup_ids.intersection(test_ids)) == 0`. Data $\mathcal{D}_{\text{test}}$ dikunci dan hanya dievaluasi satu kali setelah bobot komposisi $w^*$ selesai dioptimalkan.
2. **Normalisasi Masking Token:** Token *padding* (`pad_token_id = 0`) pada target diubah menjadi `-100` dan diabaikan melalui `nn.CrossEntropyLoss(ignore_index=-100, reduction="none")` agar panjang sekuens tidak membiaskan nilai *loss* per contoh.
3. **Evaluasi Berpasangan Terkunci:** Seluruh metode diuji pada indeks sampel dan *random seed* yang identik.

#### 3.5 Rencana Analisis Data (Analysis Plan) dan Kriteria Evaluasi
- **Analisis RQ1:** Uji *Paired Student's t-test* satu arah ($\alpha = 0,05$) dan *Paired Bootstrap* 95% CI (10.000 *resamples*) untuk menguji pengurangan waktu adaptasi ($H_{0,1}: \mu(T_{\text{usulan}}) \ge \mu(T_{\text{lengkap}})$) serta uji non-inferioritas akurasi EM dengan batas toleransi $\delta = 2,0$ poin persentase ($H_{0,2}: \mu(\text{EM}_{\text{usulan}} - \text{EM}_{\text{lengkap}}) \le -2,0\%$).
- **Analisis RQ2:** Analisis sensitivitas *One-Factor-At-A-Time* (OFAT) pada kondisi $(M=32, N_s=32)$, $(M=64, N_s=16)$, dan $(M=64, N_s=32)$ terhadap rasio evaluasi, persentase penghematan waktu, serta apakah alokasi puncak terukur berada dalam anggaran 8.192 MB. Kapasitas fisik GPU dicatat terpisah.
- **Analisis RQ3:** Audit proporsi kesalahan eliminasi ($\text{Err}$) dan uji *Paired t-test* satu arah ($\alpha = 0,05$) terhadap *Successive Halving* ($H_{0,3}: \mu(\text{Err}_{\text{usulan}}) \ge \mu(\text{Err}_{\text{SH}})$), dilengkapi pemetaan kurva *trade-off* biaya–kesalahan eliminasi–akurasi.

#### 3.6 Hasil Pilot Terdahulu dan Rencana Pengujian Konfirmatori
> **Status bukti:** Tabel 3.1–3.2 di bawah adalah angka pilot RTX 5050 yang dilaporkan sebelumnya (satu tugas, dua seed: 42 dan 100), bukan hasil eksekusi ulang notebook Colab. Run penuh empat tugas × lima seed di T4 belum dijalankan. Angka pilot dipertahankan sebagai konteks eksploratif dan tidak boleh diklaim sebagai hasil konfirmatori T4.

Tabel 3.1 merangkum hasil pilot pada tugas `reasoning_about_colored_objects` lintas dua *random seed* berpasangan (`seed = 42` dan `seed = 100`):

**Tabel 3.1: Rekapitulasi Performa Empat Kebijakan Seleksi pada GPU RTX 5050 ($M=64, k=8, N_s=32$)**

| Kebijakan Seleksi | Evaluasi Rata-rata (Rasio) | Waktu Adaptasi Total (Penghematan) | Kesalahan Eliminasi vs $S_{\text{full}}$ | Akurasi Exact Match (Test Set) | Peak VRAM Usage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Evaluation (Baseline 1)** | 2.048 (100,0%) | 80,84s (+0,0%) | 0,000 (0,0%) | 28,91% | 2.012,1 MB |
| **Uncertainty Staged (Usulan)** | **506 (24,7%)** | **28,36s (+64,9%)** | **0,062 (6,25%)** | 27,34% | 2.012,1 MB |
| **Successive Halving (Baseline 2)** | 640 (31,2%) | 33,31s (+58,8%) | 0,125 (12,50%) | 32,81% | 2.012,1 MB |
| **Random Subset (Baseline 3)** | 0 (0,0%) | 9,91s (+87,7%) | 0,938 (93,75%) | 34,38% | 2.012,1 MB |

Rincian per *seed* menunjukkan:
1. Pada **Seed 42**, metode usulan hanya menggunakan **644 evaluasi (31,4%)** dan memangkas waktu dari **90,69 detik menjadi 32,49 detik**, namun berhasil menangkap **8 dari 8 adapter terbaik secara sempurna (`Err = 0,000`)** dan menghasilkan akurasi *Exact Match* yang identik dengan Seleksi Lengkap (**25,00%**).
2. Pada **Seed 100**, metode usulan mengeliminasi kandidat buruk lebih cepat sehingga hanya membutuhkan **368 evaluasi (18,0%)** dalam waktu **24,24 detik** (lebih cepat dari *Successive Halving* yang membutuhkan 640 evaluasi / 34,26 detik), dengan kesalahan eliminasi yang sama (**0,125**).

Tabel 3.2 menyajikan hasil pengujian perubahan satu faktor pada satu waktu (OFAT, RQ2):

**Tabel 3.2: Hasil Eksperimen Sensitivitas OFAT pada GPU RTX 5050**

| Konfigurasi OFAT | Evaluasi Usulan / Penuh (Rasio) | Waktu Usulan vs Seleksi Lengkap | Persentase Penghematan Waktu | Peak VRAM Usage |
| :--- | :---: | :---: | :---: | :---: |
| **Kondisi 1 ($M=32, N_s=32$)** | 484 / 1.024 (47,3%) | 29,47s vs 45,50s | **35,2%** | 2.012,6 MB |
| **Kondisi 2 ($M=64, N_s=16$)** | 436 / 1.024 (42,6%) | 25,69s vs 56,63s | **54,6%** | 2.012,1 MB |
| **Kondisi Utama ($M=64, N_s=32$)** | 644 / 2.048 (31,4%) | 42,87s vs 75,25s | **43,0%** | 2.012,6 MB |

Angka OFAT di atas merupakan hasil pilot satu seed. Secara deskriptif, rasio evaluasi yang dilaporkan berubah dari **47,3%** pada $M=32$ menjadi **31,4%** pada $M=64$; ini belum cukup untuk menyimpulkan tren umum. Memori puncak yang dilaporkan sekitar **2.012,6 MB** pada RTX 5050 dan harus diukur ulang pada T4.

**Uji hipotesis pada pilot ($\alpha=0,05$; N=2, df=1) — seluruhnya eksploratif:**
1. **H1 (waktu):** Selisih yang dilaporkan **$-52,47$ detik**, dengan *paired bootstrap CI* $[-58,21\text{s}, -46,74\text{s}]$, dan *paired t-test* satu arah $t=-9,1554$, $p=0,0346$. Ini adalah hasil nominal pada dua pasangan saja; asumsi distribusi tidak dapat dinilai secara bermakna dan bootstrap dengan N=2 sangat rapuh. Jangan menyimpulkan H1 terkonfirmasi sebelum run yang direncanakan selesai.
2. **H2 (non-inferioritas EM):** Selisih rata-rata yang dilaporkan **$-1,56$ poin**, di dalam margin $-2,0$ secara deskriptif, tetapi uji satu arah menghasilkan $t=0,2800$, $p=0,4131$. Non-inferioritas **belum dibuktikan**.
3. **H3 (kesalahan eliminasi vs SH):** Rata-rata pilot yang dilaporkan adalah 0,062 vs 0,125; uji menghasilkan $t=-1,0000$, $p=0,2500$. Keunggulan statistik **belum dibuktikan**.
4. **Komposisi adapter:** EM pilot Full/Usulan (28,91%/27,34%) berada di bawah Random Subset (34,38%). Ini merupakan observasi pada tugas dan sampel terbatas, konsisten dengan kemungkinan interferensi komposisi, tetapi tidak membuktikan mekanisme kausal atau mengonfirmasi temuan literatur secara independen.

---

### DAFTAR PUSTAKA (Format APA)

1. Chronopoulou, A., Peters, M. E., Fraser, A., & Dodge, J. (2023). AdapterSoup: Weight averaging to improve generalization of pretrained language models. *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2023)*, 2054–2063. https://arxiv.org/abs/2302.07027
2. Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024). LoraHub: Efficient cross-task generalization via dynamic LoRA composition. *First Conference on Language Modeling (COLM 2024)*. https://arxiv.org/abs/2307.13269
3. Jamieson, K., & Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *Proceedings of the 19th International Conference on Artificial Intelligence and Statistics (AISTATS 2016)*, PMLR 51, 240–248. https://arxiv.org/abs/1502.07943
4. Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., Caccia, L., & Sordoni, A. (2024). Towards modular LLMs by building and reusing a library of LoRAs. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235. https://arxiv.org/abs/2405.11157
5. Ponti, E. M., Sordoni, A., Bengio, Y., & Reddy, S. (2023). Combining modular skills in multitask learning. *The Eleventh International Conference on Learning Representations (ICLR 2023)*. https://arxiv.org/abs/2202.13914
6. Sun, Q., Cetin, E., & Tang, Y. (2025). Transformer-Squared: Self-adaptive LLMs. *The Thirteenth International Conference on Learning Representations (ICLR 2025)*.
7. Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., Chowdhery, A., Le, Q. V., Chi, E. H., Zhou, D., & Wei, J. (2023). Challenging BIG-Bench tasks and whether chain-of-thought can solve them. *Findings of the Association for Computational Linguistics: ACL 2023*, 13003–13051. https://arxiv.org/abs/2210.09261
8. Wang, H., Ping, B., Wang, S., Han, X., Chen, Y., Liu, Z., & Sun, M. (2024). LoRA-Flow: Dynamic LoRA fusion for large language models in generative tasks. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)*. https://arxiv.org/abs/2402.13908
9. Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). TIES-Merging: Resolving interference when merging models. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, 36. https://arxiv.org/abs/2306.01708
10. Zhao, Z., Gan, L., Wang, G., Zhou, W., Yang, H., Kuang, K., & Wu, F. (2024). LoraRetriever: Input-aware LoRA retrieval and composition for mixed tasks in the wild. *Findings of the Association for Computational Linguistics: ACL 2024*. https://arxiv.org/abs/2402.09997

---

## Lembar Kerja Modul 14: Materi Simulasi Presentasi & Pertahanan (*Defense*) Proposal

*(Struktur 7 Slide Inti — Alokasi 10 Menit Presentasi + 10 Menit Tanya Jawab)*

### Slide 1: Judul & Identitas Penelitian
- **Judul:** Seleksi Adapter LoRA Bertahap Berbasis Ketidakpastian (*Uncertainty-Aware Staged Adapter Selection*) untuk Komposisi Model Bahasa *Few-Shot* dengan Anggaran Memori GPU 8 GB.
- **Peneliti:** Arkan Ramadhan Nugraha (241524033) & Ihsan Fauzi (241524048) — D4 Teknik Informatika, JTK POLBAN.
- **Objek & Lingkungan:** `google/flan-t5-large` (FP16) + 64 Adapter `LoraHub`; pilot pada RTX 5050, benchmark lanjutan direncanakan di Colab T4 dengan anggaran penggunaan VRAM terukur 8 GB.

### Slide 2: Masalah Penelitian & Bukti Empiris
- **Masalah Komputasi:** Seleksi lengkap 64 adapter $\times$ 32 sampel *support* menuntut **2.048 evaluasi forward-pass**; pilot terdahulu melaporkan **80,84 detik** pada RTX 5050 (angka ini bukan hasil Colab T4).
- **Masalah Ketepatan Seleksi Cepat:** Pemangkasan deterministik (*Successive Halving* / *point-estimate*) pada sampel awal kecil ($n=4$) rentan membuang adapter unggul akibat varians sampel yang bising.
- **Bukti Literatur:** Pada *LoraHub* (COLM 2024), penyaringan *loss* titik menurunkan akurasi tugas *Reasoning about Colored Objects* dari **40,0% ke 33,3%**.

### Slide 3: Pertanyaan Penelitian (RQ) & Tujuan Terukur
- **Tujuan:** Mengukur penghematan waktu dan retensi kandidat Top-8 dalam anggaran alokasi memori GPU 8 GB; benchmark lanjutan berjalan pada Colab T4.
- **RQ1 (Pengaruh):** Pengurangan waktu adaptasi (detik/%) dan perubahan akurasi EM vs Seleksi Lengkap.
- **RQ2 (Sensitivitas OFAT):** Pengaruh variasi $M (32 \rightarrow 64)$ dan $N_s (16 \rightarrow 32)$ terhadap rasio evaluasi, waktu, dan Peak VRAM.
- **RQ3 (Trade-Off):** Pertukaran biaya evaluasi, kesalahan eliminasi Top-8, dan akurasi EM vs *Successive Halving* & *Random Subset*.

### Slide 4: State-of-the-Art, Research Gap, & Novelty Matematis
- **Gap:** Belum ada penyaringan komposisi LoRA yang menahan eliminasi saat bukti sampel bising menggunakan batas kepercayaan selisih berpasangan pada contoh *support* yang sama.
- **Novelty (*Paired Confidence Bound*):** Pada pos $n \in \{4, 8, 16, 32\}$, hitung selisih berpasangan kandidat $i$ terhadap kandidat peringkat ke-8 ($b$): $d_{i,b,j} = L_{i,j} - L_{b,j}$.
- **Aturan Pangkas:** Eliminasi kandidat $i$ hanya jika $LCB_{\text{paired}}(i, b) = \bar{d}_{i,b} - t_{0,90, \, n-1} \cdot SE_d(i,b) > 0$.

### Slide 5: Metodologi, Desain Eksperimen, & Mitigasi Data Leakage
- **Desain:** Eksperimen Murni Berpasangan (*Paired Controlled Experiment*) & Benchmark Komparatif pada dataset `lukaemon/bbh`.
- **Kontrol Mutu & Anti-Leakage:** Partisi *disjoint* terkunci (32 *Support* vs 64 *Test*, irisan = 0), pengabaian token *padding* (`ignore_index = -100`), sinkronisasi waktu `torch.cuda.synchronize()`, dan optimasi CMA-ES (`nevergrad`) yang identik di semua metode.

### Slide 6: Analysis Plan & Status Hasil
- **Pilot terdahulu (RTX 5050; satu tugas, N=2):** Angka yang dilaporkan menunjukkan penghematan evaluasi/waktu dan H1 nominal $p=0,0346$, tetapi terlalu sedikit pasangan untuk klaim konfirmatori; H2/H3 belum signifikan.
- **Run yang direncanakan:** Jalankan notebook Colab pada T4 untuk empat tugas × lima seed, simpan CSV/checkpoint dan laporkan hasil T4 terpisah dari pilot RTX.
- **Kriteria pelaporan:** Nyatakan estimasi, interval kepercayaan, jumlah pasangan, GPU aktual, serta hipotesis yang gagal ditolak; jangan menyebut margin EM terpenuhi sebagai bukti non-inferioritas tanpa uji/CI yang mendukung.

### Slide 7: Kesimpulan Sementara & Kontribusi yang Diuji
1. **Pilot eksploratif:** Dua seed RTX 5050 memberi indikasi penghematan waktu, tetapi tidak cukup untuk klaim konfirmatori.
2. **Benchmark lanjutan:** Jalankan empat tugas × lima seed di Colab T4; laporkan efek, interval kepercayaan, hasil negatif, serta pemakaian aktual terhadap anggaran VRAM 8 GB.
3. **Pertanyaan terbuka:** Apakah pemilihan berdasarkan loss individual mengganggu komposisi? Pilot hanya memberi indikasi; mekanisme interferensi belum dibuktikan.

