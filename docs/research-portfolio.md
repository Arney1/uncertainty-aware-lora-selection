# Portofolio Praktikum Metodologi Penelitian (Lengkap: Modul 01 – Modul 14)

**Program Studi:** Sarjana Terapan (D4) Teknik Informatika  
**Jurusan:** Teknik Komputer dan Informatika, Politeknik Negeri Bandung  
**Kelas:** 3B-D4  
**Nama Penyusun:**  
- Arkan Ramadhan Nugraha (241524033)  
- Ihsan Fauzi (241524048)  

---

> **Pembaruan status (16 Desember 2026).** Eksperimen **v2 selesai dan dibekukan**
> (run `ed3b757ab0bd7b32`, Colab T4, 20 pasangan tugas-seed). Hasil terverifikasi:
> Full 109,22 dtk / strict EM 42,81%; Uncertainty Staged 114,22 dtk / 44,58%;
> Successive Halving 84,62 dtk / 43,44%; Random Subset 56,61 dtk / 41,56%.
> H1 (waktu) **tidak didukung** ($p=0{,}973$); H2 non-inferioritas **didukung**
> (Holm $p=0{,}00045$) tetapi superioritas tidak terbukti; H3 **didukung**
> (Holm $p=0{,}0066$) tetapi kriterianya konservatif. Optimasi CMA menghabiskan
> 50% evaluasi dan 52% waktu Full, sehingga v2 tidak mengurangi biaya total.
> Karena itu **v3 (BACS)** dirancang untuk menyerang biaya total seleksi +
> warm-start + optimasi; implementasinya selesai dan **run GPU masih tertunda**.
> Rincian: `docs/results-v2-analysis.md` dan `docs/v3-design.md`. Angka v1 dan
> pilot RTX 5050 di bawah tetap **eksploratif** dan tidak boleh dicampur dengan
> hasil v2/v3.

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

Kerugian yang hendak diukur adalah waktu evaluasi yang sebenarnya dapat dihindari dan penurunan kualitas akibat kandidat berguna terbuang. Besarnya kedua kerugian masih membutuhkan pengukuran ulang dengan implementasi v2 dan sampel tugas-seed yang memadai. Tidak ada klaim bahwa sistem pengguna telah terbukti lambat atau bahwa eliminasi dini selalu salah.

### C. Bukti Empiris Pendukung (Data/Statistik/Sitasi Laporan)

| Bentuk bukti | Sumber dan tahun | Temuan/data kuantitatif serta batas interpretasi |
| :--- | :--- | :--- |
| **Eksperimen adaptasi** | Transformer², ICLR 2025;<br>**Sun, Q., Cetin, E., & Tang, Y. (2025). *Transformer-Squared: Self-Adaptive LLMs*. ICLR 2025.**<br>[Paper Conference](https://proceedings.iclr.cc/paper_files/paper/2025/file/244da015b91e64f2d9362703fa2a902b-Paper-Conference.pdf) | Pada ARC-Challenge, skor Llama3-8B-Instruct 80,63; CEM 10-shot 82,61; CEM-light 82,08. CEM mengoptimasi koefisien campuran vektor ahli SVF; CEM-light memakai 3-shot dan 10 generasi (3% prompt, sekitar 11 menit), **bukan** penyaringan pustaka adapter kandidat atau eliminasi kandidat statis. Model juga mencakup Mistral-7B-Instruct-v0.3 dan Llama3-70B-Instruct; tugas latih GSM8K/MBPP-Pro/ARC-Easy dan tugas uji MATH/HumanEval/ARC-Challenge. Bukan bukti percepatan waktu 97%, dan bukan hasil GPU pengguna. |
| **Eksperimen ablation penyaringan kandidat** | LoraHub, COLM 2024;<br>**Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024). *LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition*. COLM 2024.**<br>[arXiv:2307.13269](https://arxiv.org/html/2307.13269v3) | Pipeline utama LoraHub memangkas ruang kandidat **secara acak** (Sec. 3.3). Pada eksperimen robustness Appendix E / Table 7, pre-filter berbasis loss (20 kandidat) menaikkan rerata skor BBH dari 34,7 menjadi 35,4, tetapi pada *Reasoning about Colored Objects* skor turun dari 40,0 menjadi 33,3. Angka ini adalah ablasi, bukan metode default; makalah tidak melaporkan benchmark waktu adaptasi terkontrol. Manfaat rerata tidak menjamin manfaat setiap tugas dan tidak membuktikan mekanisme ketidakpastian peringkat. |

---

## Lembar Kerja Modul 03: Matriks Keselarasan Masalah– RQ– Tujuan

| Komponen | Rumusan teks | Indikator ketercapaian |
| :--- | :--- | :--- |
| **Tujuan utama** | Mengembangkan dan mengevaluasi seleksi adapter bertahap berbasis ketidakpastian untuk mengurangi biaya adaptasi few-shot FLAN-T5-large dengan pelaporan penggunaan VRAM terhadap ambang 8 GiB dan kualitas komposisi yang dipertahankan. | Implementasi dapat direproduksi; biaya dan kualitas seluruh baseline terukur; hipotesis dinilai meskipun hasilnya negatif. |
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
   - **Query 3 (Perutean Adapter Berbasis Tugas):**  
     `("LoRA" OR "adapter*") AND ("routing" OR "task representation" OR "adapter retrieval") AND ("composition" OR "fusion")`

### B. Matriks Ekstraksi Literatur (10 Artikel Primer Bereputasi + 1 Preprint Terbaru 2026)

| Penulis & Thn | Tujuan Penelitian | Metode / Algoritma | Dataset / Evaluasi | Kelemahan / Gap |
| :--- | :--- | :--- | :--- | :--- |
| **Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024)**<br>*LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition*<br>COLM 2024<br>[arXiv:2307.13269](https://arxiv.org/abs/2307.13269) | Menggabungkan sejumlah adapter LoRA terlatih secara dinamis untuk adaptasi few-shot pada tugas baru tanpa pelatihan gradien penuh. | Komposisi linier parameter adapter LoRA menggunakan optimasi bebas gradien (CMA-ES via Nevergrad); pipeline utama memangkas ruang kandidat **secara acak** (Sec. 3.3), sedangkan pre-filter berbasis loss adalah eksperimen robustness Appendix E. | FLAN-T5-large, 5-shot, 27 split tugas BBH; metrik Exact Match (EM); efisiensi dilaporkan melalui token inferensi, memori ~5 GB, dan waktu <1 menit pada A100, bukan benchmark waktu adaptasi terkontrol. | Penyaringan berbasis loss memakai *point estimate* tanpa batas ketidakpastian; pada ablasi Table 7 rerata BBH naik 34,7 → 35,4, tetapi *Reasoning about Colored Objects* turun 40,0 → 33,3. Ini bukan metode default dan tidak membuktikan mekanisme ketidakpastian peringkat. |
| **Dhasade, A., Kermarrec, A.-M., Pavlovic, I., Petrescu, D., Pires, R., Randl, M., & de Vos, M. (2026)**<br>*Effective LoRA Adapter Routing using Task Representations* (LoRAuter)<br>arXiv:2601.21795v2, 29–30 Jan 2026 (preprint; belum tercantum venue peer-review)<br>[arXiv:2601.21795](https://arxiv.org/abs/2601.21795) | Merutekan kueri ke adapter LoRA dan mengomposisikan adapter relevan pada tingkat tugas, tanpa data latih adapter dan tanpa pelatihan router. | Representasi tugas dari rata-rata embedding kueri validasi; pasangan tugas–adapter ditentukan dengan mengevaluasi adapter pada set validasi (hingga 200 contoh/tugas), dapat memakai Successive Halving untuk mencari adapter terbaik; kueri dicocokkan ke top-$K$ tugas dengan cosine similarity, lalu adapter difusikan berbobot di **ruang keluaran** $h' = Wx + \sum_i w_i B_i A_i x$. | LLaMA-2-7B/13B; 48 tugas Flan-v2 (50 contoh test/tugas); 48 adapter terkurasi + lebih dari 1.500 adapter publik Hugging Face (teks utama: 1.567; caption Tabel 15: 1.615); baseline LoraHub, LoraRetriever, Arrow, SpectR; performa dinormalisasi terhadap oracle. | Memilih adapter terbaik per tugas memakai set validasi relatif besar (hingga 200 contoh), bukan anggaran *few-shot* 16–32 contoh; tidak menguji seleksi subset top-8 untuk komposisi CMA-ES pada FLAN-T5-large/BBH. SH dilaporkan >2× lebih hemat evaluasi daripada uniform selection untuk best-adapter search (100 run); fusi ruang keluaran yang dipakai penulis menegaskan keterbatasan komposisi ruang parameter pada studi ini. |
| **Sun, Q., Cetin, E., & Tang, Y. (2025)**<br>*Transformer-Squared: Self-Adaptive LLMs*<br>ICLR 2025<br>[Paper Conference](https://proceedings.iclr.cc/paper_files/paper/2025/file/244da015b91e64f2d9362703fa2a902b-Paper-Conference.pdf) | Mengembangkan adaptasi mandiri waktu-inferensi dengan menyesuaikan singular value (SVF) dan menggabungkan vektor ahli per lapisan. | Singular Value Fine-Tuning (SVF) + gerbang ahli; CEM mengoptimasi koefisien campuran vektor ahli. CEM-light memakai 3-shot dan 10 generasi (3% prompt, ~11 menit), **bukan** penyaringan pustaka adapter kandidat. | Llama3-8B-Instruct, Mistral-7B-Instruct-v0.3, Llama3-70B-Instruct; tugas latih GSM8K, MBPP-Pro, ARC-Easy; tugas uji MATH, HumanEval, ARC-Challenge (Llama3-8B: 80,63 → CEM 10-shot 82,61 → CEM-light 82,08). | Tidak ada pustaka 64 adapter atau eliminasi kandidat statis; risiko yang diteliti adalah biaya optimasi koefisien dan jumlah prompt/generasi, bukan kesalahan pruning kandidat. |
| **Zhao, Z., Gan, L., Wang, G., Zhou, W., Yang, H., Kuang, K., & Wu, F. (2024)**<br>*LoraRetriever: Input-Aware LoRA Retrieval and Composition for Mixed Tasks in the Wild*<br>Findings of ACL 2024, 4447–4462<br>[arXiv:2402.09997](https://arxiv.org/abs/2402.09997) | Mengambil dan menggabungkan adapter LoRA relevan secara dinamis berdasarkan kemiripan input untuk skenario tugas campuran. | Retriever berbasis sentence embedding (Instructor-xl) memilih top-k LoRA (k=3), lalu Selection/Mixture/Fusion; 48 LoRA dilatih pada subset **Flan-v2** (NLU & NLG, 10 klaster tugas). | Llama-2-7B dan 13B; metrik Rouge-1/2/L (Struct-to-Text), BLEU (Translation), dan Exact Match (NLU); tidak memakai benchmark Super-NI. | Kualitas seleksi bergantung pada kemiripan teks input dengan data latih retriever; tidak mengevaluasi loss pada contoh support tugas sasaran yang mengalami distribution shift. |
| **Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., Caccia, L., & Sordoni, A. (2024)**<br>*Towards Modular LLMs by Building and Reusing a Library of LoRAs*<br>ICML 2024, PMLR 235<br>[arXiv:2405.11157](https://arxiv.org/abs/2405.11157) | Membangun pustaka adapter LoRA modular dan merancang perutean tanpa pelatihan tambahan untuk tugas baru. | Model-Based Clustering (MBC) pada parameter adapter dan perutean zero-shot Arrow berbasis dekomposisi spektral (SVD) per lapisan; pustaka 256 tugas Flan-v2. | Phi-2 dan Mistral-7B; evaluasi zero-shot pada 10 tugas held-out termasuk BBH (mean accuracy); routing terawasi pada 12 tugas SNI (Rouge-L). | Perutean Arrow murni zero-shot berbasis keselarasan bobot spektral, belum memanfaatkan sinyal loss few-shot pada contoh support untuk menekan kesalahan pemilihan adapter. |
| **Wang, H., Ping, B., Wang, S., Han, X., Chen, Y., Liu, Z., & Sun, M. (2024)**<br>*LoRA-Flow: Dynamic LoRA Fusion for Large Language Models in Generative Tasks*<br>ACL 2024, 12871–12882<br>[arXiv:2402.11455](https://arxiv.org/abs/2402.11455) | Mengatasi kelemahan bobot komposisi statis tingkat-tugas dengan mengatur bobot fusi LoRA secara dinamis pada setiap lapisan dan langkah token. | Dynamic fusion gate ringan per lapisan dan langkah generasi yang dilatih memakai ~200 contoh berlabel; menggabungkan LoRA chat bahasa target dengan LoRA tugas berbahasa Inggris. | Llama-2-7b (utama) dan sebagian Llama-2-13b pada enam tugas matematika/kode Zh/Ru/Es; metrik akurasi MGSM dan pass@1 HumanEval multibahasa, **bukan** Rouge. | Mengasumsikan subset adapter relevan telah diketahui (pre-selected) dan membutuhkan ~200 contoh latih; tidak dapat diterapkan langsung pada rezim few-shot ketat (16–32 contoh) dengan 64 kandidat. |
| **Chronopoulou, A., Peters, M. E., Fraser, A., & Dodge, J. (2023)**<br>*AdapterSoup: Weight Averaging to Improve Generalization of Pretrained Language Models*<br>Findings of EACL 2023, 2054–2063<br>[arXiv:2302.07027](https://arxiv.org/abs/2302.07027) | Meningkatkan generalisasi lintas domain model bahasa melalui perataan bobot (weight averaging) sejumlah adapter domain. | Seleksi adapter via kemiripan kalimat (hingga 5 adapter) atau clustering teks validasi, lalu dirata-ratakan seragam di ruang bobot; memakai sedikit teks domain baru **tanpa label**. | GPT-2; 21 domain latih dan 10 domain evaluasi baru; metrik perplexity; uniform soup seluruh adapter justru lebih buruk karena interferensi negatif. | Perataan seragam tanpa optimasi koefisien dan tanpa sinyal loss berlabel pada support; tidak sepenuhnya zero-shot karena memakai teks domain baru yang tidak berlabel. |
| **Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023)**<br>*TIES-Merging: Resolving Interference When Merging Models*<br>NeurIPS 2023, vol. 36<br>[arXiv:2306.01708](https://arxiv.org/abs/2306.01708) | Menyelesaikan interferensi parameter (redundansi magnitudo dan konflik tanda/sign) ketika menggabungkan banyak modul model. | Tiga tahap penggabungan: Trim (pangkas parameter kecil), Elect Sign (konsensus tanda), dan Disjoint Merge. | T5-base dan T5-large pada **7 tugas NLP** (QASC, WikiQA, QuaRTz, PAWS, Story Cloze, Winogrande, WSC) serta ViT pada **8 tugas vision**; +3,6% pada T5-large (dengan validation set, full fine-tuning, dibanding baseline terkuat). | Berfokus pada resolusi interferensi bobot setelah modul ditetapkan, tidak menyediakan seleksi hemat komputasi dari pustaka puluhan kandidat. |
| **Ponti, E. M., Sordoni, A., Bengio, Y., & Reddy, S. (2023)**<br>*Combining Parameter-efficient Modules for Task-level Generalisation* (Polytropon)<br>EACL 2023, 687–702<br>[arXiv:2202.13914](https://arxiv.org/abs/2202.13914) | Mempelajari inventaris modul keahlian (LoRA) dan matriks alokasi penugasan modul secara terpadu dalam multi-task learning. | Relaksasi kontinu Gumbel-sigmoid atas matriks alokasi modular dengan prior Indian Buffet Process, dilatih end-to-end bersama adapter. | **BART Large** pada **CrossFit** (160 tugas NLP; 120 terlihat, 20 held-out evaluasi) dan **BabyAI** (8 level), dengan 7 metrik khusus tugas; bukan T5/FLAN-T5. | Membutuhkan pelatihan bersama/gradien saat adaptasi; kurang efisien untuk penyaringan pustaka adapter lepas secara cepat dan tidak menyediakan batas ketidakpastian. |
| **Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., et al. (2023)**<br>*Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them*<br>Findings of ACL 2023, 13003–13051<br>[arXiv:2210.09261](https://arxiv.org/abs/2210.09261) | Mengkurasi 23 tugas tersulit dari BIG-Bench (BIG-Bench Hard) dan mengevaluasi penalaran model bahasa multi-skala. | Evaluasi 3-shot answer-only vs Chain-of-Thought (CoT) pada PaLM (8B/62B/540B), InstructGPT, dan Codex; accuracy/EM dan rank classification. | 23 tugas (27 subtask) BIG-Bench Hard (BBH) dengan metrik Exact Match (EM); **FLAN-T5 tidak dievaluasi** dan tidak ada baseline FLAN-T5-large. | Menyediakan protokol tolok ukur baku, namun model diuji dalam bobot statis (prompting) tanpa komposisi adapter maupun analisis biaya seleksi kandidat. |
| **Jamieson, K., & Talwalkar, A. (2016)**<br>*Non-stochastic Best Arm Identification and Hyperparameter Optimization*<br>AISTATS 2016, PMLR 51, 240–248<br>[arXiv:1502.07943](https://arxiv.org/abs/1502.07943) | Memformulasikan identifikasi konfigurasi/kandidat terbaik pada anggaran komputasi terbatas melalui Successive Halving. | Mengadopsi dan menganalisis Successive Halving (awalnya diusulkan Karnin dkk., 2013) untuk setting non-stochastic: eliminasi separuh kandidat terburuk tiap ronde. | Eksperimen optimasi hiperparameter dan best-arm identification; metrik anggaran komputasi dan kualitas kandidat. | Aturan pemangkasan deterministik terhadap peringkat skor parsial tanpa batas ketidakpastian; baseline dalam penelitian ini adalah varian jadwal tetap 4→8→16→32, bukan SH kanonis berbasis anggaran. |

---

## Lembar Kerja Modul 05: Analisis Research Gap & Formulasi Kebaruan (Novelty)

### 1. Kelemahan Utama Metode Mutakhir Saat Ini
Metode komposisi adapter LoRA mutakhir menghadapi dilema antara biaya evaluasi kandidat dan ketepatan penyaringan pada rezim *few-shot*:
1. **Biaya Evaluasi Penuh:** Evaluasi penuh seluruh kandidat pada semua contoh *support* (misalnya 64 kandidat × 32 contoh *support* = 2.048 evaluasi kandidat-contoh sebelum komposisi) menuntut waktu komputasi yang tinggi; besarnya biaya aktual harus diukur pada perangkat target, bukan diasumsikan dari jumlah evaluasi saja.
2. **Risiko Pemangkasan Dini Tanpa Batas Ketidakpastian:** Penyaringan berbasis peringkat *loss* titik atau *successive halving* standar memangkas kandidat hanya berdasarkan rata-rata sampel kecil tanpa memperhitungkan lebar ketidakpastian estimasi. Sebagai bukti yang relevan, ablasi *LoraHub* (Appendix E/Table 7) melaporkan pre-filter berbasis loss menaikkan rerata BBH tipis (34,7 → 35,4), tetapi menurunkan *Reasoning about Colored Objects* (40,0 → 33,3); pipeline utama LoraHub sendiri memangkas kandidat secara acak. *Transformer²* memakai CEM-light untuk mengurangi jumlah prompt/generasi koefisien campuran SVF, bukan untuk menyaring pustaka adapter kandidat.
3. **Keterbatasan Metode Alternatif:** Perutean tanpa loss tugas berlabel (*LoraRetriever*, *AdapterSoup*, *Arrow*) tidak mengukur loss aktual kandidat pada contoh *support* sasaran; *AdapterSoup* memakai sedikit teks domain baru tanpa label. Metode fusi dinamis per-token (*LoRA-Flow*) membutuhkan sekitar 200 contoh berlabel yang melampaui ketersediaan data adaptasi *few-shot* (16–32 contoh). **LoRAuter** (Dhasade dkk., 2026, preprint) adalah pendekatan terbaru yang paling dekat: ia merutekan kueri melalui representasi tugas dan dapat memakai *Successive Halving* untuk mencari satu adapter terbaik per tugas pada set validasi hingga 200 contoh, lalu mengomposisikan top-$K$ adapter di ruang keluaran. Meskipun menunjukkan SH >2× lebih hemat evaluasi dan skalabilitas ke lebih dari 1.500 adapter, ia tidak mengevaluasi aturan eliminasi berbasis batas kepercayaan selisih berpasangan pada 16–32 contoh *support* untuk memilih subset top-8 yang akan dioptimasi CMA-ES pada FLAN-T5-large.

### 2. Jenis Research Gap yang Diangkat
- [x] **Methodological Gap**  
  Belum banyak evaluasi empiris terkontrol yang menerapkan aturan eliminasi bertahap pada komposisi LoRA *few-shot* menggunakan batas ketidakpastian selisih loss berpasangan per contoh support, dengan koreksi multiplisitas, dan hanya mengeliminasi kandidat ketika batas bawah selisih terhadap kandidat peringkat ke-$k$ ($k = 8$) melewati nol. LoRAuter (Dhasade dkk., 2026, preprint) memakai *Successive Halving* untuk pencarian satu adapter terbaik per tugas pada set validasi besar dan tidak menguji kriteria *paired LCB* untuk subset top-8. Klaim "belum ada" tidak dipakai sebagai klaim absolut; pendekatan ini diposisikan terhadap literatur racing/best-arm identification dan perutean adapter berbasis tugas.
- [x] **Empirical / Performance Gap**  
  Studi ini mengukur secara langsung pertukaran (*trade-off*) antara waktu adaptasi aktual, proporsi kesalahan eliminasi terhadap himpunan *top-8* referensi Seleksi Lengkap, dan akurasi strict EM hasil komposisi akhir pada 4 tugas BBH, dibandingkan *successive halving*, *subset* acak, dan seleksi lengkap, dengan pelaporan interval kepercayaan dan hasil negatif. LoRAuter melaporkan performa perutean pada 48 tugas Flan-v2/LLaMA-2 dan skala lebih dari 1.500 adapter, bukan perbandingan terkontrol kebijakan seleksi top-8 pada rezim *few-shot* FLAN-T5-large.
- [ ] Contextual
- [ ] Data

### 3. Pernyataan Kebaruan (Novelty) Usulan
Penelitian ini mengusulkan dan mengevaluasi secara ketat kebijakan **Seleksi Adapter LoRA Bertahap Berbasis Ketidakpastian (*Uncertainty-Aware Staged Adapter Selection*)** untuk komposisi model *few-shot* pada FLAN-T5-large, dengan dua kontribusi utama:
1. **Kontribusi Metodologis:** Merumuskan dan mengevaluasi kriteria eliminasi bertahap pada blok contoh *support* bertumbuh ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh) yang membandingkan rata-rata loss kandidat beserta batas bawah kepercayaan berpasangan (*paired lower confidence bound* pada contoh *support* yang sama) terhadap kandidat peringkat ke-8, dengan koreksi Bonferroni per tahap, sebelum optimasi bobot komposisi bebas gradien. Berbeda dari LoRAuter yang berfokus pada perutean tingkat tugas dan pemilihan satu adapter terbaik berbasis set validasi, studi ini mengisolasi tahap penyaringan subset untuk komposisi *few-shot*.
2. **Kontribusi Empiris:** Menyajikan evaluasi komparatif yang dapat direproduksi pada empat tugas *BIG-Bench Hard* (BBH) yang mengukur waktu adaptasi aktual (detik), rasio penghematan evaluasi, *peak* VRAM sebagai pengukuran terhadap ambang pelaporan 8 GiB, tingkat kesalahan eliminasi (proporsi kandidat *top-8* referensi yang terbuang), serta strict EM (utama) dan relaxed EM (sekunder) dibandingkan seleksi lengkap, *successive halving*, *subset* acak, model dasar tanpa adapter, single adapter terbaik, dan komposisi rata-rata seragam.

---

## Lembar Kerja Modul 06: Identifikasi Variabel, Konstruk, & Definisi Operasional

| Nama Variabel | Definisi Konseptual | Indikator / Metrik | Skala / Satuan | Alat Ukur / Script |
| :--- | :--- | :--- | :--- | :--- |
| **Var. Bebas 1:**<br>Kebijakan Seleksi Adapter | Mekanisme algoritmik untuk menyaring dan memilih subset $k = 8$ adapter dari pustaka $M$ kandidat sebelum optimasi bobot komposisi. | 4 kategori perlakuan: (1) Seleksi Lengkap, (2) Seleksi Berbasis Ketidakpastian (Usulan), (3) Successive Halving, (4) Subset Acak. | Nominal<br>(4 kategori) | Fungsi `select_full_evaluation()`, `select_uncertainty_staged()`, `select_successive_halving()`, dan `select_random_subset()` pada notebook v2. |
| **Var. Bebas 2:**<br>Jumlah Kandidat Awal ($M$) | Banyaknya adapter LoRA terlatih di pustaka awal yang menjadi ruang pencarian seleksi pada satu tugas (diuji pada RQ2). | Cacah kandidat adapter LoRA yang dimuat (variasi satu faktor pada satu waktu / OFAT: $M = 32$ dan $M = 64$). | Rasio<br>(32 & 64) | Konstanta `M_CANDIDATES_MAIN`, `ofat_configs`, dan manifest `candidate_repositories_v2.json` di Drive. |
| **Var. Bebas 3:**<br>Jumlah Support Set ($N_s$) | Banyaknya contoh input-target berlabel dari tugas sasaran untuk menilai kandidat dan mengoptimalkan komposisi (diuji pada RQ2). | Cacah sampel *support set* per tugas BBH (variasi satu faktor pada satu waktu / OFAT: $N_s = 16$ dan $N_s = 32$). | Rasio<br>(16 & 32) | Konstanta `N_SUPPORT_MAIN`, `ofat_configs`, fungsi `build_disjoint_test_fold_splits()`, dan `splits_v2.json`. |
| **Var. Terikat 1:**<br>Waktu Adaptasi Total | Durasi waktu nyata (*wall-clock time*) sejak seleksi kandidat dimulai, dilanjutkan optimasi bobot komposisi top-8, hingga model siap diuji. | Waktu eksekusi total (detik) dan persentase penghematan waktu relatif terhadap Seleksi Lengkap (%). | Rasio<br>(detik & %) | `time.perf_counter()` tersinkron `torch.cuda.synchronize()`. |
| **Var. Terikat 2:**<br>Akurasi Komposisi (EM) | Ketepatan jawaban generasi model komposisi LoRA pada *test set* yang terpisah dari data *support* dalam satu run. | Persentase contoh uji yang cocok setelah normalisasi strict EM (utama) dan relaxed EM (sekunder), serta selisih poin persentase; prediksi mentah per item disimpan. | Rasio<br>(% / poin) | Fungsi `strict_em_match()`, `relaxed_em_match()`, dan `generate_test_predictions_gpu()` pada notebook v2. |
| **Var. Terikat 3:**<br>Biaya & Rasio Evaluasi | Volume komputasi *forward-pass* selama tahap penyaringan kandidat sebelum optimasi bobot komposisi. | Jumlah total pasangan (kandidat, contoh support) yang dievaluasi ($C_{\text{eval}}$) dan rasionya terhadap biaya penuh $M \times N_s$ (2.048 eval); evaluasi optimizer dan generasi test dihitung terpisah. | Rasio<br>(cacah & %) | Penghitung internal `eval_counter` pada fungsi evaluasi loss. |
| **Var. Terikat 4:**<br>Kesalahan Eliminasi | Proporsi kandidat dalam *top-8* referensi (hasil Seleksi Lengkap, $S_{\text{full}}$) yang terbuang oleh metode seleksi cepat. | Proporsi ketidakcocokan top-8: $1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$ pada tugas dan seed yang sama. | Rasio<br>(proporsi 0–1, kelipatan 12,5%) | Fungsi audit `compute_elimination_error()` pada script log. |
| **Var. Terikat 5:**<br>Peak VRAM Usage | Alokasi memori GPU proses tertinggi selama seleksi dan optimasi komposisi (diukur terpisah per tahap). | `torch.cuda.max_memory_allocated()` (MB/GB) dan indikator apakah berada di bawah ambang pelaporan 8.192 MB; kapasitas fisik GPU dicatat terpisah dan ambang tidak di-enforce. | Rasio<br>(MB / GB) | `torch.cuda.max_memory_allocated()` setelah `reset_peak_memory_stats()` per tahap. |
| **Var. Kontrol 1:**<br>Base Model & Presisi | Arsitektur model bahasa utama dan presisi yang dijaga seragam di semua pengujian. | `google/flan-t5-large` (~780M parameter) dengan bobot dasar dibekukan (*frozen*) dan presisi tetap FP16; revision commit dicatat. | Nominal<br>(Konstan) | Pemuat HuggingFace `AutoModelForSeq2SeqLM` dengan revision terkunci. |
| **Var. Kontrol 2:**<br>Ukuran Komposisi & Optimizer | Banyaknya adapter yang digabungkan serta hiperparameter optimasi koefisien penggabungan. | $k = 8$ adapter terpilih; Nevergrad `ng.optimizers.CMA` (CMA-ES eksplisit), anggaran 64 evaluasi objek, batas bobot $[-1.5, 1.5]$, dan regularisasi $L_1$ ternormalisasi $0.05 \times \mathrm{mean}(|w|)$ pada seluruh $N_s$ contoh support. | Rasio<br>($k = 8$ konstan) | Fungsi `optimize_composition_cma_gpu()` dan konstanta notebook v2. |
| **Var. Kontrol 3:**<br>Hardware, Data, & Seed | Spesifikasi mesin eksekusi, pembagian data support-test pada 4 tugas BBH, serta benih bilangan acak. | Satu GPU Google Colab T4 yang sama; ambang pelaporan VRAM 8.192 MB (tidak di-enforce, T4 fisik ~14,56 GiB); 4 tugas BBH dan 5 seed terkunci (`{42, 100, 2025, 777, 999}`); test fold 48 item per seed saling lepas lintas seed (240 item unik/tugas). | Nominal<br>(Konstan) | Fungsi `set_all_seeds()`, `build_disjoint_test_fold_splits()`, manifest kandidat, `run_signature`, log runtime/GPU. |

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
   - **Seleksi Adapter Bertahap Berbasis Ketidakpastian (*Uncertainty-Aware Staged Selection*):** Mengevaluasi kandidat secara bertahap pada jadwal contoh support yang sama ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh). Pada setiap tahap, kandidat diurutkan berdasarkan rata-rata loss kumulatif; kandidat peringkat ke-8 menjadi benchmark $b$. Untuk kandidat di luar top-8 dihitung selisih loss berpasangan $d_{i,b,j} = L_{i,j} - L_{b,j}$ dan $LCB_{\text{paired}}(i,b) = \bar d_{i,b} - t_{1-\alpha_{\text{stage}}, n-1} SE_d(i,b)$, dengan koreksi Bonferroni per tahap $\alpha_{\text{stage}} = 0{,}10 / m$ untuk $m$ perbandingan. Kandidat dieliminasi hanya bila $LCB_{\text{paired}} > 0$; top-8 sementara selalu dipertahankan. Setelah tahap seleksi, optimasi bobot komposisi identik dijalankan pada seluruh $N_s$ support.
3. **Rancangan Variasi Faktor (RQ1, RQ2, RQ3):**
   - **Konfigurasi Utama (RQ1 & RQ3):** $M = 64$ kandidat, $k = 8$ adapter terpilih, $N_s = 32$ contoh support, $N_{\text{test}} = 48$ contoh test per seed pada 4 tugas BBH × 5 random seed (20 pengamatan berpasangan per metode); test fold 5 seed saling lepas (240 item unik per tugas).
   - **Perubahan Satu Faktor pada Satu Waktu / OFAT (RQ2):** (i) Variasi jumlah kandidat $M = 32$ vs $M = 64$ pada $N_s = 32$ tetap; (ii) Variasi jumlah support $N_s = 16$ vs $N_s = 32$ pada $M = 64$ tetap. OFAT dijalankan pada 1 tugas × 2 seed pertama sebagai studi kasus **eksploratif**, bukan inferensi konfirmatori.

### B. Formulasi Hipotesis Statistik (Taraf Signifikansi $\alpha = 0,05$)
Pengujian dilakukan secara berpasangan pada `(task, seed)` yang sama. Analisis v2 tidak memilih uji berdasarkan Shapiro-Wilk; estimasi efek dilaporkan bersama *task-cluster bootstrap* 95% CI (dan 90% CI untuk batas bawah non-inferioritas), *sign-flip randomization test* pada 20 selisih berpasangan dan rata-rata 4 tugas, koreksi Holm untuk tiga uji primer ($\alpha = 0{,}05$), ringkasan per tugas, serta uji McNemar eksak item-level untuk strict EM sebagai analisis sekunder:

1. **Hipotesis Efisiensi Waktu Adaptasi (Terkait RQ1 & RQ2):**
   - $H_{0,1}$ (Hipotesis Nol): $\mu(T_{\text{usulan}}) \ge \mu(T_{\text{lengkap}})$ — Tidak terdapat pengurangan waktu adaptasi total yang signifikan secara statistik antara metode seleksi bertahap berbasis ketidakpastian dibandingkan seleksi lengkap.
   - $H_{1,1}$ (Hipotesis Alternatif): $\mu(T_{\text{usulan}}) < \mu(T_{\text{lengkap}})$ — Metode seleksi bertahap berbasis ketidakpastian mengurangi waktu adaptasi total secara signifikan dibandingkan seleksi lengkap pada $\alpha = 0,05$.
2. **Hipotesis Pemeliharaan Akurasi Komposisi (Terkait RQ1):**
   - $H_{0,2}$ (Hipotesis Nol): $\mu(EM_{\text{usulan}} - EM_{\text{lengkap}}) \le -\delta$ (margin non-inferioritas $\delta = 5,0$ poin persentase, sekitar 2,4 item dari 48) — Metode usulan menyebabkan penurunan akurasi *strict Exact Match* yang melebihi batas toleransi dibandingkan seleksi lengkap.
   - $H_{1,2}$ (Hipotesis Alternatif): $\mu(EM_{\text{usulan}} - EM_{\text{lengkap}}) > -\delta$ — Metode usulan mempertahankan akurasi *strict Exact Match* komposisi di dalam batas toleransi terhadap seleksi lengkap pada $\alpha = 0,05$; keputusan juga mensyaratkan batas bawah 90% cluster bootstrap selisih mentah berada di atas $-\delta$.
3. **Hipotesis Ketepatan Seleksi terhadap Successive Halving (Terkait RQ3):**
   - $H_{0,3}$ (Hipotesis Nol): $\mu(Err_{\text{usulan}}) \ge \mu(Err_{\text{SH}})$ — Tidak terdapat penurunan tingkat kesalahan eliminasi (proporsi kandidat top-8 referensi yang terbuang) yang signifikan antara metode berbasis ketidakpastian dibandingkan successive halving.
   - $H_{1,3}$ (Hipotesis Alternatif): $\mu(Err_{\text{usulan}}) < \mu(Err_{\text{SH}})$ — Metode berbasis ketidakpastian menghasilkan tingkat kesalahan eliminasi yang lebih rendah secara signifikan dibandingkan successive halving pada $\alpha = 0,05$ (setelah koreksi Holm untuk tiga uji primer).

> *Catatan Objektivitas:* Sesuai komitmen Modul 01–03, apabila pengujian menunjukkan $H_0$ gagal ditolak (hasil negatif), seluruh data waktu aktual, rasio evaluasi, kesalahan eliminasi, dan akurasi tetap dilaporkan apa adanya.

### C. Diagram Alur Desain Eksperimen (Tahapan Alur Proses Penelitian)

```mermaid
flowchart TD
    subgraph S1["Tahap 1: Persiapan & Partisi Data Terkunci"]
        A1["Base Model FLAN-T5-large (Frozen, FP16, ambang pelaporan VRAM 8 GiB)"] --> A3["Partisi per Seed: Support Set (Ns=32/16) & Test Fold 48 item saling lepas lintas seed"]
        A2["Pustaka M Adapter LoRA (M=64 / M=32)"] --> A3
    end

    subgraph S2["Tahap 2: Eksekusi 4 Kebijakan Seleksi (k=8)"]
        A3 --> B1["Baseline 1: Seleksi Lengkap (M x Ns = 2048 eval) => Himpunan S_full"]
        A3 --> B2["Baseline 2: Successive Halving (Pangkas 50% terburuk tiap ronde)"]
        A3 --> B3["Baseline 3: Subset Acak (Pilih 8 adapter acak, 0 eval)"]
        A3 --> B4["Metode Usulan: Seleksi Bertahap Berbasis Ketidakpastian (Paired Bound)"]
    end

    subgraph S3["Tahap 3: Optimasi Bobot Komposisi LoRA"]
        B1 --> C1["Optimasi Bebas-Gradien CMA-ES (Nevergrad CMA, 64 eval) pada seluruh Ns Support => Bobot w*"]
        B2 --> C1
        B3 --> C1
        B4 --> C1
    end

    subgraph S4["Tahap 4: Evaluasi Test Set & Audit Eliminasi"]
        C1 --> D1["Evaluasi Strict EM (utama) & Relaxed EM (sekunder) pada Test Fold Terkunci + simpan prediksi mentah"]
        C1 --> D2["Hitung Kesalahan Eliminasi vs S_full: 1 - (Jumlah Irisan S_metode & S_full / 8)"]
        C1 --> D3["Rekam Waktu Total (detik), Rasio Evaluasi, & Peak VRAM"]
    end

    subgraph S5["Tahap 5: Analisis Statistik & Uji Hipotesis"]
        D1 --> E1["Uji H0_1, H0_2, H0_3: cluster bootstrap, sign-flip randomization, Holm (alpha=0.05), McNemar sekunder"]
        D2 --> E1
        D3 --> E1
        E1 --> E2["Analisis Sensitivitas OFAT (RQ2) & Pemetaan Kurva Trade-Off (RQ3)"]
    end
```

| Tahap Eksperimen | Prosedur & Skenario Perlakuan Komputasional | Luaran / Parameter Terukur |
| :--- | :--- | :--- |
| **Tahap 1:**<br>Persiapan & Partisi Data | 1. Muat base model FLAN-T5-large (bobot *frozen*, presisi FP16) dengan revision commit terkunci.<br>2. Siapkan pustaka $M$ adapter LoRA (sampel acak deterministik; $M = 64$ utama; $M = 32$ untuk RQ2) dengan revision dan checksum.<br>3. Kunci partisi: test fold 48 item per seed saling lepas lintas seed (240 item unik/tugas); support $N_s = 32$ (atau 16 untuk OFAT) diambil dari item di luar test fold seed itu dan diverifikasi disjoint dalam run. | Manifest split (`splits_v2.json`), manifest kandidat, checksum, state GPU bersih, seed terinisialisasi, `run_signature`. |
| **Tahap 2:**<br>Eksekusi 4 Kebijakan Seleksi ($k = 8$) | Jalankan 4 skenario seleksi pada pasangan (Tugas, Seed) yang identik:<br>• Baseline 1 (Seleksi Lengkap): Evaluasi penuh $M \times N_s$ (2.048 eval) $\rightarrow$ himpunan referensi $S_{\text{full}}$.<br>• Baseline 2 (Successive Halving): Evaluasi bertahap $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh; pangkas 50% terburuk tiap ronde secara deterministik.<br>• Baseline 3 (Subset Acak): Ambil $k = 8$ adapter acak tanpa evaluasi loss (0 eval penyaringan), RNG bergantung `(task, seed)`.<br>• Skenario Usulan: Evaluasi bertahap $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh; hitung *paired lower confidence bound* selisih loss terhadap kandidat peringkat ke-8 dengan koreksi Bonferroni per tahap; pertahankan top-8 sementara dan eliminasi hanya bila $LCB > 0$. | Subset 8 adapter terpilih ($S_{\text{metode}}$), biaya evaluasi penyaringan ($C_{\text{eval}}$), diagnosis tahap, detik seleksi, peak VRAM seleksi. |
| **Tahap 3:**<br>Optimasi Bobot Komposisi LoRA | 1. Ambil $k = 8$ adapter terpilih dari masing-masing kebijakan seleksi.<br>2. Jalankan Nevergrad `ng.optimizers.CMA` (CMA-ES eksplisit) pada **seluruh** $N_s$ contoh support, anggaran 64 evaluasi objek, batas $[-1.5, 1.5]$, objektif $\mathrm{mean\ CE} + 0.05 \times \mathrm{mean}(|w|)$; simpan jejak optimasi.<br>3. Terapkan bobot linier pada parameter LoRA FLAN-T5-large; hitung baseline komposisi rata-rata seragam, model dasar (bobot nol), dan single adapter terbaik Full. | Bobot komposisi $w^*$, jejak optimasi, waktu seleksi/optimasi/test terpisah, total waktu adaptasi, peak VRAM optimasi. |
| **Tahap 4:**<br>Evaluasi Test Set & Audit Eliminasi | 1. Evaluasi greedy model gabungan pada test fold terkunci (tidak diakses selama seleksi dan optimasi); simpan prediksi mentah dan status benar/salah per item.<br>2. Hitung strict EM (utama) dan relaxed EM (sekunder).<br>3. Bandingkan anggota $S_{\text{metode}}$ terhadap $S_{\text{full}}$ untuk menghitung kesalahan eliminasi: $1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$. | Strict/relaxed EM (%), selisih EM (poin), prediksi mentah, dan tingkat kesalahan eliminasi. |
| **Tahap 5:**<br>Analisis Statistik & Uji Hipotesis | 1. Uji RQ1: efek berpasangan waktu dan selisih strict EM metode usulan vs Seleksi Lengkap dengan *task-cluster bootstrap* CI, *sign-flip randomization test*, koreksi Holm untuk 3 uji primer, dan uji non-inferioritas margin $\delta = 5,0$ poin.<br>2. Uji RQ2: analisis sensitivitas OFAT eksploratif ($M$: 32 vs 64; $N_s$: 16 vs 32) pada 1 tugas × 2 seed terhadap rasio evaluasi, waktu, dan peak VRAM.<br>3. Uji RQ3: petakan kurva pertukaran Biaya Evaluasi vs Kesalahan Eliminasi vs Akurasi EM terhadap SH dan Subset Acak, plus McNemar item-level sekunder. | Keputusan uji $H_{0,1}, H_{0,2}, H_{0,3}$ (Holm, $\alpha = 0,05$), ringkasan per tugas, tabel komparasi, CIs, dan grafik trade-off. |

---

## Lembar Kerja Modul 08: Populasi, Protokol Sampling, & Partisi Dataset

| Atribut Dataset | Spesifikasi Penelitian (Berbasis Data Eksperimen Aktual) |
| :--- | :--- |
| **Sumber / Repositori Data** | 1. **Dataset Benchmark Tugas:** `lukaemon/bbh` (*BIG-Bench Hard*, Suzgun dkk., 2023) dari Hugging Face Hub (4 sub-tugas: `reasoning_about_colored_objects`, `boolean_expressions`, `date_understanding`, `logical_deduction_five_objects`), dengan revision commit dan fingerprint dicatat.<br>2. **Pustaka Kandidat Adapter:** Organisasi `lorahub` di Hugging Face Hub; v2 mengambil **sampel acak deterministik** $M = 64$ adapter dari seluruh repositori `lorahub/flan_t5_large-*` yang tersedia menggunakan `ADAPTER_SAMPLING_SEED` (manifest mencatat jumlah tersedia, daftar terpilih, revision, dan checksum), bukan 64 pertama menurut urutan alfabet. |
| **Total Jumlah Sampel** | • **Populasi Tugas BBH:** masing-masing 4 tugas memiliki 250 sampel soal.<br>• **Sampel Aktif per Seed:** 80 sampel per tugas per seed (`32` support + `48` test fold terkunci) yang saling lepas dalam run.<br>• **Test Lintas 5 Seed:** 5 × 48 = 240 item unik per tugas (dari 250); support lintas seed dapat beririsan dengan test fold seed lain dan tidak diklaim independen.<br>• **Populasi Kandidat Adapter:** $M = 64$ adapter LoRA (`r = 16`, `lora_alpha = 32`, `target_modules = ["q", "v"]`, ukuran ~18,1 MB/adapter). |
| **Kriteria Inklusi & Eksklusi** | • **Inklusi Adapter:** Berkas `adapter_config.json` dan `adapter_model.bin` valid untuk arsitektur `google/flan-t5-large` (`SEQ_2_SEQ_LM`); kandidat dipilih dengan sampel acak deterministik dari hasil filter `lorahub/flan_t5_large-*`; jumlah tersedia dan revision dicatat di manifest.<br>• **Inklusi Data Soal:** Semua sampel dengan pasangan `input` dan `target` utuh diikutsertakan; item di luar kuota support/test suatu run tidak dihapus dari populasi, hanya tidak dipakai pada run tersebut. |
| **Rasio Pembagian Data** | **Skema Adaptasi Few-Shot per Run (80 Sampel Aktif dari 250 per Tugas):**<br>• **Support Set ($\mathcal{D}_{\text{sup}}$):** 32 sampel (40% dari sampel aktif) — dipilih dari item di luar test fold seed tersebut; dipakai untuk evaluasi seleksi bertahap ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$) dan **seluruh** $N_s$ dipakai untuk optimasi bobot komposisi CMA-ES.<br>• **Validation Set:** 0% (rezim *few-shot*; tidak ada split validasi terpisah).<br>• **Testing Set ($\mathcal{D}_{\text{test}}$):** 48 sampel (60% dari sampel aktif) per seed — test fold 5 seed saling lepas (240 item unik/tugas) dan dikunci untuk evaluasi akhir strict EM (utama) serta relaxed EM (sekunder). |
| **Penanganan Data Imbalance** | Tidak menggunakan sintesis sampel buatan (seperti SMOTE) karena data berupa teks pertanyaan-jawaban diskrit. Potensi bias urutan sampel dan distribusi kelas opsi jawaban dikendalikan melalui **pengacakan berbenih terkunci (*seeded random shuffling*)** lintas *random seed* (`42, 100, 2025, 777, 999`) dengan evaluasi berpasangan (*paired evaluation*) pada partisi yang identik untuk seluruh metode. |

---

## Lembar Kerja Modul 09: Penjaminan Kualitas Data, Validitas, & Mitigasi Leakage

- [x] **Pencegahan Data Leakage:**  
  Dalam setiap run `(task, seed)`, *Support Set* ($\mathcal{D}_{\text{sup}}$, 32 sampel) dan *Test Fold* ($\mathcal{D}_{\text{test}}$, 48 sampel) dipisahkan sebelum seleksi dan diverifikasi dengan `assert len(sup_ids.intersection(test_ids)) == 0`. Seluruh perhitungan loss, $SE$, $LCB_{\text{paired}}$, dan optimasi CMA-ES hanya mengakses $\mathcal{D}_{\text{sup}}$; $\mathcal{D}_{\text{test}}$ diakses setelah bobot $w^*$ dikunci melalui `generate_test_predictions_gpu()`. **Catatan keterbatasan:** karena hanya ada 250 item per tugas, test fold 5 seed dibuat saling lepas (240 item unik) tetapi support set lintas seed dapat beririsan dengan test fold seed lain; ini bukan leakage dalam run, tetapi membatasi klaim independensi antar-seed.

- [x] **Group Splitting / Isolasi Sampel Berpasangan:**  
  Setiap sampel soal diberikan identitas unik (`{task_name}_{idx}`). Pada setiap pasangan `(task, seed)`, keempat kebijakan seleksi menerima indeks sampel $\mathcal{D}_{\text{sup}}$ dan $\mathcal{D}_{\text{test}}$ yang 100% identik, sehingga perbandingan antar-metode berpasangan pada soal yang sama. *Random Subset* memakai RNG deterministik yang bergantung pada `(task, seed)`, bukan satu undian yang sama untuk semua tugas pada seed yang sama.

- [x] **Penanganan Missing Values & Normalisasi Token:**  
  Seluruh sampel `lukaemon/bbh` telah diperiksa tidak memiliki nilai kosong (*null/missing*). Pada saat tokenisasi target menggunakan `AutoTokenizer` (`google/flan-t5-large`), token *padding* (`pad_token_id = 0`) diubah menjadi label `-100` (`labels[labels == tokenizer.pad_token_id] = -100`) dan dihitung menggunakan `nn.CrossEntropyLoss(ignore_index=-100, reduction="none")`. Langkah ini mencegah token *padding* mengaburkan nilai *cross-entropy loss* per contoh.

- [x] **Uji Reliabilitas Instrumen & Kalibrasi Alat Ukur Komputasional:**  
  1. **Kalibrasi Waktu Eksekusi:** Pengukuran *wall-clock time* memakai `time.perf_counter()` yang didahului dan diakhiri `torch.cuda.synchronize()`; notebook melakukan warm-up GPU sekali dan memisahkan `selection_time_sec`, `opt_time_sec`, `test_generation_time_sec`, serta `total_adapt_time_sec` (seleksi + optimasi, tanpa generasi test).  
  2. **Kalibrasi Memori GPU:** Peak VRAM seleksi dan optimasi direset dan diukur terpisah dengan `torch.cuda.reset_peak_memory_stats()` dan `torch.cuda.max_memory_allocated()`; angka dilaporkan terhadap ambang 8.192 MB, bukan sebagai kapasitas fisik GPU.  
  3. **Konsistensi Presisi:** Bobot model dasar dan 64 adapter LoRA memakai `torch.float16`, `requires_grad = False`, dan mode evaluasi `PEFT_MODEL.eval()`; hasil dibandingkan dengan baseline model dasar, single adapter terbaik, dan komposisi rata-rata seragam.

---

## Lembar Kerja Modul 10: Matriks Rencana Analisis Data (*Analysis Plan*)

| Pertanyaan Riset | Data Diperlukan | Metode / Algoritma Analisis | Output / Metrik Evaluasi |
| :--- | :--- | :--- | :--- |
| **RQ1 (Pengaruh Efisiensi & Akurasi):**<br>Pengurangan waktu adaptasi total dan perubahan akurasi *strict Exact Match* metode usulan vs Seleksi Lengkap pada $M=64, k=8, N_s=32$. | • Log durasi seleksi, optimasi CMA-ES, dan generasi test (detik).<br>• Log jumlah evaluasi forward-pass seleksi ($C_{\text{eval}}$) dan evaluasi optimizer terpisah.<br>• Prediksi mentah dan status benar/salah per item pada $\mathcal{D}_{\text{test}}$ ($N_{\text{test}}=48$ per seed). | • Selisih berpasangan pada 20 pasangan `(task, seed)`, mean/median/SD dan ringkasan per tugas.<br>• *Task-cluster bootstrap* 95% CI (10.000 resampling klaster tugas) dan 90% CI untuk batas bawah non-inferioritas.<br>• *Sign-flip randomization test* (20.000 Monte Carlo untuk $n>16$; eksak untuk 4 rata-rata tugas) dan koreksi Holm untuk 3 uji primer.<br>• Non-inferioritas strict EM dengan margin $\delta = 5,0$ poin persentase dan pelaporan selisih mentah (bukan selisih tergeser).<br>• McNemar eksak item-level sebagai analisis sekunder. | • Waktu Adaptasi Total (detik) & penghematan (%).<br>• Strict EM (utama) & relaxed EM (sekunder) serta $\Delta\text{EM}$ (poin).<br>• Nilai $p$ mentah, $p$ Holm, 95%/90% CI, dan estimasi efek.<br>• Grafik batang komparasi waktu dan strict EM dengan CI. |
| **RQ2 (Sensitivitas & Efisiensi OFAT):**<br>Pengaruh variasi jumlah kandidat ($M: 32 \rightarrow 64$) dan jumlah support ($N_s: 16 \rightarrow 32$) terhadap penghematan evaluasi, waktu, dan memori GPU. | • Log $C_{\text{eval}}$ dan waktu adaptasi pada 3 kondisi OFAT: $(M=32, N_s=32)$, $(M=64, N_s=16)$, dan $(M=64, N_s=32)$ untuk 1 tugas × 2 seed pertama.<br>• Log peak VRAM seleksi dan optimasi. | • Eksperimen *One-Factor-At-A-Time* (OFAT) eksploratif dengan menjaga faktor lain konstan; tidak diuji sebagai konfirmatori.<br>• Analisis rasio evaluasi $C_{\text{eval}} / (M \times N_s)$ dan persentase penghematan waktu relatif terhadap Seleksi Lengkap di tiap kondisi.<br>• Pelaporan peak VRAM terhadap ambang 8.192 MB (bukan enforcement). | • Rasio Evaluasi (%).<br>• Detik adaptasi & persentase penghematan waktu per kondisi OFAT.<br>• *Peak VRAM* (MB/GB) dan status ambang pelaporan.<br>• Tabel perbandingan sensitivitas OFAT yang dilabeli eksploratif. |
| **RQ3 (Trade-off Biaya, Kesalahan Eliminasi, & Akurasi):**<br>Pertukaran biaya evaluasi, kesalahan eliminasi Top-8, dan akurasi EM metode usulan vs *Successive Halving* & *Random Subset*. | • Himpunan 8 adapter terpilih dari tiap metode ($S_{\text{metode}}$) dan referensi Seleksi Lengkap ($S_{\text{full}}$).<br>• Nilai $C_{\text{eval}}$, skor strict/relaxed EM, dan prediksi mentah tiap metode. | • Audit himpunan terpilih menggunakan $\text{Err} = 1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$; dilaporkan sebagai kesesuaian dengan Top-8 Full (bukan oracle komposisi).<br>• Uji berpasangan dengan *cluster bootstrap* CI dan *sign-flip randomization test* untuk $\text{Err}_{\text{usulan}}$ vs $\text{Err}_{\text{SH}}$; koreksi Holm pada keluarga uji primer.<br>• Perbandingan sekunder semua pasangan kebijakan × metrik, plus McNemar item-level untuk strict EM.<br>• Pemetaan diagram pencar antara $C_{\text{eval}}$, $\text{Err}$, dan strict/relaxed EM. | • Proporsi kesalahan eliminasi (skala $0,000 - 1,000$, kelipatan $0,125$).<br>• Estimasi efek, CI, $p$ mentah dan $p$ Holm untuk $H_{0,3}$.<br>• Kurva *trade-off* biaya–kesalahan eliminasi–akurasi, dengan catatan keterbatasan 4 tugas. |

---

## Lembar Kerja Modul 11: Etika Penelitian, Anonimisasi Data, & Reproducibility

1. **Berkas Eksperimen & Artefak Kode (*Reproducible Package*):**  
   - **Notebook Colab:** `notebooks/colab_experiment.ipynb` versi v2 (pipa seleksi, optimasi Nevergrad `CMA`, evaluasi strict/relaxed EM, analisis klaster, checkpoint dan ekspor artefak).  
   - **Dependensi:** `requirements-colab.txt`; versi Python/PyTorch, GPU aktual, `RUN_VERSION`, commit git (jika tersedia), revision model/dataset/adapter, dan checksum direkam pada `summary_v2.json`/`run_config.json` setiap run. Artefak lama v1 (`result.zip`) tidak dicampur dengan folder `results_v2`.

2. **Spesifikasi Lingkungan Eksekusi:**  
   - **Pilot terdahulu:** Windows 11, Python 3.11.9, NVIDIA GeForce RTX 5050 Laptop GPU; hasil ini adalah pilot eksploratif yang dilaporkan terpisah dan tidak dipool dengan T4.  
   - **Run v2 (selesai) dan run v3 (tertunda):** Google Colab T4 GPU. RAM sistem Colab dan VRAM GPU adalah sumber daya terpisah; notebook mencatat GPU dan kapasitas VRAM aktual. T4 memiliki VRAM sekitar 14,56 GiB, sehingga ambang 8.192 MB adalah batas pelaporan penggunaan terukur, **bukan** kapasitas fisik atau batas yang di-enforce.  
   - **Penguncian determinisme (*Random Seed*):** `set_all_seeds()` mengunci `random.seed`, `np.random.seed`, `torch.manual_seed`, dan `torch.cuda.manual_seed_all` pada daftar `{42, 100, 2025, 777, 999}`; split test fold dan support memakai seed SHA-256 deterministik; `run_signature` menolak checkpoint dengan konfigurasi/GPU berbeda.

3. **Protokol Anonimisasi, Privasi Data, & Kepatuhan Lisensi:**  
   - **Privasi & PII (*Personally Identifiable Information*):** Penelitian ini menggunakan dataset tolok ukur penalaran logika publik (*BIG-Bench Hard*) dan bobot model bahasa terbuka; tidak ada pengumpulan data subjek manusia. Tetap perlu memeriksa apakah contoh benchmark mengandung teks sensitif sebelum publikasi.  
   - **Kepatuhan Lisensi Terbuka:** `google/flan-t5-large` mencantumkan metadata lisensi `apache-2.0` pada Hugging Face. Repositori adapter `lorahub/flan_t5_large-*` dan dataset `lukaemon/bbh` **tidak mencantumkan lisensi yang jelas** pada metadata/kartu Hugging Face saat audit (15 Des 2026); keduanya dipakai untuk penelitian dengan sitasi penuh, tidak didistribusikan ulang dalam repository, dan status lisensi harus diverifikasi ulang sebelum publikasi. Jangan mengklaim kepatuhan menyeluruh Apache-2.0/MIT untuk seluruh komponen.  
   - **Integritas Ilmiah (*Anti-Manipulasi & Pelaporan Hasil Negatif*):** Seluruh metrik waktu, penggunaan VRAM, tingkat kesalahan eliminasi, skor strict/relaxed EM, prediksi mentah, jejak optimasi, dan bobot dilaporkan dari keluaran eksperimen tanpa fabrikasi data maupun penghapusan hasil negatif (*null/negative findings*); hasil v1 yang cacat tidak dicampur dengan hasil v2.

---

## Lembar Kerja Modul 12: Integrasi Final Research Canvas (22 Komponen) & Log Peer-Review

### A. Dokumen Final Research Canvas 1 Halaman (22 Komponen)

| No & Komponen | Isi Ringkas Berbasis Bukti & Data Eksperimen | No & Komponen | Isi Ringkas Berbasis Bukti & Data Eksperimen |
| :--- | :--- | :--- | :--- |
| **1. Topik & Bidang Riset** | *Natural Language Processing* (NLP) — Seleksi adapter LoRA untuk komposisi model bahasa pada adaptasi *few-shot*. | **12. Hipotesis Statistik ($\alpha=0,05$)** | • $H_{1,1}: \mu(T_{\text{usulan}}) < \mu(T_{\text{lengkap}})$<br>• $H_{1,2}: \mu(\text{EM}_{\text{usulan}} - \text{EM}_{\text{lengkap}}) > -5,0\%$<br>• $H_{1,3}: \mu(\text{Err}_{\text{usulan}}) < \mu(\text{Err}_{\text{SH}})$<br>• Tiga uji primer dikoreksi Holm; H2 juga mensyaratkan batas bawah 90% cluster bootstrap di atas $-\delta$. |
| **2. Masalah Penelitian** | Seleksi lengkap $M=64$ adapter pada $N_s=32$ contoh menuntut 2.048 evaluasi (biaya aktual harus diukur, bukan diasumsikan), sedangkan pemangkasan deterministik berisiko membuang kandidat berguna akibat *noise* sampel kecil. | **13. Desain Penelitian** | Eksperimen Komputasional Terkontrol Berpasangan (*True Experiment*) & *Benchmark Komparatif* pada perangkat keras dan partisi data identik dalam setiap run. |
| **3. Bukti Masalah Empiris** | • *LoraHub* (COLM 2024): pipeline utama memangkas kandidat acak; ablasi pre-filter berbasis loss menurunkan *Reasoning about Colored Objects* dari 40,0% ke 33,3%.<br>• *Transformer²* (ICLR 2025): CEM-light mengurangi jumlah prompt/generasi (~3% prompt, ~11 menit), bukan seleksi pustaka adapter kandidat.<br>• *LoRAuter* (preprint 2026): SH >2× lebih hemat evaluasi daripada uniform selection untuk mencari adapter terbaik per tugas pada 48 tugas Flan-v2/LLaMA-2 dan skala >1.500 adapter; belum menguji seleksi subset top-8 *few-shot*. | **14. Populasi & Dataset** | • Dataset `lukaemon/bbh`: v2 memakai 4 tugas (`reasoning_about_colored_objects`, `boolean_expressions`, `date_understanding`, `logical_deduction_five_objects`) × 5 seed, $N_s=32$, $N_{\text{test}}=48$ (240 item unik/tugas). v3 memakai 6 tugas × 6 seed, $N_{\text{test}}=40$ (240 item unik/tugas); dua tugas tambahan dipilih lewat pilot zero-shot 27 config dan dipre-registrasi.<br>• Pustaka $M=64$ adapter `lorahub/flan_t5_large-*` dari sampel acak deterministik. |
| **4. Tujuan Penelitian** | Mengevaluasi seleksi adapter bertahap berbasis ketidakpastian pada `FLAN-T5-large` dengan pengukuran terhadap ambang pelaporan VRAM 8 GiB (bukan enforcement); benchmark v2 pada Colab T4. | **15. Instrumen & Koleksi Data** | Notebook Colab PyTorch/PEFT v2; perekam waktu tersinkron CUDA, `eval_counter`, GPU/VRAM aktual, peak VRAM seleksi/optimasi terpisah, prediksi mentah, jejak optimasi, dan `run_signature`. |
| **5. Pertanyaan Penelitian (RQ)** | • **RQ1:** Pengurangan waktu & perubahan strict EM vs Seleksi Lengkap?<br>• **RQ2:** Efek variasi $M (32 \rightarrow 64)$ & $N_s (16 \rightarrow 32)$?<br>• **RQ3:** *Trade-off* biaya, salah eliminasi, & EM vs SH dan Acak? | **16. Kontrol Kualitas Data** | Partisi support/test disjoint dalam run (`assert` irisan 0), token padding diabaikan (`ignore_index=-100`), 5 seed terkunci, test fold saling lepas lintas seed, dan keterbatasan overlap support lintas seed didokumentasikan. |
| **6. Tinjauan Literatur Kunci** | 10 artikel primer bereputasi + preprint LoRAuter (Dhasade dkk., 2026) plus referensi fondasi PEFT/LoRA, *best-arm identification/racing* (Karnin dkk., 2013; Even-Dar dkk., 2006; Li dkk., 2018), dan metodologi evaluasi statistik (Dror dkk., 2018; Bouthillier dkk., 2021). | **17. Analysis Plan** | Task-cluster bootstrap 95%/90% CI, sign-flip randomization test, Holm untuk 3 uji primer, non-inferioritas strict EM $\delta=5,0$ poin, ringkasan per tugas, analisis OFAT eksploratif, dan McNemar item-level sekunder. |
| **7. Teori / Model Komputasi** | Komposisi linier parameter LoRA via optimasi bebas gradien CMA-ES eksplisit (*Nevergrad* `CMA`, 64 evaluasi, L1 `0.05 * mean(|w|)`) pada seluruh support, dipadukan dengan *Paired Lower Confidence Bound* ($t$-Student) dan koreksi Bonferroni per tahap. Komposisi ruang parameter berbeda dari fusi ruang keluaran LoRAuter ($\sum w_i B_i A_i x$) dan memuat suku silang. | **18. Etika & Repositori** | Dataset/model publik; lisensi `flan-t5-large` Apache-2.0, lisensi adapter `lorahub` dan `lukaemon/bbh` tidak jelas di metadata HF sehingga tidak didistribusikan ulang; tanpa subjek manusia. Notebook v2, manifest, prediksi, dan jejak disimpan di `results_v2`; versi runtime dicatat dan tidak ada klaim determinisme bit-per-bit. |
| **8. Research Gap** | **Methodological & Empirical Gap:** Evaluasi empiris terkontrol untuk seleksi bertahap komposisi LoRA yang memakai batas kepercayaan selisih berpasangan pada contoh support yang sama, koreksi multiplisitas, dan audit kesalahan eliminasi; diposisikan terhadap statistical racing/SH (termasuk LoRAuter yang memakai SH untuk best-adapter search pada set validasi besar), bukan klaim "pertama". | **19. Target Hasil (Expected, bukan hasil)** | v2 (tercapai): Staged menurunkan elimination error vs SH dan non-inferior dalam strict EM, tetapi **tidak** menurunkan waktu total (114,22 vs 109,22 dtk). Target v3: BACS menurunkan total waktu/evaluasi vs Full (H1), strict EM non-inferior ($\delta=5,0$; H2), dan elimination error lebih rendah dari SH (H3); semua hipotesis dapat tidak didukung dan akan dilaporkan apa adanya. |
| **9. Kebaruan (Novelty)** | Kriteria eliminasi bertahap ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$) berbasis *Paired Lower Confidence Bound* terhadap kandidat peringkat ke-8 ($LCB_{\text{paired}}(i, b) > 0$) dengan koreksi Bonferroni per tahap sebelum optimasi CMA-ES; berbeda dari LoRAuter yang merutekan kueri lewat representasi tugas dan memakai SH untuk memilih satu adapter terbaik per tugas. | **20. Status Hasil** | **v2 selesai dan dibekukan; v3 sudah diimplementasikan, run GPU tertunda.** Run v2 `ed3b757ab0bd7b32` (20 pasangan task-seed) menghasilkan Full 109,22 dtk/42,81%; Staged 114,22 dtk/44,58%; SH 84,62 dtk/43,44%; Random 56,61 dtk/41,56%. H1 waktu tidak didukung ($p=0{,}973$); H2 non-inferioritas didukung (Holm $p=0{,}00045$) tetapi superioritas tidak; H3 eliminasi didukung (Holm $p=0{,}0066$) namun konservatif. v3 (BACS) menguji penurunan **total** waktu/evaluasi dengan 6 tugas × 6 seed; hasil belum ada. Arsip v1 T4 (`result.zip`) dan pilot RTX 5050 tetap **usang/eksploratif** dan tidak dipakai sebagai bukti final. |
| **10. Variabel Penelitian** | • **Bebas:** Kebijakan seleksi (4 metode), $M \in \{32, 64\}$, $N_s \in \{16, 32\}$.<br>• **Terikat:** Waktu adaptasi, strict/relaxed EM (%), $C_{\text{eval}}$, Kesalahan Eliminasi, peak VRAM.<br>• **Kontrol:** `flan-t5-large` FP16, $k=8$, CMA-ES eksplisit budget 64, L1 `0.05 * mean(|w|)`, Colab T4; ambang pelaporan VRAM 8 GiB. | **21. Diskusi & Keterbatasan** | v2 memakai 4 tugas/20 pasangan; v3 menaikkan ke 6 tugas/36 pasangan tetapi cluster bootstrap 6 klaster masih berdaya rendah. Support lintas seed dapat beririsan dengan test fold seed lain; `Err` mengukur kesesuaian dengan Top-8 Full, bukan optimum komposisi; komposisi ruang parameter memuat suku silang dan berbeda dari fusi ruang keluaran LoRAuter. Pada v2, Random Subset tercepat dengan strict EM 41,56%, sedangkan Staged 44,58% tetapi lebih lambat; v3 menguji apakah BACS memperbaiki Pareto biaya–akurasi, bukan mengasumsikan hasilnya. |
| **11. Definisi Operasional** | • $C_{\text{eval}}$: cacah forward-pass pasangan (kandidat, support) pada seleksi (di luar optimizer/test generation).<br>• $\text{Err} = 1 - (\|S_{\text{metode}} \cap S_{\text{full}}\|/8)$.<br>• Strict EM: persentase kecocokan persis setelah lowercase, rapikan whitespace, buang titik akhir; relaxed EM dilaporkan sekunder. | **22. Kesimpulan & Agenda Lanjutan** | v2 selesai: non-inferioritas dan retensi top-8 tercapai, tetapi klaim efisiensi waktu **gagal** karena optimasi CMA mendominasi biaya. v3 (BACS) menguji alokasi biaya total seleksi–optimasi pada 6 tugas × 6 seed; kesimpulan SINTA 2 menunggu hasil GPU v3. Jika BACS tidak mendominasi Pareto, temuan negatif dilaporkan jujur dan target realistis turun ke SINTA 3/4. Agenda lanjutan: komposisi ruang keluaran vs ruang parameter, serta hubungan peringkat loss individual dengan kualitas komposisi. |

---

### B. Log Peer-Review Research Canvas

- **Pemilik Canvas:** Arkan Ramadhan Nugraha (241524033) & Ihsan Fauzi (241524048)  
- **Reviewer:** Rekan Sejawat Kelompok Laboratorium Kelas 3B-D4  

| Kriteria Evaluasi Logika | Status (Ya/Tidak) | Catatan Masukan Reviewer & Tindak Lanjut Perbaikan |
| :--- | :---: | :--- |
| **Apakah masalah didukung bukti nyata?** | **[x] Ya** [ ] Tdk | Bukti kuantitatif dari ablasi *LoraHub* (penurunan skor 40,0 ke 33,3 pada *Reasoning about Colored Objects*) dan perhitungan desain 2.048 evaluasi ($64 \times 32$) bersifat konkret, tetapi angka waktu 80,84 detik adalah satu pengukuran pilot RTX 5050 (N=2) yang belum direproduksi dan bukan klaim bebas asumsi. |
| **Apakah RQ selaras dengan metode analisis?** | **[x] Ya** [ ] Tdk | Ketiga RQ terhubung dengan uji berpasangan *task-cluster bootstrap* + *sign-flip randomization* + koreksi Holm untuk tiga uji primer, skema OFAT eksploratif (RQ2), McNemar item-level sekunder, serta metrik waktu, strict/relaxed EM, dan elimination error. |
| **Apakah Novelty dinyatakan secara eksplisit?** | **[x] Ya** [ ] Tdk | Penggunaan *Paired Lower Confidence Bound* ($LCB_{\text{paired}} > 0$) terhadap kandidat peringkat ke-8 pada jadwal $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ dengan koreksi Bonferroni per tahap dirumuskan matematis dan dibedakan dari *Successive Halving*; klaim "pertama/belum ada" dihindari sampai ada penelusuran sistematis karena area ini beririsan dengan statistical racing/best-arm identification. |
| **Apakah ada risiko data leakage?** | **[x] Ya (sebagian terkendali)** [ ] Tdk | Dalam satu run, support dan test dipisahkan dan diverifikasi (`assert` irisan nol antara 32 support dan 48 test fold) serta padding di-mask `-100`. Namun karena populasi hanya 250 item/tugas, support lintas seed dapat beririsan dengan test fold seed lain dan test fold lintas seed dibuat saling lepas untuk mengurangi ketergantungan; klaim "dimitigasi sepenuhnya" tidak tepat. |

---

## Lembar Kerja Modul 13: Draf Mini Proposal Penelitian

# SELEKSI ADAPTER LORA BERTAHAP BERBASIS KETIDAKPASTIAN DENGAN PELAPORAN PENGGUNAAN VRAM 8 GiB

**Penyusun:** Arkan Ramadhan Nugraha (241524033), Ihsan Fauzi (241524048)  
**Program Studi Sarjana Terapan (D4) Teknik Informatika — Politeknik Negeri Bandung**

---

### BAB I: PENDAHULUAN

#### 1.1 Latar Belakang dan Bukti Masalah Empiris
Adaptasi model bahasa besar (*Large Language Models*) pada tugas baru dengan sedikit contoh berlabel (*few-shot learning*) dapat dilakukan secara efisien tanpa pelatihan gradien penuh melalui komposisi linier beberapa modul *Low-Rank Adaptation* (LoRA), sebagaimana diperkenalkan oleh *LoraHub* (Huang dkk., 2024). Dalam skenario pustaka terbuka yang memiliki puluhan kandidat adapter terlatih ($M = 64$), sistem harus memilih subset kecil ($k = 8$ adapter) sebelum mengoptimalkan koefisien penggabungannya menggunakan algoritma bebas gradien *Covariance Matrix Adaptation Evolution Strategy* (CMA-ES).

Masalah utama terletak pada tahap penyaringan kandidat awal. Evaluasi penuh (*Full Evaluation*) atas 64 kandidat pada 32 contoh *support* membutuhkan $64 \times 32 = 2.048$ operasi *forward-pass*. Pada pilot eksploratif RTX 5050 (satu tugas, dua seed), waktu seleksi lengkap yang dilaporkan adalah 80,84 detik per tugas; angka ini adalah pengukuran pilot yang harus diverifikasi ulang pada run v2 di Colab T4, bukan konstanta umum. Metode pemangkasan cepat seperti *Successive Halving* (Jamieson & Talwalkar, 2016; awalnya Karnin dkk., 2013) memangkas kandidat secara deterministik berdasarkan rata-rata *loss* titik pada ukuran sampel awal yang kecil ($n = 4$). Pada ukuran sampel sekecil itu, varians kesalahan per soal dapat lebar sehingga kandidat yang sebenarnya unggul rentan tereliminasi secara prematur (*false pruning*). Bukti yang relevan dari *LoraHub* (Huang dkk., 2024) adalah ablasi pre-filter berbasis loss (Appendix E/Table 7), bukan pipeline utamanya yang memangkas kandidat secara acak: pre-filter menaikkan rerata skor *BIG-Bench Hard* (BBH) dari 34,7% menjadi 35,4%, tetapi menurunkan akurasi pada *Reasoning about Colored Objects* dari **40,0% menjadi 33,3%**. *Transformer²* (Sun dkk., 2025) mengoptimasi koefisien campuran vektor ahli SVF dengan CEM/CEM-light; CEM-light mengurangi jumlah prompt/generasi, bukan menyaring pustaka adapter kandidat. Perkembangan terbaru, *LoRAuter* (Dhasade dkk., 2026, preprint), menunjukkan bahwa perutean adapter dapat diskalakan pada tingkat tugas dengan representasi tugas dan *Successive Halving*; namun pencariannya menargetkan satu adapter terbaik per tugas menggunakan set validasi hingga 200 contoh, sehingga belum menjawab pertanyaan tentang penyaringan subset top-8 berbasis ketidakpastian pada rezim 16–32 contoh *support* untuk komposisi CMA-ES.

#### 1.2 Rumusan Masalah dan Pertanyaan Penelitian (Research Questions)
Bagaimana merancang kebijakan penyaringan kandidat adapter LoRA secara bertahap yang mampu memangkas biaya evaluasi dan waktu adaptasi dengan pelaporan penggunaan VRAM terhadap ambang 8 GiB, sembari mengendalikan risiko kesalahan eliminasi akibat derau sampel kecil? Pertanyaan penelitian ini dijabarkan menjadi:
1. **RQ1 (Pengaruh):** Seberapa besar metode seleksi bertahap berbasis ketidakpastian mengurangi waktu adaptasi total dan mengubah akurasi *Exact Match* pada tugas BBH ($M = 64, k = 8, N_s = 32$) dibandingkan Seleksi Lengkap?
2. **RQ2 (Efisiensi & Sensitivitas):** Bagaimana perubahan jumlah kandidat ($M: 32 \rightarrow 64$) dan jumlah contoh *support* ($N_s: 16 \rightarrow 32$) memengaruhi rasio evaluasi, waktu adaptasi, dan pemakaian puncak VRAM metode usulan dibandingkan Seleksi Lengkap?
3. **RQ3 (Trade-Off):** Bagaimana pertukaran antara biaya evaluasi, tingkat kesalahan eliminasi terhadap Top-8 referensi, dan akurasi komposisi metode usulan dibandingkan *Successive Halving* serta *Subset* Acak?

#### 1.3 Tujuan Penelitian
Mengembangkan, mengimplementasikan, dan mengevaluasi secara terkontrol algoritma *Uncertainty-Aware Staged Adapter Selection* (v2) dan *Budget-Aware Composition Selection* (v3) untuk komposisi *few-shot* `google/flan-t5-large`, dengan melaporkan penggunaan VRAM aktual terhadap ambang pelaporan 8 GiB (bukan batas yang di-enforce). Pengukuran v2 sudah dilakukan pada Google Colab T4; v3 direncanakan pada perangkat yang sama. Kapasitas perangkat dan penggunaan aktual dilaporkan terpisah. Tujuan analisis adalah mengestimasi efisiensi waktu total, ketepatan retensi kandidat Top-8, dan profil pertukaran akurasi strict EM terhadap metode pembanding, tanpa mengasumsikan hipotesis akan terbukti.

#### 1.4 Batasan Masalah
1. Model dasar dikunci pada `google/flan-t5-large` (~780M parameter) dengan bobot dibekukan (*frozen*) dalam presisi `FP16`.
2. Ruang kandidat diambil dari repositori publik `lorahub/flan_t5_large-*` melalui sampel acak deterministik ($M = 64$ utama) dengan ukuran komposisi tetap $k = 8$ adapter dan optimizer CMA-ES eksplisit (`nevergrad.optimizers.CMA`, anggaran 64 evaluasi objek, regularisasi L1 `0.05 * mean(|w|)`) pada seluruh $N_s$ support.
3. Pilot terdahulu dijalankan pada NVIDIA GeForce RTX 5050; benchmark v2 dijalankan pada satu Google Colab T4, dan v3 direncanakan pada perangkat yang sama. T4 memiliki VRAM sekitar 14,56 GiB, sehingga ambang 8 GiB adalah batas pelaporan penggunaan terukur, bukan spesifikasi fisik atau limit yang di-enforce.

#### 1.5 Manfaat Penelitian
Menyediakan protokol penyaringan adapter LoRA yang hemat komputasi dengan pelaporan penggunaan VRAM terukur dan provenance artefak yang lengkap, serta memberikan bukti empiris yang transparan mengenai hubungan antara ketepatan seleksi berbasis *loss* individual dengan akurasi komposisi akhir—termasuk kemungkinan hasil negatif.

---

### BAB II: TINJAUAN PUSTAKA DAN KERANGKA TEORI

#### 2.1 Sintesis State-of-the-Art dan Penelitian Terdahulu
Metode komposisi model modular terkini dapat dikelompokkan ke dalam tiga pendekatan:
1. **Komposisi Berbasis Optimasi Few-Shot:** *LoraHub* (Huang dkk., 2024) menggabungkan parameter LoRA secara linier menggunakan CMA-ES bebas gradien pada sedikit contoh *support*; pipeline utamanya memangkas kandidat secara acak, sedangkan pre-filter loss titik adalah ablasi robustness. *Transformer²* (Sun dkk., 2025) mengadaptasi komponen nilai singular matriks bobot (SVF) dan mengoptimasi koefisien campuran vektor ahli dengan *Cross-Entropy Method* (CEM), bukan menyaring pustaka adapter kandidat. Evaluasi penuh pustaka adapter dan risiko penurunan kualitas akibat pemangkasan berbasis loss titik tetap menjadi persoalan yang perlu diuji secara terkontrol.
2. **Perutean Tanpa Loss Tugas Berlabel:** *LoraRetriever* (Zhao dkk., 2024) memilih adapter berdasarkan kemiripan *embedding* input pada Flan-v2, sedangkan *Arrow* (Ostapenko dkk., 2024) menggunakan dekomposisi spektral (SVD) bobot. *AdapterSoup* (Chronopoulou dkk., 2023) merata-ratakan adapter terpilih berdasarkan kemiripan kalimat/clustering teks domain baru **tanpa label**. Pendekatan ini cepat tetapi tidak mengukur *loss* berlabel pada contoh *support* sasaran.
3. **Fusi Dinamis & Resolusi Interferensi:** *LoRA-Flow* (Wang dkk., 2024) melatih gerbang fusi per token/lapisan dan membutuhkan ~200 contoh berlabel (di luar rezim *few-shot* 16–32 contoh), dengan asumsi subset adapter sudah dipilih. *TIES-Merging* (Yadav dkk., 2023) dan *Polytropon* (Ponti dkk., 2023, EACL 2023) berfokus pada resolusi interferensi parameter atau pelatihan bersama BART pada CrossFit/BabyAI, bukan penyaringan hemat biaya dari pustaka adapter lepas.
4. **Perutean Berbasis Representasi Tugas:** *LoRAuter* (Dhasade dkk., 2026, preprint) merutekan kueri ke top-$K$ tugas melalui embedding kueri validasi, menentukan pasangan tugas–adapter dengan mengevaluasi adapter pada set validasi (hingga 200 contoh/tugas; dapat memakai *Successive Halving*), lalu memfusikan adapter di ruang keluaran dengan bobot kemiripan kueri–tugas. Pada 48 tugas Flan-v2 dan LLaMA-2, metode ini melaporkan performa mendekati oracle dan skalabilitas hingga lebih dari 1.500 adapter publik; namun ia tidak menguji perbandingan terkontrol kebijakan seleksi top-8 pada rezim 16–32 contoh *support* untuk FLAN-T5-large/BBH.

#### 2.2 Identifikasi Research Gap dan Kontribusi (Novelty)
*Successive Halving* (Karnin dkk., 2013; Jamieson & Talwalkar, 2016) memangkas 50% kandidat terburuk di tiap ronde secara deterministik tanpa memperhitungkan lebarnya varians sampel kecil; baseline penelitian ini adalah varian jadwal tetap $4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ yang berhenti pada $k=8$.
- **Methodological Gap:** Studi ini menguji aturan penghentian bertahap untuk komposisi LoRA yang memanfaatkan batas kepercayaan bawah dari selisih kerugian berpasangan (*paired lower confidence bound*) pada contoh *support* yang sama, dengan koreksi Bonferroni per tahap, untuk mencegah eliminasi dini kandidat yang masih kompetitif. LoRAuter (Dhasade dkk., 2026, preprint) memakai *Successive Halving* untuk memilih satu adapter terbaik per tugas pada set validasi besar, bukan kriteria LCB berpasangan untuk subset top-8. Pendekatan ini beririsan dengan literatur statistical racing dan best-arm identification sehingga tidak diklaim sebagai yang pertama.
- **Empirical / Performance Gap:** Studi ini mengukur secara terkontrol rasio penghematan evaluasi, waktu adaptasi nyata, tingkat kesalahan eliminasi terhadap Top-$k$ seleksi lengkap, dan strict EM komposisi `FLAN-T5-large` pada 4 tugas BBH, dengan pelaporan interval kepercayaan dan keterbatasan jumlah tugas/seed; LoRAuter melaporkan perutean pada 48 tugas Flan-v2/LLaMA-2, bukan perbandingan terkontrol ini.
- **Kebaruan (Novelty):** Kriteria eliminasi bertahap ($4 \rightarrow 8 \rightarrow 16 \rightarrow 32$ contoh *support*) berbasis *Paired Lower Confidence Bound* ($LCB_{\text{paired}} > 0$) terhadap kandidat ambang peringkat ke-$k$ ($k=8$) dengan koreksi Bonferroni per tahap sebelum optimasi CMA-ES, serta audit proporsi kesalahan eliminasi terhadap Seleksi Lengkap.

#### 2.3 Kerangka Konseptual / Landasan Teori
Pada pos evaluasi ke-$t$ dengan ukuran sampel kumulatif $n \in \{4, 8, 16, 32\}$, setiap kandidat aktif $i \in \mathcal{A}_t$ memiliki catatan kerugian per contoh $L_{i,1}, \dots, L_{i,n}$ dan rata-rata $\bar{L}_i = \frac{1}{n}\sum_{j=1}^n L_{i,j}$. Kandidat aktif diurutkan berdasarkan $\bar{L}_i$, dan kandidat pada peringkat ke-$k$ ($k = 8$) ditetapkan sebagai kandidat ambang patokan $b$. Karena seluruh kandidat dievaluasi pada contoh *support* $j$ yang identik, selisih kerugian berpasangan dihitung sebagai:
$$d_{i,b,j} = L_{i,j} - L_{b,j}, \quad \bar{d}_{i,b} = \frac{1}{n}\sum_{j=1}^{n} d_{i,b,j}, \quad SE_d(i,b) = \frac{\sqrt{\frac{1}{n-1}\sum_{j=1}^n (d_{i,b,j} - \bar{d}_{i,b})^2}}{\sqrt{n}}$$
Dengan $\alpha_{\text{keluarga}} = 0,10$ dan $m$ kandidat di luar top-$k$ yang dibandingkan terhadap $b$ pada tahap tersebut, koreksi Bonferroni memberi $\alpha_{\text{stage}} = \alpha_{\text{keluarga}} / \max(1,m)$ dan batas bawah kepercayaan satu arah (derajat bebas $df = n - 1$) adalah:
$$LCB_{\text{paired}}(i, b) = \bar{d}_{i,b} - t_{1 - \alpha_{\text{stage}}, \, n-1} \cdot SE_d(i,b)$$
Kandidat $i$ dieliminasi secara dini jika dan hanya jika $LCB_{\text{paired}}(i, b) > 0$; top-$k$ sementara selalu dipertahankan. Setelah tahap seleksi menghasilkan 8 adapter, parameter LoRA digabung linier $\Phi(w) = \sum_{m=1}^8 w_m \Phi_{s_m}$ dan dioptimalkan dengan Nevergrad `CMA` (CMA-ES eksplisit, anggaran 64 evaluasi objek, batas $[-1.5,1.5]$) pada **seluruh** $N_s$ contoh support untuk meminimalkan $\frac{1}{N_s}\sum_{j=1}^{N_s} \mathcal{L}_{\text{CE}}(f_{\Phi(w)}(x_j), y_j) + \lambda \cdot \frac{1}{8}\sum_{m=1}^8 |w_m|$ dengan $\lambda = 0,05$. **Catatan komposisi:** bobot diterapkan pada `lora_A` dan `lora_B` secara terpisah sehingga update efektif memuat suku silang antar-adapter, berbeda dari fusi ruang keluaran $\sum_i w_i B_i A_i x$ yang dipakai LoRAuter (Dhasade dkk., 2026, preprint); perbandingan ruang komposisi dicatat sebagai keterbatasan dan agenda lanjutan.

---

### BAB III: METODOLOGI PENELITIAN DAN HASIL EKSPERIMEN

#### 3.1 Desain Penelitian dan Tahapan Alur Riset
Penelitian menggunakan **Desain Eksperimen Komputasional Terkontrol Berpasangan (*Paired Controlled Experiment*)** dan **Benchmark Komparatif**. Pilot awal eksploratif dilaporkan berjalan pada RTX 5050 (versi lama); implementasi v2 dijalankan ulang pada Google Colab T4. Karena kelas GPU berbeda, hasil waktu dan memori dari kedua lingkungan dilaporkan terpisah dan tidak dipool. Empat perlakuan kebijakan seleksi diuji pada kondisi perangkat keras dan partisi data yang identik dalam masing-masing run: (1) *Full Evaluation* (Baseline 1), (2) *Uncertainty-Aware Staged Selection* (Metode Usulan), (3) *Successive Halving* (Baseline 2), dan (4) *Random Subset* (Baseline 3), ditambah baseline model dasar tanpa adapter, single adapter terbaik Full pada support, dan komposisi rata-rata seragam untuk setiap kebijakan. Alur riset v2 meliputi: penyiapan pustaka $M=64$ adapter hasil sampel acak deterministik dengan revision/checksum, partisi test fold 48 item per seed yang saling lepas lintas seed dengan support $N_s=32$ dari item di luar test fold, eksekusi penyaringan kandidat hingga $k=8$ adapter, optimasi bobot komposisi Nevergrad `CMA` pada seluruh $N_s$ support, evaluasi strict EM (utama) dan relaxed EM (sekunder) pada test fold terkunci dengan penyimpanan prediksi mentah, serta analisis statistik berpasangan berbasis klaster tugas dan analisis sensitivitas OFAT eksploratif.

#### 3.2 Populasi, Sampel, Dataset, dan Protokol Pengumpulan Data
- **Populasi & Sampel Tugas:** Dataset `lukaemon/bbh` (Suzgun dkk., 2023) dengan 4 sub-tugas: `reasoning_about_colored_objects`, `boolean_expressions`, `date_understanding`, dan `logical_deduction_five_objects` (masing-masing $N = 250$ item). Untuk setiap pasangan `(task, seed)`, diambil $N_s = 32$ contoh *Support Set* dan $N_{\text{test}} = 48$ contoh *Test Fold* yang saling lepas dalam run. Test fold untuk 5 seed dibuat saling lepas sehingga mencakup 240 item unik per tugas; support dapat beririsan dengan test fold seed lain dan keterbatasan ini dilaporkan. Seluruh data dan split tersimpan di `splits_v2.json`.
- **Populasi Kandidat Adapter:** $M = 64$ modul LoRA publik dari repositori `lorahub/flan_t5_large-*` (`r=16`, `lora_alpha=32`, `target_modules=["q", "v"]`, ukuran ~18,1 MB/adapter) yang kompatibel dengan `google/flan-t5-large`, dipilih melalui **sampel acak deterministik** dari seluruh kandidat tersedia menggunakan `ADAPTER_SAMPLING_SEED` (bukan 64 pertama alfabetis). Revision dan checksum tiap adapter dicatat pada manifest v2.

#### 3.3 Operasionalisasi Variabel dan Instrumen Penelitian
- **Variabel Bebas (Independen):** Kebijakan seleksi kandidat (4 metode), jumlah kandidat awal $M \in \{32, 64\}$, dan jumlah contoh *support* $N_s \in \{16, 32\}$.
- **Variabel Terikat (Dependen):**
  1. *Jumlah Evaluasi Adapter–Contoh ($C_{\text{eval}}$):* Cacah forward-pass pasangan `(adapter, sampel support)` selama seleksi kandidat; evaluasi optimizer dan generasi test dilaporkan terpisah dan tidak dimasukkan ke $C_{\text{eval}}$.
  2. *Waktu Adaptasi Total ($T_{\text{adapt}}$):* Durasi *wall-clock* (detik) seleksi + optimasi CMA-ES, diukur dengan `time.perf_counter()` setelah `torch.cuda.synchronize()`; waktu generasi test dan waktu seleksi/optimasi masing-masing dilaporkan terpisah.
  3. *Tingkat Kesalahan Eliminasi ($\text{Err}$):* Proporsi kandidat Top-8 referensi ($S_{\text{full}}$) yang gagal dipertahankan oleh metode cepat, dihitung dengan $\text{Err} = 1 - (\|S_{\text{metode}} \cap S_{\text{full}}\| / 8)$; ini kesesuaian dengan Top-8 Full, bukan oracle kualitas komposisi.
  4. *Akurasi Tugas (Strict EM):* Persentase kecocokan persis prediksi greedy dengan label target setelah normalisasi lowercase, pembersihan whitespace, dan pembuangan titik akhir; relaxed EM (substring dengan selisih panjang $\le 4$) dilaporkan terpisah sebagai metrik sekunder.
  5. *Pemakaian Memori Puncak GPU (*Peak VRAM*):* Alokasi memori maksimum (MB) yang dicatat oleh `torch.cuda.max_memory_allocated()` setelah reset per tahap seleksi dan optimasi, dilaporkan terhadap ambang 8.192 MB (tidak di-enforce).
- **Variabel Kontrol:** Model dasar `google/flan-t5-large` (`torch.float16`, beku, revision commit dicatat), subset terpilih $k=8$, optimizer **Nevergrad `ng.optimizers.CMA` (CMA-ES eksplisit)** dengan anggaran 64 evaluasi objek, batas bobot $[-1.5, 1.5]$, regularisasi L1 ternormalisasi $0.05 \times \mathrm{mean}(|w|)$ pada seluruh $N_s$ support, dan satu GPU T4 untuk benchmark v2. Implementasi v1 lama (relaxed EM, optimasi hanya 8 support, Nevergrad NGOpt budget 25, L1 $10^{-3}$, test dipakai ulang lintas seed) sudah digantikan dan hasilnya tidak dipakai sebagai hasil v2.

#### 3.4 Penjaminan Kualitas Data dan Mitigasi Risiko Bias/Leakage
1. **Isolasi Anti-Leakage:** Dalam setiap run, support dan test fold dipisahkan secara *disjoint* dan diverifikasi dengan `assert len(sup_ids.intersection(test_ids)) == 0`. Data test hanya diakses setelah bobot komposisi $w^*$ dikunci. Karena hanya ada 250 item per tugas, test fold 5 seed dibuat saling lepas (240 item unik) tetapi support lintas seed dapat beririsan dengan test fold seed lain; ini bukan leakage dalam run namun membatasi klaim independensi antar-seed.
2. **Normalisasi Masking Token:** Token *padding* (`pad_token_id = 0`) pada target diubah menjadi `-100` dan diabaikan melalui `nn.CrossEntropyLoss(ignore_index=-100, reduction="none")` agar panjang sekuens tidak membiaskan nilai *loss* per contoh.
3. **Evaluasi Berpasangan Terkunci:** Seluruh metode diuji pada indeks sampel dan *random seed* yang identik untuk setiap `(task, seed)`; *Random Subset* memakai RNG yang bergantung `(task, seed)`.

#### 3.5 Rencana Analisis Data (Analysis Plan) dan Kriteria Evaluasi
- **Analisis RQ1:** Estimasi efek berpasangan pada 20 pasangan `(task, seed)` dengan *task-cluster bootstrap* 95% CI (dan 90% CI untuk batas bawah non-inferioritas), *sign-flip randomization test* (20.000 Monte Carlo untuk $n>16$; eksak untuk 4 rata-rata tugas), dan koreksi Holm untuk tiga uji primer ($\alpha=0,05$). H1 menguji pengurangan waktu adaptasi ($\mu(T_{\text{usulan}}) < \mu(T_{\text{lengkap}})$); H2 menguji non-inferioritas strict EM dengan margin $\delta = 5,0$ poin persentase (sekitar 2,4 item dari 48), melaporkan selisih mentah dan mensyaratkan batas bawah 90% cluster bootstrap di atas $-\delta$. McNemar eksak item-level dilaporkan sebagai analisis sekunder.
- **Analisis RQ2:** Analisis sensitivitas *One-Factor-At-A-Time* (OFAT) **eksploratif** pada 1 tugas × 2 seed pertama untuk kondisi $(M=32, N_s=32)$, $(M=64, N_s=16)$, dan $(M=64, N_s=32)$ terhadap rasio evaluasi, persentase penghematan waktu, serta apakah peak VRAM terukur berada di bawah ambang pelaporan 8.192 MB (bukan enforcement); kapasitas fisik GPU (~14,56 GiB pada T4) dicatat terpisah. Hasil OFAT tidak digeneralisasi secara populasi.
- **Analisis RQ3:** Audit proporsi kesalahan eliminasi ($\text{Err}$) dan uji berpasangan dengan cluster bootstrap CI + sign-flip randomization test terhadap *Successive Halving* ($H_{0,3}: \mu(\text{Err}_{\text{usulan}}) < \mu(\text{Err}_{\text{SH}})$) dengan koreksi Holm, dilengkapi perbandingan sekunder semua pasangan kebijakan × metrik dan kurva *trade-off* biaya–kesalahan eliminasi–akurasi.
- **Batasan interpretasi komposisi:** Seluruh metode v2 memakai komposisi linier ruang parameter pada `lora_A` dan `lora_B` (gaya LoraHub), yang memuat suku silang dan berbeda dari fusi ruang keluaran $\sum_i w_i B_i A_i x$ yang dipakai LoRAuter (Dhasade dkk., 2026, preprint). Hasil tidak boleh ditafsirkan sebagai bukti bahwa ruang komposisi tertentu lebih unggul tanpa perbandingan langsung.

#### 3.6 Hasil Eksploratif Terdahulu, Hasil v2 Terverifikasi, dan Rencana v3
> **Status bukti (penting):** Hasil **v2 sudah dijalankan dan dibekukan** (run `ed3b757ab0bd7b32`, Colab T4, 4 tugas × 5 seed, 20 pasangan tugas-seed). Tabel 3.1–3.2 di bawah adalah angka pilot RTX 5050 yang dilaporkan sebelumnya (satu tugas, dua seed: 42 dan 100) dan tetap **hanya konteks eksploratif**. Arsip `result.zip` memuat run T4 v1 yang dihasilkan notebook lama (metrik *relaxed*, optimasi 8 support, `NGOpt` budget 25, test dipakai ulang, tanpa prediksi mentah, statistik pooled) sehingga **usang dan tidak boleh dilaporkan sebagai hasil final**. Hasil konfirmatori ada pada Tabel 3.3; implementasi v3 sudah selesai tetapi **belum dijalankan di GPU**.

**Tabel 3.3: Hasil v2 terverifikasi (mean 20 pasangan task-seed, Colab T4)**

| Kebijakan | Eval seleksi | Total eval | Waktu total | Strict EM |
| :--- | ---: | ---: | ---: | ---: |
| Full Evaluation | 2.048 | 4.096 | 109,22 dtk | 42,81% |
| Uncertainty Staged (usulan v2) | 1.514,8 | 3.562,8 | 114,22 dtk | 44,58% |
| Successive Halving | 640 | 2.688 | 84,62 dtk | 43,44% |
| Random Subset | 0 | 2.048 | 56,61 dtk | 41,56% |

Uji primer v2: H1 waktu **tidak didukung** ($p=0{,}973$), H2 non-inferioritas **didukung** (Holm $p=0{,}00045$) tetapi superioritas tidak (McNemar $p=0{,}229$), H3 eliminasi **didukung** (Holm $p=0{,}0066$) dengan kriteria yang konservatif. Staged menghemat 13,0% evaluasi tetapi 4,6% lebih lambat daripada Full; optimasi CMA menyumbang 50% evaluasi dan 52% waktu Full. Karena itu v3 mengganti pertanyaan menjadi **biaya total** (seleksi + warm-start + optimasi) dengan BACS, 6 tugas × 6 seed, dan test fold 40 item/seed. Rincian dan keterbatasan: `docs/results-v2-analysis.md` dan `docs/v3-design.md`.

Ringkasan v1 T4 (arsip lama, **hanya untuk konteks historis**; mean 20 pasangan task-seed): Full Evaluation 2048 eval / 95,62 dtk / eliminasi 0,000 / relaxed EM 39,84%; Uncertainty Staged 688,6 eval / 49,38 dtk / 0,0438 / 39,92%; Successive Halving 640 eval / 46,84 dtk / 0,100 / 40,78%; Random Subset 0 eval / 12,29 dtk / 0,8875 / 41,17%. Bahkan pada artefak v1, Random Subset tercepat dan memiliki mean EM tertinggi, sedangkan Staged lebih lambat daripada SH; ini adalah motivasi untuk menguji ulang premis dengan implementasi dan metrik yang benar, bukan bukti konfirmatori v2.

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

1. Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., Madan, K., Voleti, V., Kahou, S. E., Michalski, V., Arbel, T., Pal, C., Varoquaux, G., & Vincent, P. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems 3 (MLSys 2021)*. https://arxiv.org/abs/2103.03098
2. Chronopoulou, A., Peters, M. E., Fraser, A., & Dodge, J. (2023). AdapterSoup: Weight averaging to improve generalization of pretrained language models. *Findings of the Association for Computational Linguistics: EACL 2023*, 2054–2063. https://arxiv.org/abs/2302.07027
3. Chung, H. W., Hou, L., Longpre, S., Zoph, B., Tay, Y., Fedus, W., Li, Y., Wang, X., Dehghani, M., Brahma, S., Webson, A., Gu, S. S., Dai, Z., Chen, M., Chowdhery, A., Narang, S., Mishra, G., Yu, A., Zhao, V. Y., ... Wei, J. (2024). Scaling instruction-finetuned language models. *Journal of Machine Learning Research, 25*(70), 1–53. https://arxiv.org/abs/2210.11416
4. Dhasade, A., Kermarrec, A.-M., Pavlovic, I., Petrescu, D., Pires, R., Randl, M., & de Vos, M. (2026). Effective LoRA adapter routing using task representations (arXiv:2601.21795). *arXiv*. https://arxiv.org/abs/2601.21795
5. Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923. https://doi.org/10.1162/089976698300017197
6. Dror, R., Baumer, G., Shlomov, S., & Reichart, R. (2018). The hitchhiker's guide to testing statistical significance in natural language processing. *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL 2018)*, 1383–1392. https://doi.org/10.18653/v1/P18-1128
7. Even-Dar, E., Mannor, S., & Mansour, Y. (2006). Action elimination and stopping conditions for the multi-armed bandit and reinforcement learning problems. *Journal of Machine Learning Research, 7*, 1079–1105.
8. Falkner, S., Klein, A., & Hutter, F. (2018). BOHB: Robust and efficient hyperparameter optimization at scale. *Proceedings of the 35th International Conference on Machine Learning (ICML 2018)*, PMLR 80. https://arxiv.org/abs/1807.01774
9. Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). Parameter-efficient transfer learning for NLP. *Proceedings of the 36th International Conference on Machine Learning (ICML 2019)*, PMLR 97. https://arxiv.org/abs/1902.00751
10. Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *The Annals of Statistics, 49*(2), 1055–1080. https://doi.org/10.1214/20-AOS1991
11. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *International Conference on Learning Representations (ICLR 2022)*. https://arxiv.org/abs/2106.09685
12. Huang, C., Liu, Q., Lin, B. Y., Pang, T., Du, C., & Lin, M. (2024). LoraHub: Efficient cross-task generalization via dynamic LoRA composition. *First Conference on Language Modeling (COLM 2024)*. https://arxiv.org/abs/2307.13269
13. Ilharco, G., Ribeiro, M. T., Ahuja, K., Gururangan, S., Herrmann, C., Arora, S., Bansal, M., & Schmidt, L. (2023). Editing models with task arithmetic. *International Conference on Learning Representations (ICLR 2023)*. https://arxiv.org/abs/2212.04089
14. Jamieson, K., & Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *Proceedings of the 19th International Conference on Artificial Intelligence and Statistics (AISTATS 2016)*, PMLR 51, 240–248. https://arxiv.org/abs/1502.07943
15. Kalyanakrishnan, S., Tewari, A., Auer, P., & Stone, P. (2012). PAC subset selection in stochastic multi-armed bandits. *Proceedings of the 29th International Conference on Machine Learning (ICML 2012)*. https://arxiv.org/abs/1206.6457
16. Karnin, Z., Koren, T., & Somekh, O. (2013). Almost optimal exploration in multi-armed bandits. *Proceedings of the 30th International Conference on Machine Learning (ICML 2013)*, PMLR 28. https://arxiv.org/abs/1208.6059
17. Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018). Hyperband: A novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research, 18*(185), 1–52. https://arxiv.org/abs/1603.06560
18. Li, L., Jamieson, K., Rostamizadeh, A., Gonina, E., Ben-Tzur, J., Hardt, M., Recht, B., & Talwalkar, A. (2020). A system for massively parallel hyperparameter tuning. *Proceedings of Machine Learning and Systems 2 (MLSys 2020)*. https://arxiv.org/abs/1810.05934
19. Longpre, S., Hou, L., Vu, T., Webson, A., Chung, H. W., Tay, Y., Zhou, D., Le, Q. V., Zoph, B., Wei, J., & Roberts, A. (2023). The Flan Collection: Designing data and methods for effective instruction tuning. *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202. https://arxiv.org/abs/2301.13688
20. Ostapenko, O., Su, Z., Ponti, E. M., Charlin, L., Le Roux, N., Pereira, M., Caccia, L., & Sordoni, A. (2024). Towards modular LLMs by building and reusing a library of LoRAs. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235. https://arxiv.org/abs/2405.11157
21. Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., & Gurevych, I. (2021). AdapterFusion: Non-destructive task composition for transfer learning. *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2021)*. https://arxiv.org/abs/2005.00247
22. Pfeiffer, J., Vulić, I., Gurevych, I., & Ruder, S. (2020). MAD-X: An adapter-based framework for multi-task cross-lingual transfer. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP 2020)*. https://arxiv.org/abs/2005.00052
23. Ponti, E. M., Sordoni, A., Bengio, Y., & Reddy, S. (2023). Combining parameter-efficient modules for task-level generalisation. *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2023)*, 687–702. https://arxiv.org/abs/2202.13914
24. Sun, Q., Cetin, E., & Tang, Y. (2025). Transformer-Squared: Self-adaptive LLMs. *The Thirteenth International Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2501.06252
25. Suzgun, M., Scales, N., Schärli, N., Gehrmann, S., Tay, Y., Chung, H. W., Chowdhery, A., Le, Q. V., Chi, E. H., Zhou, D., & Wei, J. (2023). Challenging BIG-Bench tasks and whether chain-of-thought can solve them. *Findings of the Association for Computational Linguistics: ACL 2023*, 13003–13051. https://arxiv.org/abs/2210.09261
26. Wang, H., Ping, B., Wang, S., Han, X., Chen, Y., Liu, Z., & Sun, M. (2024). LoRA-Flow: Dynamic LoRA fusion for large language models in generative tasks. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)*, 12871–12882. https://arxiv.org/abs/2402.11455
27. Wei, J., Bosma, M., Zhao, V. Y., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., & Le, Q. V. (2022). Finetuned language models are zero-shot learners. *International Conference on Learning Representations (ICLR 2022)*. https://arxiv.org/abs/2109.01652
28. Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). TIES-Merging: Resolving interference when merging models. *Advances in Neural Information Processing Systems (NeurIPS 2023), 36*. https://arxiv.org/abs/2306.01708
29. Yu, L., Yu, B., Yu, H., Huang, F., & Li, Y. (2024). Language models are super Mario: Absorbing abilities from homologous models as a free lunch. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR 235. https://arxiv.org/abs/2311.03099
30. Zhao, Z., Gan, L., Wang, G., Zhou, W., Yang, H., Kuang, K., & Wu, F. (2024). LoraRetriever: Input-aware LoRA retrieval and composition for mixed tasks in the wild. *Findings of the Association for Computational Linguistics: ACL 2024*, 4447–4462. https://arxiv.org/abs/2402.09997

---

## Lembar Kerja Modul 14: Materi Simulasi Presentasi & Pertahanan (*Defense*) Proposal

*(Struktur 7 Slide Inti — Alokasi 10 Menit Presentasi + 10 Menit Tanya Jawab)*

### Slide 1: Judul & Identitas Penelitian
- **Judul:** Seleksi Adapter LoRA Bertahap Berbasis Ketidakpastian (*Uncertainty-Aware Staged Adapter Selection*) untuk Komposisi Model Bahasa *Few-Shot* dengan Pelaporan Penggunaan VRAM 8 GiB.
- **Peneliti:** Arkan Ramadhan Nugraha (241524033) & Ihsan Fauzi (241524048) — D4 Teknik Informatika, JTK POLBAN.
- **Objek & Lingkungan:** `google/flan-t5-large` (FP16) + 64 Adapter `LoraHub`; pilot eksploratif pada RTX 5050, benchmark v2 direncanakan di Colab T4 dengan ambang pelaporan VRAM 8 GiB (bukan limit yang di-enforce).

### Slide 2: Masalah Penelitian & Bukti Empiris
- **Masalah Komputasi:** Seleksi lengkap 64 adapter $\times$ 32 sampel *support* menuntut **2.048 evaluasi kandidat-contoh** (biaya waktu aktual harus diukur); pilot RTX 5050 (N=2) melaporkan 80,84 detik, bukan hasil T4.
- **Masalah Ketepatan Seleksi Cepat:** Pemangkasan deterministik (*Successive Halving* / *point-estimate*) pada sampel awal kecil ($n=4$) berisiko membuang adapter unggul akibat varians sampel.
- **Bukti Literatur:** Pada ablasi *LoraHub* (COLM 2024, Appendix E/Table 7), pre-filter *loss* titik menurunkan *Reasoning about Colored Objects* dari **40,0% ke 33,3%**; pipeline utama LoraHub memangkas kandidat secara acak. *Transformer²* memakai CEM-light untuk prompt/koefisien campuran, bukan seleksi pustaka adapter.

### Slide 3: Pertanyaan Penelitian (RQ) & Tujuan Terukur
- **Tujuan:** Mengukur penghematan waktu dan retensi kandidat Top-8 dengan pelaporan VRAM terhadap ambang 8 GiB; benchmark v2 berjalan pada Colab T4.
- **RQ1 (Pengaruh):** Pengurangan waktu adaptasi (detik/%) dan perubahan strict EM vs Seleksi Lengkap pada 4 tugas BBH × 5 seed (test fold 48 item/seed, saling lepas lintas seed).
- **RQ2 (Sensitivitas OFAT):** Pengaruh variasi $M (32 \rightarrow 64)$ dan $N_s (16 \rightarrow 32)$ terhadap rasio evaluasi, waktu, dan peak VRAM; dijalankan sebagai studi kasus eksploratif 1 tugas × 2 seed.
- **RQ3 (Trade-Off):** Pertukaran biaya evaluasi, kesalahan eliminasi Top-8, dan strict EM vs *Successive Halving* & *Random Subset*.

### Slide 4: State-of-the-Art, Research Gap, & Novelty Matematis
- **State-of-the-Art Terdekat:** *LoRAuter* (Dhasade dkk., 2026, preprint) memakai representasi tugas, set validasi hingga 200 contoh, dan *Successive Halving* untuk memilih satu adapter terbaik per tugas (48 tugas Flan-v2, LLaMA-2, >1.500 adapter), lalu fusi ruang keluaran; belum menguji batas kepercayaan selisih berpasangan pada 16–32 contoh untuk subset top-8 CMA-ES di FLAN-T5-large.
- **Gap:** Evaluasi empiris terkontrol untuk penyaringan komposisi LoRA yang menahan eliminasi saat bukti sampel bising memakai batas kepercayaan selisih berpasangan; diposisikan terhadap statistical racing/SH (termasuk LoRAuter), bukan klaim "pertama".
- **Novelty (*Paired Confidence Bound*):** Pada pos $n \in \{4, 8, 16, 32\}$, hitung selisih berpasangan kandidat $i$ terhadap kandidat peringkat ke-8 ($b$): $d_{i,b,j} = L_{i,j} - L_{b,j}$, dengan koreksi Bonferroni per tahap $\alpha_{\text{stage}} = 0,10/m$.
- **Aturan Pangkas:** Eliminasi kandidat $i$ hanya jika $LCB_{\text{paired}}(i, b) = \bar{d}_{i,b} - t_{1-\alpha_{\text{stage}}, \, n-1} \cdot SE_d(i,b) > 0$; top-8 sementara selalu dipertahankan.

### Slide 5: Metodologi, Desain Eksperimen, & Mitigasi Data Leakage
- **Desain:** Eksperimen Murni Berpasangan (*Paired Controlled Experiment*) & Benchmark Komparatif. v2: 4 tugas `lukaemon/bbh` × 5 seed. v3: 6 tugas × 6 seed, test fold 40 item/seed, dengan BACS dan akuntansi biaya total (seleksi + warm-start + CMA).
- **Kontrol Mutu & Anti-Leakage:** Dalam run, 32 *Support* vs 48 *Test Fold* disjoint (`assert` irisan 0); test fold 5 seed saling lepas (240 item unik/tugas); support lintas seed dapat beririsan dan dilaporkan sebagai keterbatasan. Padding di-mask `ignore_index=-100`, waktu disinkronkan `torch.cuda.synchronize()`, dan semua metode memakai Nevergrad `CMA` eksplisit (budget 64, L1 `0.05 * mean(|w|)`) pada seluruh support. Prediksi mentah dan jejak optimasi disimpan. Komposisi memakai ruang parameter (gaya LoraHub); LoRAuter memakai ruang keluaran—perbandingan ini menjadi keterbatasan/agenda.

### Slide 6: Analysis Plan & Status Hasil
- **Status v2:** **Selesai dan dibekukan** (run `ed3b757ab0bd7b32`, 20 pasangan task-seed). H1 waktu gagal ($p=0{,}973$); H2 non-inferioritas didukung (Holm $p=0{,}00045$); H3 eliminasi didukung (Holm $p=0{,}0066$). **Status v3:** implementasi selesai, **run GPU belum dilakukan**. Artefak T4 lama (`result.zip`) tetap **usang** untuk klaim v2/v3.
- **Pilot terdahulu (RTX 5050; satu tugas, N=2):** Memberi indikasi penghematan waktu/evaluasi, tetapi terlalu sedikit pasangan untuk klaim konfirmatori; H1 nominal $p=0,0346$ tidak boleh dijadikan bukti.
- **Rencana analisis v2:** *Task-cluster bootstrap* CI, *sign-flip randomization test*, Holm untuk tiga uji primer, non-inferioritas strict EM $\delta=5,0$ poin, ringkasan per tugas, McNemar item-level sekunder, dan pelaporan GPU/artefak aktual.
- **Kriteria pelaporan:** Nyatakan estimasi, interval kepercayaan, jumlah pasangan, GPU aktual, serta hipotesis yang gagal ditolak; jangan menyebut margin EM terpenuhi sebagai bukti non-inferioritas tanpa CI/uji yang mendukung.

### Slide 7: Kesimpulan Sementara & Kontribusi yang Diuji
1. **Status bukti:** v2 sudah konfirmatori dan dibekukan, tetapi klaim efisiensi waktunya gagal. Pilot RTX 5050 (2 seed) dan arsip T4 v1 tetap eksploratif/usang. Hasil v3 belum ada.
2. **Benchmark v3:** Jalankan notebook v3 pada Colab T4 (6 tugas × 6 seed) setelah pilot pemilihan dua tugas tambahan dan pre-registrasi; simpan `results_v3` (prediksi mentah, jejak optimasi, manifest, `run_signature`), lalu laporkan efek, CI, hasil negatif, serta peak VRAM terhadap ambang pelaporan 8 GiB.
3. **Pertanyaan terbuka:** Apakah pemilihan berdasarkan loss individual adapter memprediksi kualitas komposisi? Sinyal awal dari v1 (Random Subset cepat dan mean EM tertinggi) menuntut pengujian ulang yang adil, bukan klaim kausal. Perbandingan komposisi ruang parameter vs ruang keluaran (LoRAuter) juga perlu diuji, bukan diasumsikan setara.

