# Analisis Hasil v3 — Budget-Aware Composition Selection

**Run:** `8aaf2580bbf314c0` · **GPU:** Tesla T4 · **Tanggal artefak:** 16 Desember 2026  
**Sumber:** arsip v3 yang diberikan, terutama `main_experiment_v3.csv`, `summary_table_v3.csv`, `per_task_summary_v3.csv`, `summary_v3.json`, dan prediksi mentah.

## Ringkasan

v3 menghasilkan indikasi yang menjanjikan untuk efisiensi komputasi: rata-rata BACS memakai 1.476 evaluasi total dan 36,19 detik per pasangan tugas-seed, dibandingkan 2.656 evaluasi dan 44,35 detik untuk Full Evaluation. BACS juga mencatat strict EM rata-rata 47,71%, dibandingkan 45,49% untuk Full. Namun hasil ini **belum menunjukkan bukti konfirmatori yang kuat** bahwa BACS lebih cepat secara umum, dan hipotesis bahwa BACS lebih akurat dalam mempertahankan kandidat Top-8 daripada Successive Halving tidak didukung.

Alasan utama kehati-hatian ialah struktur data: 36 pasangan pengamatan tersarang di enam tugas. Arsip asli mengoreksi Holm atas p-value tingkat pasangan seed, meskipun tugas adalah klaster dan analisis juga menghitung p-value tingkat tugas. Untuk inferensi utama di sini, enam rerata tugas dipakai sebagai unit sign-flip, lalu tiga uji primer dikoreksi dengan Holm. Ini lebih konservatif dan sejalan dengan ketergantungan yang dinyatakan dalam desain. Angka p seed-pair tetap tersedia di JSON arsip, tetapi tidak dipakai sebagai bukti inferensial.

## Hasil deskriptif

Rerata dihitung dari 36 pasangan `(task, seed)`. Waktu adalah waktu adaptasi (seleksi + warm-start + optimasi), tidak termasuk pembuatan prediksi test.

| Kebijakan | Evaluasi seleksi | Warm-start | Evaluasi optimizer | Evaluasi total | Waktu total (detik) | Strict EM (%) | Error eliminasi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Evaluation | 2.048,0 | 64,0 | 544,0 | 2.656,0 | 44,35 | 45,49 | 0,0000 |
| **BACS (v3)** | **829,3** | **64,0** | **583,1** | **1.476,4** | **36,19** | **47,71** | **0,0347** |
| Successive Halving | 1.024,0 | 64,0 | 525,3 | 1.613,3 | 40,73 | 46,81 | 0,0313 |
| Random Subset | 0,0 | 64,0 | 567,1 | 631,1 | 11,42 | 44,86 | 0,8819 |
| Staged confidence-bound (Bonferroni) | 1.558,2 | 64,0 | 474,7 | 2.096,9 | 65,90 | 47,92 | 0,0000 |

BACS mengurangi evaluasi total **44,4%** dan waktu adaptasi rata-rata **18,4%** dibanding Full dalam run ini. Perbedaan strict EM mentahnya **+2,22 poin persentase**. Random Subset tetap menjadi pilihan tercepat, tetapi membuang rata-rata 88,2% dari adapter Top-8 referensi Full; BACS bukan kebijakan tercepat dan juga bukan kebijakan dengan rerata strict EM tertinggi (Staged confidence-bound sedikit lebih tinggi, dengan waktu jauh lebih lama). Hasil ini lebih tepat dibaca sebagai trade-off biaya–kualitas, bukan kemenangan menyeluruh satu metode.

## Uji primer dengan unit klaster tugas

Rerata enam tugas menjadi unit pada sign-flip eksak (`2^6` kemungkinan). Holm diterapkan pada tiga p-value tersebut. Interval bootstrap klaster 90%/95% yang tercantum memakai enam klaster; karena jumlahnya kecil, interval ini juga tidak presisi.

| Hipotesis | Selisih rerata BACS − pembanding | 95% CI bootstrap klaster | p eksak tingkat tugas | p Holm tingkat tugas | Keputusan |
|---|---:|---:|---:|---:|---|
| H1: waktu BACS < Full | −8,16 detik | [−14,48; −1,54] | 0,0625 | 0,1250 | **Tidak didukung** setelah Holm |
| H2: strict EM non-inferior terhadap Full, δ = 5 poin | +2,22 poin | [+0,42; +4,24] | 0,015625 untuk selisih + margin | 0,046875 | **Didukung tipis** pada analisis enam tugas; batas bawah CI 90% mentah +0,69 poin, di atas −5 |
| H3: error eliminasi BACS < SH | +0,00347 (lebih tinggi pada BACS) | [−0,02431; +0,02431] | 0,6875 | 0,6875 | **Tidak didukung** |

H1 menunjukkan arah dan interval bootstrap yang menguntungkan BACS, tetapi sign-flip eksak hanya memiliki enam unit dan menghasilkan p = 0,0625; setelah Holm p = 0,125. Karena itu kami tidak menyebut H1 signifikan. H2 melewati ambang Holm dengan selisih kecil (`p = 0,046875`) dan interval non-inferioritas 90% memenuhi margin yang ditentukan. Kesimpulan ini bersyarat pada enam tugas yang diuji, bukan bukti generalisasi ke populasi semua tugas. H3 berlawanan sedikit dengan arah hipotesis: error eliminasi BACS 3,47%, sedangkan SH 3,13%; perbedaannya kecil dan tidak signifikan.

## Perbaikan analisis dan provenance

- Notebook awal menyimpan p-value dari 36 pasangan seed dan enam rerata tugas, tetapi Holm untuk hasil primer diterapkan pada tiga p-value seed-pair. Karena seed berada di dalam tugas dan support lintas seed dapat beririsan, perlakuan 36 pasangan sebagai unit independen berisiko mengecilkan ketidakpastian. Skrip `scripts/reanalyze_v3_clusters.py` mengulang analisis primer pada enam rerata tugas dan menyimpan hasilnya di `docs/results-v3-reanalysis.json`.
- Sumber kode analisis notebook juga telah diperbaiki agar Holm primer menggunakan p-value enam rerata tugas. Arsip eksperimen yang diberikan tidak diubah; laporan reanalisis dapat direproduksi langsung dari ZIP.
- Rencana analisis menyebut hierarchical bootstrap, tetapi artefak v3 yang tersedia hanya menunjukkan cluster bootstrap. Hierarchical bootstrap tidak diklaim sebagai hasil yang sudah dijalankan.
- Konfigurasi mencatat batas total 4.096 evaluasi, tetapi pemakaian aktual lebih rendah dan tidak sama antarkebijakan karena CMA berhenti dini. Perbandingan ini menguji batas/anggaran maksimum yang sama, **bukan** biaya realisasi yang identik.
- Arsip mencatat `git_commit: null`, sehingga hubungan tepat antara kode yang dijalankan dan commit Git tidak dapat diverifikasi hanya dari metadata run. Ringkasan mencatat model, dataset, versi paket, fingerprint, hash manifest adapter, GPU dan seed; ini membantu reproduksibilitas tetapi tidak menggantikan commit kode.
- Peak alokasi VRAM maksimum yang tercatat adalah 4.402 MB (sekitar 4,30 GiB), di bawah ambang pelaporan 8.192 MB. Ambang tersebut bukan limit yang ditegakkan; kartu T4 dilaporkan memiliki sekitar 14,56 GiB.
- Enam tugas BBH, satu model dasar, satu pustaka adapter, satu GPU dan satu pengukuran waktu per pasangan masih membatasi generalisasi. Test fold saling lepas dalam tiap tugas; support dapat beririsan dengan test seed lain. Error eliminasi mengukur kesesuaian dengan Top-8 Full, bukan kualitas oracle komposisi.
- Template pre-registrasi yang ada masih memiliki tanggal, commit, nama dan tanda tangan kosong. File pilot pemilihan tugas juga perlu disertakan untuk menguatkan urutan waktu pemilihan. Karena itu dokumen ini menyebut hipotesis sebagai protokol yang terdokumentasi, bukan preregistrasi bertanda waktu yang sepenuhnya dapat diverifikasi.

## Penilaian kesiapan publikasi

**Untuk tugas praktikum:** isi dan artefak eksperimen sudah memadai untuk menyelesaikan portofolio, selama status analisis, peer-review, dan provenance yang belum lengkap tetap dinyatakan jujur.

**Untuk jurnal SINTA:** v3 memberi hasil yang layak dikembangkan menjadi naskah, tetapi paket ini belum cukup untuk menjanjikan kesiapan SINTA 2. Sebelum pengajuan, prioritasnya adalah mengunci dan mengarsipkan analisis klaster, melengkapi provenance/pilot, menambah replikasi pengukuran waktu dan cakupan tugas atau model, memeriksa izin/lisensi, memperkuat sintesis literatur, dan meminta review substantif dari pembimbing/kolaborator. Target SINTA 3 mungkin lebih realistis setelah revisi dan pemilihan jurnal yang sesuai, tetapi tidak ada peringkat yang bisa dijamin hanya dari satu benchmark.
