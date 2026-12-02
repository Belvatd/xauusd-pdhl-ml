# Metrik Klasifikasi Model Kaskade: Tahap N dan Tahap D (label 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Desain kaskade dikunci di RENCANA_EKSPLORASI_FVG Bagian 11 (commit
`9c3f4ff`). **Data:** OOF walk-forward 2019–2023 dan validasi 2024. **Data uji tidak dibuka.**

## 0. Ringkasan

Kaskade terdiri dari **dua model biner** yang dilatih terpisah dengan 17 fitur blok A:

| | Tahap N | Tahap D |
|---|---|---|
| Tugas | Netral vs bukan-Netral | Reversal vs Continuation |
| Event yang dinilai | Semua event (OOF 1.100, 2024: 216) | Hanya event bukan-Netral (OOF 991, 2024: 196) |
| Porsi kelas positif | Netral 9,9% (OOF), 9,3% (2024) | Reversal 30,1% (OOF), 33,7% (2024) |
| Konfigurasi | d2_n100_m50 | d2_n100_m50 |
| **ROC-AUC OOF [IK 95%]** | **0,691 [0,634; 0,738]** | **0,552 [0,510; 0,595]** |
| ROC-AUC 2024 | 0,765 [0,648; 0,870] | 0,537 [0,444; 0,639] |
| Log loss vs prior (OOF) | 0,3023 vs 0,3237: **lebih baik** (IK selisih di bawah 0) | 0,6112 vs 0,6116: **setara** (IK memuat 0) |
| Brier skill score OOF | +0,049 [0,012; 0,082] | +0,001 [−0,022; 0,024] |
| Kalibrasi (slope; ideal 1) | 1,01: baik | 0,52: peluang **terlalu menyebar** |
| Balanced accuracy, ambang prior (OOF / 2024) | **0,637 / 0,702** | 0,539 / 0,496 |
| MCC, ambang prior (OOF / 2024) | 0,166 / 0,240 | 0,072 / −0,007 |

Ringkasnya:

- **Tahap N bekerja.** Model ini membedakan Netral secara konsisten di setiap tahun (AUC 0,66–0,80),
  peluangnya terkalibrasi baik, dan lebih baik daripada prior.
- **Tahap D lemah.** AUC-nya sedikit di atas 0,5 di OOF (0,552) dan searah di setiap tahun OOF, tetapi
  log loss-nya tidak lebih baik daripada prior, peluangnya terlalu menyebar, dan di 2024 tidak berbeda
  dari acak.

## 1. Cara membaca

- **Dua model, dua tugas.**
  - Tahap N dinilai pada semua event.
  - Tahap D dinilai **hanya pada event yang benar-benar bukan Netral**, karena hanya itu tugasnya. Di
    kaskade, tahap D tetap memberi peluang untuk semua event, lalu digabung:
    p_rev = (1 − p_N)·p_D.
- **Dua jenis metrik.**
  - *Tanpa ambang* (ROC-AUC, PR-AUC, log loss, Brier, kalibrasi) menilai peluang secara langsung.
  - *Dengan ambang* (akurasi, presisi, recall, F1, kappa, MCC) menilai tebakan ya/tidak, yang
    bergantung pada ambang yang dipilih.
- **Dua ambang.**
  - **0,5**: tebak positif bila peluangnya ≥ 0,5. Ini setara argmax pada model biner.
  - **Prior**: tebak positif bila peluangnya ≥ porsi kelas positif di dev (Netral 0,110; Reversal di
    antara bukan-Netral 0,309). Ini setara dengan argmax terkoreksi prior di laporan tiga kelas.
- **Pembanding.**
  - Untuk metrik dengan ambang: tebakan **mayoritas** (selalu negatif).
  - Untuk log loss dan Brier: **peluang konstan = prior dev**.
- **IK 95%** dihitung dengan bootstrap klaster mingguan (1.000 ulangan), karena event dalam minggu yang
  sama tidak saling bebas.

## A. Tahap N: Netral vs bukan-Netral

### A.1 Sebaran peluang

![Sebaran peluang Netral per kelas](gambar/n1_sebaran_skor.png)

Peluang Netral dari model jarang melebihi 0,4, karena Netral hanya sekitar 10% data. Event yang
sebenarnya Netral (hijau) jelas bergeser ke kanan dibanding event bukan-Netral (abu-abu). Pergeseran
inilah yang diukur AUC.

### A.2 Metrik tanpa ambang

| Metrik | OOF 2019–2023 | Validasi 2024 | Arti |
|---|---|---|---|
| ROC-AUC [IK] | **0,691** [0,634; 0,738] | **0,765** [0,648; 0,870] | Peluang sebuah event Netral mendapat skor lebih tinggi daripada event bukan-Netral (0,5 = acak) |
| PR-AUC / AP [IK] | 0,218 [0,159; 0,292] | 0,248 [0,139; 0,430] | Presisi rata-rata sepanjang recall. Dasarnya = porsi Netral (0,099 / 0,093). Model 2,2–2,7 kali dasar |
| Log loss (prior) | 0,3023 (0,3237) | 0,2736 (0,3101) | Lebih kecil lebih baik. Selisih vs prior: OOF −0,021 [−0,034; −0,008], 2024 −0,037 [−0,064; −0,009] |
| Brier (prior) | 0,0850 (0,0894) | 0,0772 (0,0843) | Rata-rata (p − y)². Lebih kecil lebih baik |
| Brier skill score [IK] | +0,049 [0,012; 0,082] | +0,084 [0,000; 0,153] | 1 − Brier/Brier prior. > 0 = lebih baik daripada prior |
| ECE | 0,024 | 0,048 | Selisih rata-rata peluang dan kejadian per kelompok. Mendekati 0 = terkalibrasi |
| Rata-rata peluang vs porsi aktual | 0,116 vs 0,099 | 0,112 vs 0,093 | Sedikit melebih-lebihkan Netral |
| Kalibrasi (intercept; slope) | −0,17; **1,01** | 0,43; 1,37 | Ideal 0 dan 1. Slope < 1 = terlalu menyebar, > 1 = terlalu rapat |

![Kurva ROC dan presisi–recall tahap N](gambar/n2_roc_pr.png)

![Diagram reliabilitas tahap N](gambar/n3_reliabilitas.png)

**Bacaan:**

- Semua metrik tanpa ambang menunjukkan tahap N **lebih baik daripada prior**, dan IK-nya tidak memuat
  nol.
- Kalibrasinya baik: slope OOF 1,01 dan titik-titik reliabilitas dekat diagonal.
- Di 2024, slope 1,37 dengan hanya 20 event Netral. Itu terlalu sedikit untuk menyimpulkan perubahan.

### A.3 Metrik dengan ambang

| Metrik | OOF ambang 0,5 | OOF ambang prior [IK] | OOF mayoritas | 2024 ambang 0,5 | 2024 ambang prior [IK] | 2024 mayoritas |
|---|---|---|---|---|---|---|
| TP / FP / FN / TN | 0 / 0 / 109 / 991 | 72 / 383 / 37 / 608 | 0 / 0 / 109 / 991 | 0 / 0 / 20 / 196 | 15 / 68 / 5 / 128 | 0 / 0 / 20 / 196 |
| Akurasi | 0,901 | 0,618 [0,590; 0,646] | 0,901 | 0,907 | 0,662 [0,587; 0,730] | 0,907 |
| Balanced accuracy | 0,500 | **0,637** [0,587; 0,685] | 0,500 | 0,500 | **0,702** [0,590; 0,796] | 0,500 |
| Presisi (PPV) | – | 0,158 [0,125; 0,193] | – | – | 0,181 [0,106; 0,259] | – |
| NPV | 0,901 | 0,943 | 0,901 | 0,907 | 0,962 | 0,907 |
| Recall (sensitivitas) | 0,000 | **0,661** [0,565; 0,750] | 0,000 | 0,000 | **0,750** [0,550; 0,923] | 0,000 |
| Spesifisitas | 1,000 | 0,614 [0,582; 0,645] | 1,000 | 1,000 | 0,653 [0,577; 0,725] | 1,000 |
| F1 | 0,000 | 0,255 [0,207; 0,301] | 0,000 | 0,000 | 0,291 [0,182; 0,396] | 0,000 |
| Cohen's kappa | 0,000 | 0,114 [0,069; 0,156] | 0,000 | 0,000 | 0,167 [0,069; 0,273] | 0,000 |
| MCC | 0,000 | **0,166** [0,102; 0,224] | 0,000 | 0,000 | **0,240** [0,111; 0,364] | 0,000 |

![Matriks konfusi tahap N](gambar/n4_konfusi.png)

![Metrik menurut ambang, tahap N](gambar/n5_metrik_ambang.png)

**Bacaan:**

- **Ambang 0,5 tidak pernah menebak Netral.** Tidak ada event yang peluang Netralnya ≥ 0,5. Akurasi
  0,90 hanya sama dengan "selalu bukan-Netral". Inilah contoh kenapa akurasi menyesatkan untuk kelas
  kecil.
- **Dengan ambang prior (0,110)**, model menangkap 66% event Netral (OOF) dan 75% (2024). Presisinya
  0,16–0,18, sekitar 1,6–2 kali porsi dasar Netral. Balanced accuracy 0,64–0,70 dan MCC 0,17–0,24,
  dengan IK jauh dari nol.
- Kurva metrik menurut ambang menunjukkan balanced accuracy tertinggi di sekitar ambang prior. Ambang
  terbaik tidak dipilih dari kurva ini, karena itu tuning pasca-hoc.

### A.4 Konsistensi per tahun

![ROC-AUC tahap N per tahun](gambar/n6_auc_tahun.png)

AUC tahap N **di atas 0,65 di setiap tahun** (2019: 0,676; 2020: 0,663; 2021: 0,655; 2022: 0,695;
2023: 0,803; 2024: 0,765). Kemampuan membaca Netral stabil.

## B. Tahap D: Reversal vs Continuation (event bukan-Netral)

### B.1 Sebaran peluang

![Sebaran peluang Reversal per kelas](gambar/d1_sebaran_skor.png)

Peluang Reversal berkumpul di 0,2–0,45, dan **kedua kelas hampir bertumpuk**. Event Reversal (biru)
hanya sedikit bergeser ke kanan.

### B.2 Metrik tanpa ambang

| Metrik | OOF 2019–2023 | Validasi 2024 | Arti |
|---|---|---|---|
| ROC-AUC [IK] | **0,552** [0,510; 0,595] | 0,537 [0,444; 0,639] | 0,5 = acak. OOF sedikit di atas 0,5, sedangkan 2024 memuat 0,5 |
| PR-AUC / AP [IK] | 0,355 [0,310; 0,405] | 0,380 [0,280; 0,510] | Dasar = porsi Reversal (0,301 / 0,337). Model hanya sedikit di atas dasar |
| Log loss (prior) | 0,6112 (0,6116) | 0,6436 (0,6406) | Selisih vs prior: OOF −0,0004 [−0,012; +0,011], 2024 +0,003 [−0,020; +0,025]. **Tidak lebih baik daripada prior** |
| Brier (prior) | 0,2102 (0,2104) | 0,2249 (0,2241) | Setara prior |
| Brier skill score [IK] | +0,001 [−0,022; 0,024] | −0,004 [−0,041; 0,040] | Sekitar nol |
| ECE | 0,042 | 0,132 | 2024 kurang terkalibrasi |
| Rata-rata peluang vs porsi aktual | 0,314 vs 0,301 | 0,307 vs 0,337 | |
| Kalibrasi (intercept; slope) | −0,43; **0,52** | −0,39; **0,35** | Slope jauh di bawah 1: peluang terlalu menyebar (terlalu yakin) |

![Kurva ROC dan presisi–recall tahap D](gambar/d2_roc_pr.png)

![Diagram reliabilitas tahap D](gambar/d3_reliabilitas.png)

**Bacaan:**

- Ada pola yang tampak bertentangan: **AUC di atas 0,5, tetapi log loss tidak lebih baik daripada
  prior.** Penjelasannya ada di kalibrasi.
  - Slope 0,52 berarti perbedaan peluang antar-event yang diberikan model kira-kira dua kali lebih besar
    daripada perbedaan yang sebenarnya.
  - Urutannya sedikit benar (AUC 0,552), tetapi besarnya peluang dilebih-lebihkan, sehingga keuntungan
    dari urutan habis oleh penalti log loss untuk tebakan yang terlalu yakin.
- Diagram reliabilitas memperlihatkan hal yang sama: garisnya lebih landai daripada diagonal.

### B.3 Metrik dengan ambang

| Metrik | OOF ambang 0,5 | OOF ambang prior [IK] | OOF mayoritas | 2024 ambang 0,5 | 2024 ambang prior [IK] | 2024 mayoritas |
|---|---|---|---|---|---|---|
| TP / FP / FN / TN | 10 / 9 / 288 / 684 | 164 / 327 / 134 / 366 | 0 / 0 / 298 / 693 | 0 / 0 / 66 / 130 | 33 / 66 / 33 / 64 | 0 / 0 / 66 / 130 |
| Akurasi | 0,700 | 0,535 [0,504; 0,566] | 0,699 | 0,663 | 0,495 [0,423; 0,566] | 0,663 |
| Balanced accuracy | 0,510 | 0,539 [0,505; 0,572] | 0,500 | 0,500 | 0,496 [0,420; 0,574] | 0,500 |
| Presisi (PPV) | 0,526 | **0,334** [0,295; 0,375] | – | – | 0,333 [0,236; 0,442] | – |
| NPV | 0,704 | 0,732 | 0,699 | 0,663 | 0,660 | 0,663 |
| Recall | 0,034 | 0,550 [0,496; 0,603] | 0,000 | 0,000 | 0,500 [0,381; 0,623] | 0,000 |
| Spesifisitas | 0,987 | 0,528 [0,490; 0,567] | 1,000 | 1,000 | 0,492 [0,411; 0,575] | 1,000 |
| F1 | 0,063 | 0,416 [0,376; 0,457] | 0,000 | 0,000 | 0,400 [0,300; 0,505] | 0,000 |
| Cohen's kappa | 0,028 | 0,066 [0,008; 0,122] | 0,000 | 0,000 | −0,007 [−0,141; 0,133] | 0,000 |
| MCC | 0,069 | 0,072 [0,009; 0,133] | 0,000 | 0,000 | −0,007 [−0,151; 0,139] | 0,000 |

![Matriks konfusi tahap D](gambar/d4_konfusi.png)

![Metrik menurut ambang, tahap D](gambar/d5_metrik_ambang.png)

**Bacaan:**

- **Ambang 0,5 hampir tidak pernah menebak Reversal**: 19 dari 991 event OOF, dan 0 di 2024.
- **Dengan ambang prior (0,309):**
  - OOF: balanced accuracy 0,539 dan MCC 0,072, sedikit di atas nol dengan IK yang hampir menyentuh nol.
  - 2024: kembali ke tingkat acak (0,496; MCC −0,007).
- **Presisi Reversal pada ambang prior adalah 0,334 (OOF) dan 0,333 (2024), tepat di titik impas
  transaksi reversal 2/1/12 (33,3%).** Kalau semua tebakan Reversal tahap D ditransaksikan, rata-rata
  hasilnya sekitar impas sebelum biaya, kecuali bantuan dari event Netral yang ditutup di akhir horizon.

### B.4 Konsistensi per tahun

![ROC-AUC tahap D per tahun](gambar/d6_auc_tahun.png)

AUC tahap D **di atas 0,5 pada kelima tahun OOF** (0,532–0,576), tetapi setiap tahun selisihnya kecil
dan IK per tahun lebar. Di 2024 nilainya 0,537 dengan IK yang memuat 0,5. Arahnya konsisten, tetapi
efeknya sangat kecil.

## C. Perbandingan dan kesimpulan

| Aspek | Tahap N | Tahap D |
|---|---|---|
| Kemampuan mengurutkan (ROC-AUC) | Sedang (0,69–0,77), stabil per tahun | Sangat lemah (0,54–0,55), di 2024 tidak berbeda dari acak |
| Lebih baik daripada prior (log loss, Brier) | Ya, IK tidak memuat nol | Tidak |
| Kalibrasi | Baik (slope sekitar 1) | Terlalu menyebar (slope 0,35–0,52) |
| Ambang 0,5 | Tidak berguna (tidak pernah menebak Netral) | Hampir tidak pernah menebak Reversal |
| Ambang prior | Balanced accuracy 0,64–0,70, MCC 0,17–0,24 | Balanced accuracy 0,50–0,54, presisi tepat di titik impas |

1. **Kemampuan model ada di tahap N (besar gerakan), bukan di tahap D (arah).** Ini menegaskan temuan
   seluruh eksplorasi: fitur blok A membaca apakah harga akan bergerak cukup jauh dalam 12 jam, tetapi
   hampir tidak membaca ke mana.
2. **Tahap D punya tanda arah yang sangat kecil di OOF** (AUC 0,552, searah di semua tahun), tetapi
   belum cukup untuk mengalahkan prior dalam log loss, dan 2024 tidak mengonfirmasinya.
3. **Peluang tahap D perlu dikalibrasi ulang kalau mau dipakai.** Contohnya dengan temperature scaling
   atau recalibration logistik di data validasi. Itu bisa memperbaiki log loss, tetapi tidak akan
   menaikkan AUC.
4. Karena tahap D lemah, gabungan kaskade tidak mengalahkan model A tiga kelas (lihat HASIL_KASKADE).

## Lampiran: pemeriksaan dan berkas

- Peluang tahap N dan D berasal dari skrip kaskade yang dijalankan ulang. Hasil `kaskade.json` identik
  dengan run sebelumnya, dan berkas 2024 (`kaskade_calib.csv`) ditambahkan tanpa mengubah angka.
- Ambang prior memakai porsi kelas seluruh dev 2016–2023 untuk OOF dan 2024. Porsi per lipatan sedikit
  berbeda, tetapi pengaruhnya kecil.
- Skrip metrik: `skrip/metrik_tahap.py`. Angka: `metrik_tahap.json`. Gambar: `gambar/n*.png` dan
  `gambar/d*.png`.
