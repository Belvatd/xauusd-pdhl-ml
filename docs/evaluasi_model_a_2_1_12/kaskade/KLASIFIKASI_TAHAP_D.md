# Metrik Klasifikasi Tahap D: Reversal vs Continuation (Kaskade 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Desain kaskade dikunci di RENCANA_EKSPLORASI_FVG Bagian 11 (commit
`9c3f4ff`). **Data:** event bukan-Netral pada OOF walk-forward 2019–2023 (991 event) dan validasi 2024
(196 event). **Data uji tidak dibuka.** Dokumen pasangan: KLASIFIKASI_TAHAP_N.

## 0. Ringkasan

| Metrik utama | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| Porsi Reversal (prevalensi) | 30,1% (298 dari 991) | 33,7% (66 dari 196) |
| ROC-AUC [IK 95%] | **0,552** [0,510; 0,595] | 0,537 [0,444; 0,639] |
| PR-AUC [IK 95%] (dasar) | 0,355 [0,310; 0,405] (0,301) | 0,380 [0,280; 0,510] (0,337) |
| Log loss (prior) | 0,6112 (0,6116) | 0,6436 (0,6406) |
| Brier skill score [IK 95%] | +0,001 [−0,022; 0,024] | −0,004 [−0,041; 0,040] |
| Slope kalibrasi (ideal 1) | **0,52** | **0,35** |
| Balanced accuracy, ambang prior [IK] | 0,539 [0,505; 0,572] | 0,496 [0,420; 0,574] |
| MCC, ambang prior [IK] | 0,072 [0,009; 0,133] | −0,007 [−0,151; 0,139] |
| Presisi Reversal, ambang prior | **0,334** | **0,333** |

**Kesimpulan singkat:**

- Tahap D **hampir tidak membedakan arah**. AUC OOF 0,552, sedikit di atas 0,5 dan searah di kelima
  tahun, tetapi efeknya sangat kecil.
- Peluangnya **tidak lebih baik daripada prior** (log loss dan Brier setara) karena **terlalu menyebar**
  (slope kalibrasi 0,35–0,52).
- Di 2024 tidak berbeda dari acak.
- Presisi Reversal pada ambang prior tepat di titik impas transaksi reversal 2/1/12 (33,3%).

## 1. Model dan data

| Hal | Isi |
|---|---|
| Peran dalam kaskade | Tahap kedua: peluang **Reversal di antara event yang tidak Netral**. Di kaskade: p_rev = (1 − p_N)·p_D dan p_cont = (1 − p_N)·(1 − p_D) |
| Fitur | 17 fitur blok A, sama dengan model A |
| Algoritma | LightGBM biner, learning rate 0,05, seed dan parameter teknis Kunci-1 |
| Data latih | **Hanya event bukan-Netral** dari tahun sebelumnya (walk-forward 2019–2023, purging). Model untuk 2024 dilatih pada seluruh event bukan-Netral dev 2016–2023 (1.559 event) |
| Data penilaian | Event bukan-Netral saja. Event Netral tidak punya jawaban "arah" dan dinilai oleh tahap N |
| Pemilihan konfigurasi | Log loss biner OOF terkecil pada event bukan-Netral |
| Kalibrasi tambahan (τ) | Tidak ada |

Log loss biner OOF tiap konfigurasi grid:

| Konfigurasi | d2_n100_m20 | **d2_n100_m50** | d2_n300_m20 | d2_n300_m50 | d3_n100_m20 | d3_n100_m50 | d3_n300_m20 | d3_n300_m50 |
|---|---|---|---|---|---|---|---|---|
| Log loss | 0,6144 | **0,6112** | 0,6235 | 0,6227 | 0,6163 | 0,6186 | 0,6422 | 0,6473 |

Log loss prior di data yang sama 0,6116. Konfigurasi terbaik hanya **0,0004** di bawah prior, dan semua
konfigurasi lain lebih buruk daripada prior. Model yang lebih kompleks makin buruk.

## 2. Cara membaca

- **Kelas positif = Reversal.**
- **Tiga ambang:**
  - **0,5**: tebak Reversal bila p_D ≥ 0,5. Setara argmax.
  - **Prior**: tebak Reversal bila p_D ≥ 0,309, yaitu porsi Reversal di antara event bukan-Netral dev.
  - **Titik impas**: tebak Reversal bila p_D ≥ 1/3. Transaksi reversal 2/1/12 (target 2 ATR, stop
    1 ATR) impas bila peluang menangnya 1/3.

  Ketiganya ambang **penilaian**, bukan aturan transaksi yang dikunci. Aturan transaksi kaskade tetap
  aturan nilai harapan (HASIL_KASKADE).
- **Pembanding:** tebakan mayoritas (selalu Continuation) untuk metrik berambang, dan peluang konstan =
  prior (0,309) untuk log loss dan Brier.
- **IK 95%:** bootstrap klaster mingguan, 1.000 ulangan.

| Metrik | Arti | Nilai acak / pembanding |
|---|---|---|
| ROC-AUC | Peluang event Reversal mendapat skor lebih tinggi daripada event Continuation | 0,5 |
| PR-AUC (average precision) | Presisi rata-rata sepanjang recall | Porsi Reversal |
| Log loss | Rata-rata −log peluang kelas yang benar | Log loss prior |
| Brier / Brier skill score | Rata-rata (p − y)². BSS = 1 − Brier/Brier prior | BSS 0 |
| ECE | Selisih rata-rata peluang dan kejadian per kelompok peluang | 0 |
| Intercept / slope kalibrasi | Regresi logistik y terhadap logit p | 0 dan 1 |
| Akurasi / balanced accuracy | Porsi benar / (recall + spesifisitas)/2 | Mayoritas / 0,5 |
| Presisi (PPV) / NPV | Benar di antara tebakan Reversal / Continuation | Prevalensi / 1 − prevalensi |
| Recall (TPR) / FNR | Reversal yang tertangkap / terlewat | |
| Spesifisitas (TNR) / FPR | Continuation yang benar / salah ditebak Reversal | |
| F1 | Rata-rata harmonik presisi dan recall | |
| Youden J | Recall + spesifisitas − 1 | 0 |
| LR+ / LR− | recall/FPR dan FNR/spesifisitas | 1 |
| Markedness | Presisi + NPV − 1 | 0 |
| Cohen's kappa / MCC | Kesesuaian di atas kebetulan / korelasi tebakan–aktual | 0 |

## 3. Sebaran peluang

![Sebaran peluang Reversal per kelas](gambar/d1_sebaran_skor.png)

Peluang Reversal berkumpul di 0,2–0,45, dan **kedua kelas hampir bertumpuk**. Event Reversal (biru)
hanya sedikit bergeser ke kanan.

## 4. Metrik tanpa ambang

| Metrik | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| ROC-AUC [IK] | **0,552** [0,510; 0,595] | 0,537 [0,444; 0,639] |
| PR-AUC [IK] | 0,355 [0,310; 0,405] | 0,380 [0,280; 0,510] |
| Dasar PR-AUC (prevalensi) | 0,301 | 0,337 |
| Log loss | 0,6112 | 0,6436 |
| Log loss prior | 0,6116 | 0,6406 |
| Selisih log loss − prior [IK] | −0,0004 [−0,012; +0,011] | +0,003 [−0,020; +0,025] |
| Brier (prior) | 0,2102 (0,2104) | 0,2249 (0,2241) |
| Brier skill score [IK] | +0,001 [−0,022; 0,024] | −0,004 [−0,041; 0,040] |
| ECE | 0,042 | 0,132 |
| Rata-rata peluang vs porsi aktual | 0,314 vs 0,301 | 0,307 vs 0,337 |
| Intercept; slope kalibrasi | −0,43; **0,52** | −0,39; **0,35** |

![Kurva ROC dan presisi–recall](gambar/d2_roc_pr.png)

![Diagram reliabilitas](gambar/d3_reliabilitas.png)

**Bacaan:**

- **ROC-AUC 0,552 di OOF**, dengan IK yang hanya sedikit di atas 0,5. **Di 2024 0,537**, dengan IK yang
  memuat 0,5. Kurva ROC hampir berimpit dengan diagonal.
- **PR-AUC hanya 0,04–0,05 di atas dasarnya.**
- **AUC di atas 0,5 tetapi log loss tidak lebih baik daripada prior.** Penyebabnya kalibrasi:
  - Slope 0,52 (OOF) dan 0,35 (2024) berarti perbedaan peluang antar-event yang diberikan model dua
    sampai tiga kali lebih besar daripada perbedaan yang sebenarnya.
  - Urutan peluangnya sedikit benar, tetapi keyakinannya berlebihan, sehingga penalti log loss
    menghapus keuntungan dari urutan.
  - Diagram reliabilitas memperlihatkan garis yang lebih landai daripada diagonal.
- Kalibrasi ulang (temperature scaling atau regresi logistik pada data validasi) bisa membawa log loss
  setara atau sedikit di bawah prior, **tetapi tidak menaikkan AUC.**

## 5. Metrik dengan ambang

**OOF 2019–2023 (n 991)**

| Metrik | Ambang 0,5 | Ambang prior (0,309) [IK] | Ambang impas (0,333) [IK] | Mayoritas |
|---|---|---|---|---|
| TP / FP / FN / TN | 10 / 9 / 288 / 684 | 164 / 327 / 134 / 366 | 131 / 255 / 167 / 438 | 0 / 0 / 298 / 693 |
| Porsi ditebak Reversal | 1,9% | 49,5% | 39,0% | 0% |
| Akurasi | 0,700 | 0,535 [0,504; 0,566] | 0,574 [0,542; 0,607] | 0,699 |
| Balanced accuracy | 0,510 | 0,539 [0,505; 0,572] | 0,536 [0,500; 0,574] | 0,500 |
| Presisi (PPV) | 0,526 | **0,334** [0,295; 0,375] | **0,339** [0,294; 0,385] | – |
| NPV | 0,704 | 0,732 [0,692; 0,770] | 0,724 [0,689; 0,761] | 0,699 |
| Recall (TPR) | 0,034 | 0,550 [0,496; 0,603] | 0,440 [0,379; 0,500] | 0,000 |
| FNR | 0,966 | 0,450 | 0,560 | 1,000 |
| Spesifisitas (TNR) | 0,987 | 0,528 [0,490; 0,567] | 0,632 [0,597; 0,669] | 1,000 |
| FPR | 0,013 | 0,472 | 0,368 | 0,000 |
| F1 | 0,063 | 0,416 [0,376; 0,457] | 0,383 [0,333; 0,429] | 0,000 |
| Youden J | 0,021 | 0,078 [0,010; 0,145] | 0,072 [0,000; 0,148] | 0,000 |
| LR+ / LR− | 2,58 / 0,98 | 1,17 / 0,85 | 1,20 / 0,89 | – / 1,00 |
| Markedness | 0,230 | 0,066 | 0,063 | – |
| Cohen's kappa | 0,028 | 0,066 [0,008; 0,122] | 0,066 [0,000; 0,135] | 0,000 |
| MCC | 0,069 | 0,072 [0,009; 0,133] | 0,067 [0,000; 0,138] | 0,000 |

**Validasi 2024 (n 196)**

| Metrik | Ambang 0,5 | Ambang prior (0,309) [IK] | Ambang impas (0,333) [IK] | Mayoritas |
|---|---|---|---|---|
| TP / FP / FN / TN | 0 / 0 / 66 / 130 | 33 / 66 / 33 / 64 | 27 / 38 / 39 / 92 | 0 / 0 / 66 / 130 |
| Porsi ditebak Reversal | 0% | 50,5% | 33,2% | 0% |
| Akurasi | 0,663 | 0,495 [0,423; 0,566] | 0,607 [0,541; 0,672] | 0,663 |
| Balanced accuracy | 0,500 | 0,496 [0,420; 0,574] | 0,558 [0,484; 0,634] | 0,500 |
| Presisi (PPV) | – | **0,333** [0,236; 0,442] | 0,415 [0,283; 0,567] | – |
| NPV | 0,663 | 0,660 [0,567; 0,753] | 0,702 [0,637; 0,777] | 0,663 |
| Recall (TPR) | 0,000 | 0,500 [0,381; 0,623] | 0,409 [0,304; 0,520] | 0,000 |
| FNR | 1,000 | 0,500 | 0,591 | 1,000 |
| Spesifisitas (TNR) | 1,000 | 0,492 [0,411; 0,575] | 0,708 [0,628; 0,783] | 1,000 |
| FPR | 0,000 | 0,508 | 0,292 | 0,000 |
| F1 | 0,000 | 0,400 [0,300; 0,505] | 0,412 [0,298; 0,526] | 0,000 |
| Youden J | 0,000 | −0,008 [−0,159; 0,147] | 0,117 [−0,032; 0,269] | 0,000 |
| LR+ / LR− | – / 1,00 | 0,99 / 1,02 | 1,40 / 0,84 | – / 1,00 |
| Markedness | – | −0,007 | 0,118 | – |
| Cohen's kappa | 0,000 | −0,007 [−0,141; 0,133] | 0,117 [−0,032; 0,267] | 0,000 |
| MCC | 0,000 | −0,007 [−0,151; 0,139] | 0,117 [−0,032; 0,270] | 0,000 |

![Matriks konfusi](gambar/d4_konfusi.png)

**Bacaan:**

- **Ambang 0,5 hampir tidak pernah menebak Reversal**: 19 event OOF, 0 di 2024. Akurasinya sama dengan
  "selalu Continuation".
- **Ambang prior dan titik impas** menebak Reversal pada sekitar 33–50% event.
  - Di OOF semua metrik kesesuaian sedikit di atas nol: Youden J 0,07–0,08, MCC sekitar 0,07, LR+
    sekitar 1,2. IK-nya hampir menyentuh nol.
  - Di 2024, ambang prior memberi hasil acak (MCC −0,007, LR+ 0,99). Ambang impas sedikit positif
    (MCC 0,117), tetapi IK-nya memuat nol.
- **Presisi Reversal 0,33–0,34 di OOF**, praktis sama dengan titik impas 1/3. Kalau semua tebakan
  Reversal tahap D ditransaksikan dengan target 2 ATR dan stop 1 ATR, hasil rata-ratanya sekitar impas
  sebelum biaya.
- LR+ 2,58 di ambang 0,5 (OOF) tampak tinggi, tetapi hanya dari 19 tebakan. Itu tidak stabil.

## 6. Metrik menurut ambang

![Metrik menurut ambang, OOF](gambar/d5_metrik_ambang.png)

Balanced accuracy datar di sekitar 0,50–0,54 untuk semua ambang. Tidak ada ambang yang memberi
pemisahan berarti. Lonjakan presisi di atas 0,5 berasal dari segelintir event dan tidak bermakna.

## 7. Konsistensi per tahun (OOF) dan 2024

| Tahun | n | Reversal | ROC-AUC | PR-AUC | Log loss (prior) | Balanced acc. (prior) | MCC (prior) | Presisi | Recall |
|---|---|---|---|---|---|---|---|---|---|
| 2019 | 195 | 57 | 0,576 | 0,432 | 0,5986 (0,6049) | 0,547 | 0,085 | 0,330 | 0,579 |
| 2020 | 189 | 60 | 0,532 | 0,386 | 0,6291 (0,6251) | 0,509 | 0,016 | 0,326 | 0,467 |
| 2021 | 205 | 64 | 0,562 | 0,363 | 0,6193 (0,6209) | 0,556 | 0,105 | 0,358 | 0,609 |
| 2022 | 204 | 52 | 0,548 | 0,277 | 0,5763 (0,5748) | 0,552 | 0,090 | 0,294 | 0,577 |
| 2023 | 198 | 65 | 0,542 | 0,355 | 0,6340 (0,6338) | 0,536 | 0,068 | 0,362 | 0,523 |
| 2024 | 196 | 66 | 0,537 | 0,380 | 0,6436 (0,6406) | 0,496 | −0,007 | 0,333 | 0,500 |

![ROC-AUC per tahun](gambar/d6_auc_tahun.png)

**Bacaan:**

- AUC **di atas 0,5 di semua tahun** (0,53–0,58), jadi arah hubungannya konsisten.
- Log loss hanya mengalahkan prior di 2019 dan 2021. Di 2020, 2022, 2023, dan 2024 sedikit lebih buruk
  atau setara.
- Sinyal urutan ada tetapi sangat kecil, dan peluangnya tidak cukup terkalibrasi untuk berguna sebagai
  peluang.

## 8. Kesimpulan

1. Tahap D adalah **hambatan utama** kaskade. Kemampuannya membedakan Reversal dari Continuation hanya
   sedikit di atas acak (AUC 0,54–0,55) dan tidak terkonfirmasi di 2024.
2. Peluang tahap D **terlalu menyebar** (slope 0,35–0,52). Kalibrasi ulang bisa memperbaiki log loss,
   tetapi tidak menambah kemampuan membedakan.
3. Pada ambang yang relevan untuk transaksi (titik impas 1/3), presisi Reversal sekitar 0,34 (OOF).
   Tanpa bantuan event Netral, transaksi reversal dari tahap D rata-rata hanya impas sebelum biaya.
4. Semua cara memperbaiki model sudah dicoba di eksplorasi sebelumnya: model fleksibel, tuning
   bersarang, fitur FVG, market structure, transformasi fitur, dan 26 calon fitur dari harga emas.
   Peningkatan tahap D **membutuhkan informasi baru dari luar harga emas H1** (makro, positioning,
   kejutan berita, volume futures; lihat rencana kategori fitur), bukan model yang lebih rumit.

## Lampiran: berkas

- Peluang: `kaskade_oof.csv` dan `kaskade_calib.csv` (kolom p_D).
- Skrip: `skrip/kaskade.py` (pelatihan) dan `skrip/metrik_tahap.py` (metrik dan gambar).
- Angka: `metrik_tahap.json`.
- Ambang prior memakai porsi Reversal di antara event bukan-Netral seluruh dev untuk OOF dan 2024.
