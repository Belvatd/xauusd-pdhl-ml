# Dokumen Model Tahap D: Reversal vs Continuation (Kaskade 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Desain kaskade dikunci di RENCANA_EKSPLORASI_FVG Bagian 11 (commit
`9c3f4ff`). Struktur dokumen mengikuti `docs/KETENTUAN_DOKUMEN_MODEL.md`. **Data uji tidak dibuka.**
Dokumen pasangan: KLASIFIKASI_TAHAP_N.

## 0. Ringkasan

Tahap D adalah model **kedua** dalam kaskade dua tahap. Model ini menebak **arah**: di antara sentuhan
yang tidak berakhir Netral, apakah hasilnya Reversal (target 2 ATR tersentuh lebih dulu) atau
Continuation (stop 1 ATR tersentuh lebih dulu). Di kaskade, p_rev = (1 − p_N)·p_D dan
p_cont = (1 − p_N)·(1 − p_D).

| Hal | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| Event / Reversal | 991 / 298 (30,1%) | 196 / 66 (33,7%) |
| ROC-AUC [IK 95%] | **0,552** [0,510; 0,595] | 0,537 [0,444; 0,639] |
| Log loss (prior) | 0,6112 (0,6116) | 0,6436 (0,6406) |
| Balanced accuracy, ambang prior | 0,539 [0,505; 0,572] | 0,496 [0,420; 0,574] |
| Macro-F1, ambang prior | 0,515 [0,483; 0,546] | 0,482 [0,409; 0,555] |

**Inti:** tahap D **hampir tidak bisa membaca arah**.
- AUC-nya sedikit di atas 0,5 di OOF dan searah di semua lipatan, tetapi peluangnya tidak lebih baik
  daripada prior dan terlalu menyebar (slope kalibrasi 0,35–0,52).
- Di 2024 tidak berbeda dari acak.

Tahap ini adalah hambatan utama kaskade.

## 1. Data

| Hal | Isi |
|---|---|
| Run | `runs/fvg_2_1_12/` (label 2/1/12: a = 2, b = 1, T = 12, k = 0) |
| Kelas | **Reversal** (positif) vs **Continuation**. Event Netral **tidak dipakai**, baik untuk melatih maupun menilai, karena tidak punya jawaban arah |
| Dev 2016–2023 | 1.559 event bukan-Netral, Reversal 482 (30,9%) |
| Kalibrasi 2024 | 196 event bukan-Netral, Reversal 66 (33,7%) |
| Dikeluarkan | 192 event Netral dev dan 20 event Netral 2024, ditambah event yang dikeluarkan pipeline (jendela melintasi akhir pekan atau celah data) |

![Porsi Reversal per tahun](gambar/d_s01_data.png)

**Penjelasan gambar:**

- Setiap batang adalah satu tahun. Biru adalah porsi Reversal di antara event bukan-Netral, abu-abu
  Continuation. Garis titik adalah porsi Reversal dev (30,9%).
- Porsinya 25–39% per tahun: 2018 tertinggi (38,5%), 2022 terendah (25,5%).
- Pada gerak acak, peluang target 2 ATR tersentuh lebih dulu sebelum stop 1 ATR kira-kira 1/3. Porsi
  Reversal dev (30,9%) dekat dengan angka itu, jadi label ini hampir tidak bias.

## 2. Walk-Forward Pemilihan Konfigurasi

| Hal | Isi |
|---|---|
| Lipatan validasi | 2019–2023. Masing-masing dilatih pada event bukan-Netral semua tahun sebelumnya, dengan purging |
| Grid | max_depth {2, 3} × n_estimators {100, 300} × min_child_samples {20, 50} (Kunci-1) |
| Parameter teknis | LightGBM biner, learning rate 0,05, seed 20261119, deterministik |
| Aturan pemilihan | Log loss biner OOF gabungan terkecil pada event validasi bukan-Netral, toleransi seri, lalu paling sederhana |
| Pembanding | Prior lipatan: peluang Reversal konstan = porsi Reversal di data latih lipatan itu |

![Grid konfigurasi dan per lipatan](gambar/d_s02_walk_forward.png)

| Lipatan | n | Reversal di data latih | Log loss tahap D | Log loss prior | Selisih |
|---|---|---|---|---|---|
| 2019 | 195 | 32,4% | 0,5986 | 0,6065 | −0,0079 |
| 2020 | 189 | 31,6% | 0,6291 | 0,6249 | +0,0042 |
| 2021 | 205 | 31,6% | 0,6193 | 0,6209 | −0,0016 |
| 2022 | 204 | 31,5% | 0,5763 | 0,5765 | −0,0002 |
| 2023 | 198 | 30,6% | 0,6340 | 0,6341 | −0,0001 |
| **Gabungan** | 991 | | **0,6112** | 0,6123 | **−0,0011** |

**Penjelasan gambar:**

- **Panel kiri:** log loss OOF dari 8 konfigurasi. Hanya konfigurasi terpilih (**d2_n100_m50**,
  0,6112) yang sedikit di bawah prior (garis oranye, 0,6123). **Tujuh konfigurasi lain lebih buruk
  daripada prior**, dan makin kompleks makin buruk (sampai 0,647).
- **Panel kanan:** garis biru (tahap D) dan oranye (prior) hampir berimpit. Tahap D hanya jelas lebih
  baik di 2019. Di 2020 lebih buruk, dan di 2021–2023 selisihnya hampir nol.
- Hampir tidak ada pola arah yang bisa dipelajari dari fitur ini. Model yang lebih fleksibel hanya
  menghafal derau.

## 3. Model Akhir

| Hal | Isi |
|---|---|
| Konfigurasi | d2_n100_m50 (kedalaman 2, 100 pohon, minimal 50 event per daun) |
| Data latih | Event bukan-Netral seluruh dev 2016–2023: 1.559 event (482 Reversal) |
| Berkas | `model_akhir/model_D.txt`, SHA-256 142135d5…93eeaf |
| Log loss dalam-sampel vs OOF | 0,5774 vs 0,6112. Selisihnya besar dibanding keunggulan atas prior, tanda model menangkap pola latih yang tidak bertahan di luar sampel |

![Kepentingan fitur tahap D](gambar/d_s03_gain.png)

**Penjelasan gambar:**

- Batang menunjukkan porsi gain setiap fitur.
- Fitur teratas adalah **f07 momentum pendekatan (18,1%)**, lalu f06 rezim volatilitas, f03 jarak
  level–open sesi, dan a1 tren harian (masing-masing sekitar 9%). Selebihnya tersebar merata.
- Berbeda dengan tahap N yang didominasi dua fitur, sebaran gain yang merata di sini mencerminkan model
  yang mencoba banyak fitur lemah, tanpa satu pun yang kuat.

## 4. Sebaran Fitur

![Sebaran fitur numerik per kelas](gambar/d_s04a_sebaran_fitur.png)

**Penjelasan gambar:**

- Setiap panel membandingkan sebaran satu fitur pada event Reversal (biru) dan Continuation (abu-abu),
  dengan AUC satu fitur di judul panel.
- **Kotak kedua kelas hampir bertumpuk di semua fitur.** Median Reversal dan Continuation hanya selisih
  sedikit dibanding lebar sebarannya.
- Fitur dengan perbedaan terbesar pun lemah: f07 momentum pendekatan (AUC 0,447; Reversal sedikit lebih
  sering pada pendekatan yang lebih lambat) dan f08 urutan candle (0,458).

![Porsi Reversal per kategori](gambar/d_s04b_fitur_kategori.png)

**Penjelasan gambar:**

- Batang adalah porsi Reversal per kategori, dan garis titik adalah porsi Reversal dev (30,9%).
- Selisih antarkategori kecil:
  - jenis level: PDH 30,5% vs PDL 31,4%;
  - sesi: Asia 32,9%, London 32,4%, New York 25,7%;
  - hari: dari Kamis 25,8% sampai Jumat 37,1%. Jumat hanya 208 event, jadi selisih ini rentan
    kebetulan.

![AUC satu fitur](gambar/d_s04c_auc_fitur.png)

**Penjelasan gambar:**

- Titik adalah AUC satu fitur untuk membedakan Reversal dari Continuation, dan garis adalah perkiraan
  IK 95%.
- **Semua fitur berada di 0,45–0,53.** Sebagian besar IK-nya memuat 0,5.
- Tidak ada satu pun fitur yang punya kekuatan pemisah berarti. Ini konsisten dengan seluruh diagnosis
  sebelumnya.

## 5. Kalibrasi

Tahap D **tidak diberi temperature scaling** sesuai desain kaskade yang dikunci. Bagian ini
menampilkan diagnosis kalibrasi, ditambah τ deskriptif yang dipasang di 2024 hanya sebagai keterangan.

| Ukuran | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| Log loss (prior dev) | 0,6112 (0,6116) | 0,6436 (0,6406) |
| Brier (prior dev) | 0,2102 (0,2104) | 0,2249 (0,2241) |
| ECE | 0,042 | 0,132 |
| Rata-rata peluang vs porsi Reversal | 0,314 vs 0,301 | 0,307 vs 0,337 |
| Intercept; slope kalibrasi (ideal 0; 1) | −0,43; **0,52** | −0,39; **0,35** |
| τ deskriptif di 2024 | – | 1,29: log loss 0,6436 → 0,6395 (prior 0,6406) |

![Diagram reliabilitas](gambar/d_s05_kalibrasi.png)

**Penjelasan gambar:**

- Sumbu x adalah rata-rata peluang Reversal per kelompok, sumbu y porsi Reversal yang benar-benar
  terjadi.
- **Garis model jauh lebih landai daripada diagonal.** Kelompok dengan peluang Reversal tinggi
  (0,4–0,5) ternyata hanya sekitar 35% Reversal, dan kelompok dengan peluang rendah (0,2) sekitar 22%.
- Slope 0,52 (OOF) dan 0,35 (2024) berarti perbedaan peluang antar-event dilebih-lebihkan 2–3 kali
  lipat. Model terlalu yakin.
- τ = 1,29 meredam peluang dan membawa log loss 2024 sedikit di bawah prior (0,6395 vs 0,6406). Ini
  hanya memperbaiki besarnya peluang, **tidak menambah kemampuan membedakan** (AUC tetap).

## 6. Metrik Klasifikasi: distribusi kelas aktual dan kelas tebakan

Tiga cara memutuskan:

- **Argmax**: tebak Reversal bila p_D ≥ 0,5.
- **Ambang prior**: tebak Reversal bila p_D ≥ 0,309 (porsi Reversal dev). Ini identik dengan argmax
  setelah peluang dibagi prior.
- **Aturan keputusan**: aturan nilai harapan kaskade (bagian 7).

![Distribusi kelas aktual dan tebakan](gambar/d_s06_distribusi.png)

**Penjelasan gambar:**

- Biru adalah porsi event Reversal (baris "aktual") atau yang ditebak Reversal.
- **Argmax hampir tidak pernah menebak Reversal**: 2% di OOF dan 0% di 2024, karena p_D jarang di atas
  0,5.
- **Ambang prior menebak Reversal pada sekitar separuh event** (50% OOF, 51% 2024), padahal Reversal
  hanya 30–34%. Peluang tahap D berkumpul di sekitar 0,31, sehingga ambang prior membelah data hampir
  di tengah.

## 7. Metrik Klasifikasi: matriks konfusi

![Matriks konfusi argmax, ambang prior, dan aturan keputusan](gambar/d_s07_konfusi.png)

**Cara membaca:** baris adalah kelas sebenarnya dan kolom adalah tebakan atau aksi. Persentase dihitung
per baris.

| | Argmax (0,5) | Ambang prior (0,309) |
|---|---|---|
| OOF: Reversal → ditebak Reversal / Continuation | 10 / 288 | **164 / 134** |
| OOF: Continuation → ditebak Reversal / Continuation | 9 / 684 | 327 / 366 |
| 2024: Reversal → ditebak Reversal / Continuation | 0 / 66 | **33 / 33** |
| 2024: Continuation → ditebak Reversal / Continuation | 0 / 130 | 66 / 64 |

**Aturan keputusan** (kolom kanan gambar). Aturan nilai harapan kaskade dengan δ = 0,1:

| Kelas aktual | Reversal | Continuation | Tidak transaksi |
|---|---|---|---|
| OOF: Reversal (298) | **108** | 46 | 144 |
| OOF: Continuation (693) | 226 | **116** | 351 |
| 2024: Reversal (66) | **18** | 8 | 40 |
| 2024: Continuation (130) | 26 | **16** | 88 |

**Penjelasan:**

- **Argmax** hampir sama dengan "selalu Continuation".
- **Ambang prior** menangkap 55% (OOF) dan 50% (2024) event Reversal, tetapi juga salah menebak
  Reversal pada 47–51% event Continuation. Di 2024 baris Reversal dan Continuation hampir identik
  (50/50 vs 51/49), artinya **tidak ada pemisahan**.
- **Aturan keputusan:**
  - OOF: 108 dari 334 transaksi Reversal tepat (32%), dan 116 dari 162 transaksi Continuation tepat
    (72%).
  - 2024: 18 dari 44 transaksi Reversal (41%) dan 16 dari 24 transaksi Continuation (67%).
  - Titik impasnya 33% untuk Reversal dan 67% untuk Continuation, jadi transaksi Reversal OOF sedikit di
    bawah impas.

## 8. Metrik Klasifikasi: akurasi, balanced accuracy, macro-F1, weighted-F1

![Metrik keseluruhan](gambar/d_s08_metrik_keseluruhan.png)

| Metrik | OOF argmax | OOF prior [IK] | OOF mayoritas | 2024 argmax | 2024 prior [IK] | 2024 mayoritas |
|---|---|---|---|---|---|---|
| Akurasi | 0,700 | 0,535 [0,504; 0,566] | 0,699 | 0,663 | 0,495 [0,423; 0,566] | 0,663 |
| Balanced accuracy | 0,510 | 0,539 [0,505; 0,572] | 0,500 | 0,500 | 0,496 [0,420; 0,574] | 0,500 |
| Macro-F1 | 0,442 | **0,515** [0,483; 0,546] | 0,412 | 0,399 | **0,482** [0,409; 0,555] | 0,399 |
| Weighted-F1 | 0,594 | 0,554 [0,522; 0,584] | 0,576 | 0,529 | 0,509 [0,439; 0,578] | 0,529 |

**Penjelasan gambar:** batang abu-abu = argmax, biru = ambang prior, abu-abu gelap = tebakan mayoritas.
Garis hitam adalah IK 95%.

- **Akurasi dan weighted-F1** tertinggi untuk argmax dan mayoritas, karena keduanya hampir selalu menebak
  Continuation (kelas 66–70%). Ini bukan kemampuan model.
- **Balanced accuracy** ambang prior 0,539 di OOF, dengan IK yang hampir menyentuh 0,5. Di 2024 0,496,
  setara acak.
- **Macro-F1** naik dengan ambang prior (0,515 vs 0,412 mayoritas). Kenaikan ini terutama karena kelas
  Reversal mulai ditebak, bukan karena tebakannya tepat.

## 9. Metrik per kelas: presisi, recall, spesifisitas, F1

![Metrik per kelas](gambar/d_s09_per_kelas.png)

| Kelas · cara | OOF presisi | OOF recall | OOF spesifisitas | OOF F1 | 2024 presisi | 2024 recall | 2024 spesifisitas | 2024 F1 |
|---|---|---|---|---|---|---|---|---|
| Reversal · argmax | 0,526 | 0,034 | 0,987 | 0,063 | – | 0,000 | 1,000 | 0,000 |
| Continuation · argmax | 0,704 | 0,987 | 0,034 | 0,822 | 0,663 | 1,000 | 0,000 | 0,798 |
| **Reversal · prior** | **0,334** | 0,550 | 0,528 | 0,416 | **0,333** | 0,500 | 0,492 | 0,400 |
| Continuation · prior | 0,732 | 0,528 | 0,550 | 0,614 | 0,660 | 0,492 | 0,500 | 0,564 |

**Penjelasan gambar:** biru = presisi, oranye = recall, abu-abu = spesifisitas, hitam = F1, per kelas
dan cara memutuskan.

- **Presisi Reversal dengan ambang prior 0,334 (OOF) dan 0,333 (2024), tepat di titik impas transaksi
  reversal (1/3)** dan hanya sedikit di atas porsi dasar Reversal (0,30–0,34). Tebakan Reversal tahap D
  hampir tidak lebih tepat daripada menebak acak.
- **Presisi Continuation 0,66–0,73** juga hampir sama dengan porsi dasar Continuation (0,66–0,70).
- Pada ambang prior, recall dan spesifisitas kedua kelas sekitar 0,5. Itu ciri model yang memisahkan
  kelas hampir seperti lempar koin.
- Presisi Reversal argmax 0,526 (OOF) hanya dari 19 tebakan, sehingga tidak stabil (IK 0,33–0,76).

## 10. ROC-AUC dan PR-AUC per kelas

![Kurva ROC dan presisi–recall per kelas](gambar/d_s10_roc_pr.png)

| Kelas | ROC-AUC OOF [IK] | ROC-AUC 2024 [IK] | PR-AUC OOF [IK] (dasar) | PR-AUC 2024 [IK] (dasar) |
|---|---|---|---|---|
| Reversal | 0,552 [0,510; 0,595] | 0,537 [0,444; 0,639] | 0,355 [0,310; 0,405] (0,301) | 0,380 [0,280; 0,510] (0,337) |
| Continuation | 0,552 (sama) | 0,537 (sama) | 0,736 [0,700; 0,776] (0,699) | 0,690 [0,598; 0,785] (0,663) |

**Penjelasan gambar:**

- **Panel kiri (ROC):** kurva OOF dan 2024 hampir berimpit dengan diagonal.
- **Panel tengah dan kanan (presisi–recall):** kurva hampir datar di dekat garis dasar. PR-AUC hanya
  0,03–0,05 di atas porsi kelasnya.
- **Per tahun** (lihat `metrik_tahap.json`): ROC-AUC 2019 0,576; 2020 0,532; 2021 0,562; 2022 0,548;
  2023 0,542. **Semua di atas 0,5 tetapi semuanya kecil.** Arah hubungannya konsisten, kekuatannya
  hampir nol.

## Kesimpulan

1. Tahap D **hampir tidak bisa membedakan Reversal dari Continuation**. ROC-AUC 0,55 (OOF) dan 0,54
   (2024), dan semua fitur satu per satu berada di 0,45–0,53.
2. Peluangnya **tidak lebih baik daripada prior** dan **terlalu menyebar** (slope 0,35–0,52).
   Kalibrasi ulang (τ sekitar 1,3) bisa membawa log loss setara atau sedikit di bawah prior, tetapi
   tidak menambah AUC.
3. **Presisi tebakan Reversal setara titik impas transaksi (1/3).** Tanpa bantuan event Netral yang
   ditutup di akhir horizon, transaksi Reversal dari tahap D rata-rata hanya impas sebelum biaya.
4. Model yang lebih kompleks justru lebih buruk daripada prior (bagian 2). Peningkatan tahap D
   **membutuhkan informasi baru dari luar harga emas H1** (lihat rencana kategori fitur), bukan model
   yang lebih rumit.

## Lampiran: berkas

- Pelatihan dan peluang: `skrip/kaskade.py` → `kaskade_oof.csv`, `kaskade_calib.csv`,
  `model_akhir/model_D.txt`.
- Angka dan gambar dokumen: `skrip/dokumen_tahap.py` → `dokumen_tahap.json`, `gambar/d_s*.png`.
- Metrik per tahun dan ambang titik impas: `skrip/metrik_tahap.py` → `metrik_tahap.json`.
