# Dokumen Model Tahap N: Netral vs Bukan-Netral (Kaskade 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Desain kaskade dikunci di RENCANA_EKSPLORASI_FVG Bagian 11 (commit
`9c3f4ff`). Struktur dokumen mengikuti `docs/KETENTUAN_DOKUMEN_MODEL.md`. **Data uji tidak dibuka.**
Dokumen pasangan: KLASIFIKASI_TAHAP_D.

## 0. Ringkasan

Tahap N adalah model **pertama** dalam kaskade dua tahap. Model ini menebak apakah sebuah sentuhan
PDH/PDL akan berakhir **Netral**, yaitu tidak menyentuh target 2 ATR maupun stop 1 ATR dalam 12 candle
H1. Peluangnya menjadi p_net, dan sisanya (1 − p_N) dibagi oleh tahap D menjadi peluang Reversal dan
Continuation.

| Hal | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| Event / Netral | 1.100 / 109 (9,9%) | 216 / 20 (9,3%) |
| ROC-AUC [IK 95%] | **0,691** [0,634; 0,738] | **0,765** [0,648; 0,870] |
| Log loss (prior) | **0,3023** (0,3237) | **0,2736** (0,3101) |
| Balanced accuracy, ambang prior | 0,637 [0,587; 0,685] | 0,702 [0,590; 0,796] |
| Macro-F1, ambang prior | 0,499 [0,470; 0,528] | 0,535 [0,464; 0,605] |

**Inti:** tahap N membedakan Netral secara **nyata dan stabil**. Model ini lebih baik daripada prior
di setiap lipatan dan di 2024, dengan kalibrasi yang baik. Presisi tebakan Netral masih rendah
(0,16–0,18), dan ambang 0,5 tidak pernah menebak Netral.

## 1. Data

| Hal | Isi |
|---|---|
| Run | `runs/fvg_2_1_12/` (label 2/1/12: a = 2, b = 1, T = 12, k = 0) |
| Kelas | **Netral** (positif) vs **bukan-Netral** (Reversal + Continuation) |
| Dev 2016–2023 | 1.751 event, Netral 192 (11,0%) |
| Kalibrasi 2024 | 216 event, Netral 20 (9,3%) |
| Dikeluarkan | Event yang jendela 12 candle-nya melintasi akhir pekan atau celah data (aturan pipeline tesis) |

![Porsi Netral per tahun](gambar/n_s01_data.png)

**Penjelasan gambar:**

- Setiap batang adalah satu tahun. Bagian hijau adalah porsi event Netral, bagian abu-abu bukan-Netral,
  dan angka di atas batang adalah jumlah event.
- Garis titik adalah porsi Netral dev (11,0%).
- Porsi Netral cukup stabil, 10–14% per tahun, kecuali 2023 (7%) dan 2024 (9%).
- Kelasnya sangat tidak seimbang: sekitar 1 dari 9 event. Ini menentukan cara membaca metrik di
  bagian 6–10.

## 2. Walk-Forward Pemilihan Konfigurasi

| Hal | Isi |
|---|---|
| Lipatan validasi | 2019, 2020, 2021, 2022, 2023. Masing-masing dilatih pada semua tahun dev sebelumnya, dengan purging event yang jendela labelnya melewati batas lipatan |
| Grid | max_depth {2, 3} × n_estimators {100, 300} × min_child_samples {20, 50} (Kunci-1) |
| Parameter teknis | LightGBM biner, learning rate 0,05, seed 20261119, deterministik |
| Aturan pemilihan | Log loss biner OOF gabungan terkecil, toleransi seri, lalu konfigurasi paling sederhana |
| Pembanding | Prior lipatan: peluang Netral konstan = porsi Netral di data latih lipatan itu |

![Grid konfigurasi dan per lipatan](gambar/n_s02_walk_forward.png)

| Lipatan | n | Netral di data latih | Log loss tahap N | Log loss prior | Selisih |
|---|---|---|---|---|---|
| 2019 | 219 | 12,7% | 0,3255 | 0,3472 | −0,0217 |
| 2020 | 215 | 12,3% | 0,3491 | 0,3688 | −0,0197 |
| 2021 | 227 | 12,3% | 0,3047 | 0,3215 | −0,0168 |
| 2022 | 227 | 11,8% | 0,3085 | 0,3294 | −0,0209 |
| 2023 | 212 | 11,6% | 0,2215 | 0,2572 | −0,0357 |
| **Gabungan** | 1.100 | | **0,3023** | 0,3251 | **−0,0228** |

**Penjelasan gambar:**

- **Panel kiri:** log loss OOF dari 8 konfigurasi. Batang hijau adalah yang terpilih (**d2_n100_m50**,
  0,3023), dan garis oranye adalah prior. Konfigurasi dengan 300 pohon lebih buruk (0,309–0,326), tanda
  overfitting. Semua konfigurasi dengan 100 pohon berada di bawah prior.
- **Panel kanan:** log loss per lipatan. Garis hijau (tahap N) selalu di bawah garis oranye (prior).
  Tahap N **lebih baik daripada prior di kelima lipatan**.

## 3. Model Akhir

| Hal | Isi |
|---|---|
| Konfigurasi | d2_n100_m50 (kedalaman 2, 100 pohon, minimal 50 event per daun) |
| Data latih | Seluruh dev 2016–2023, 1.751 event (192 Netral) |
| Berkas | `model_akhir/model_N.txt`, SHA-256 23339f17…484802 |
| Log loss dalam-sampel vs OOF | 0,2861 vs 0,3023 (dalam-sampel selalu lebih optimistis) |

![Kepentingan fitur tahap N](gambar/n_s03_gain.png)

**Penjelasan gambar:**

- Batang menunjukkan porsi *gain*, yaitu seberapa besar setiap fitur menurunkan log loss ketika dipakai
  membelah pohon.
- Dua fitur mendominasi: **f06 rezim volatilitas (27,4%)** dan **f08 urutan candle sesi (19,8%)**,
  disusul d1 body D-1 (8,4%) dan d2 wick D-1 (7,2%).
- Ini masuk akal: Netral berarti harga tidak bergerak cukup jauh dalam 12 jam. Fitur yang menentukan
  adalah tingkat volatilitas dan waktu sentuhan (berapa jam yang tersisa di sesi).
- Jenis level (f01), sapuan dua sisi (a6), dan momentum (f07) hampir tidak dipakai.

## 4. Sebaran Fitur

![Sebaran fitur numerik per kelas](gambar/n_s04a_sebaran_fitur.png)

**Penjelasan gambar:**

- Setiap panel membandingkan sebaran satu fitur pada event Netral (hijau) dan bukan-Netral (abu-abu).
  Kotak adalah kuartil, garis tengah median, dan AUC satu fitur tertulis di judul panel.
- Perbedaan paling jelas ada di **f06 rezim volatilitas** (Netral lebih tinggi, AUC 0,658) dan **f02
  rentang D-1** (Netral lebih tinggi, AUC 0,603).
- Fitur bentuk candle seperti c1, c2, dan d2 lebih kecil pada event Netral (AUC 0,45–0,46).

![Porsi Netral per kategori](gambar/n_s04b_fitur_kategori.png)

**Penjelasan gambar:**

- Batang adalah porsi Netral di setiap kategori, dan garis titik adalah porsi Netral dev.
- **Sesi London** jauh lebih jarang Netral (5%) dibanding Asia (10%) dan New York (16%).
- **Senin** lebih sering Netral (17%), **Jumat** paling jarang (7%).
- Hari ketika sisi seberang sudah tersentuh (a6) lebih sering Netral (20% vs 10%).

![AUC satu fitur](gambar/n_s04c_auc_fitur.png)

**Penjelasan gambar:**

- Titik adalah AUC jika fitur itu dipakai sendirian untuk membedakan Netral, dan garis adalah perkiraan
  IK 95%. Diurutkan dari yang paling jauh dari 0,5.
- Hanya f06 dan f02 yang jelas jauh dari 0,5. Fitur lain berada di 0,45–0,55.
- Model menggabungkan banyak fitur lemah ditambah dua fitur sedang, sehingga AUC modelnya (0,69) lebih
  tinggi daripada fitur terbaik sendirian (0,66).

## 5. Kalibrasi

Tahap N **tidak diberi temperature scaling** sesuai desain kaskade yang dikunci. Bagian ini
menampilkan diagnosis kalibrasi, ditambah τ deskriptif yang dipasang di 2024 hanya sebagai keterangan
dan tidak diterapkan pada metrik.

| Ukuran | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| Log loss (prior dev) | 0,3023 (0,3237) | 0,2736 (0,3101) |
| Brier (prior dev) | 0,0850 (0,0894) | 0,0772 (0,0843) |
| ECE | 0,024 | 0,048 |
| Rata-rata peluang vs porsi Netral | 0,116 vs 0,099 | 0,112 vs 0,093 |
| Intercept; slope kalibrasi (ideal 0; 1) | −0,17; **1,01** | 0,43; 1,37 |
| τ deskriptif di 2024 | – | 0,87: log loss 0,2736 → 0,2699 |

![Diagram reliabilitas](gambar/n_s05_kalibrasi.png)

**Penjelasan gambar:**

- Sumbu x adalah rata-rata peluang Netral dalam setiap kelompok, sumbu y porsi Netral yang benar-benar
  terjadi. Titik di diagonal berarti peluangnya tepat.
- **OOF:** titik mengikuti diagonal, dengan slope 1,01. Peluang tahap N bisa dibaca apa adanya.
- **2024:** model sedikit terlalu hati-hati (slope 1,37). τ = 0,87 sedikit menajamkan peluang dan
  menurunkan log loss 0,004. Dengan hanya 20 event Netral, perbedaan ini belum bermakna.

## 6. Metrik Klasifikasi: distribusi kelas aktual dan kelas tebakan

Tiga cara memutuskan dipakai di bagian 6–10:

- **Argmax**: tebak Netral bila p_N ≥ 0,5.
- **Ambang prior**: tebak Netral bila p_N ≥ 0,110 (porsi Netral dev). Ini identik dengan argmax
  setelah peluang dibagi prior.
- **Aturan keputusan**: aturan nilai harapan kaskade (bagian 7).

![Distribusi kelas aktual dan tebakan](gambar/n_s06_distribusi.png)

**Penjelasan gambar:**

- Setiap baris adalah satu batang 100%. Hijau adalah porsi event yang Netral (baris "aktual") atau
  yang ditebak Netral (baris lainnya).
- **Argmax menebak Netral pada 0% event**, karena tidak ada p_N ≥ 0,5.
- **Ambang prior menebak Netral pada 41% (OOF) dan 38% (2024) event**, sekitar empat kali porsi Netral
  sebenarnya (9–10%). Ambang ini sengaja menebak Netral lebih sering supaya sebagian besar event Netral
  tertangkap.

## 7. Metrik Klasifikasi: matriks konfusi

![Matriks konfusi argmax, ambang prior, dan aturan keputusan](gambar/n_s07_konfusi.png)

**Cara membaca:** baris adalah kelas sebenarnya dan kolom adalah tebakan atau aksi. Persentase dihitung
per baris.

| | Argmax (0,5) | Ambang prior (0,110) |
|---|---|---|
| OOF: Netral → ditebak Netral / bukan | 0 / 109 | **72 / 37** |
| OOF: bukan-Netral → ditebak Netral / bukan | 0 / 991 | 383 / 608 |
| 2024: Netral → ditebak Netral / bukan | 0 / 20 | **15 / 5** |
| 2024: bukan-Netral → ditebak Netral / bukan | 0 / 196 | 68 / 128 |

**Aturan keputusan** (kolom kanan gambar). Aturan nilai harapan kaskade dengan δ = 0,1 memakai
p_net = p_N, p_rev = (1 − p_N)·p_D, dan p_cont = (1 − p_N)·(1 − p_D). Aksinya: transaksi Reversal,
transaksi Continuation, atau tidak transaksi.

| Kelas aktual | Reversal | Continuation | Tidak transaksi |
|---|---|---|---|
| OOF: Netral (109) | 33 | 11 | 65 |
| OOF: bukan-Netral (991) | 334 | 162 | 495 |
| 2024: Netral (20) | 4 | 3 | 13 |
| 2024: bukan-Netral (196) | 44 | 24 | 128 |

**Penjelasan:**

- **Argmax** sama dengan "selalu bukan-Netral". Kolom Netral kosong.
- **Ambang prior** menangkap 66% (OOF) dan 75% (2024) event Netral, dengan imbalan 39% dan 35% event
  bukan-Netral ikut ditebak Netral.
- **Aturan keputusan** tidak punya aksi "Netral". Sekitar 60% event Netral berakhir tidak
  ditransaksikan (65 dari 109), lebih tinggi daripada event bukan-Netral (50%). Peluang Netral yang
  tinggi menurunkan E kedua aksi sehingga sering di bawah δ.

## 8. Metrik Klasifikasi: akurasi, balanced accuracy, macro-F1, weighted-F1

![Metrik keseluruhan](gambar/n_s08_metrik_keseluruhan.png)

| Metrik | OOF argmax | OOF prior [IK] | OOF mayoritas | 2024 argmax | 2024 prior [IK] | 2024 mayoritas |
|---|---|---|---|---|---|---|
| Akurasi | 0,901 | 0,618 [0,590; 0,646] | 0,901 | 0,907 | 0,662 [0,587; 0,730] | 0,907 |
| Balanced accuracy | 0,500 | **0,637** [0,587; 0,685] | 0,500 | 0,500 | **0,702** [0,590; 0,796] | 0,500 |
| Macro-F1 | 0,474 | **0,499** [0,470; 0,528] | 0,474 | 0,476 | **0,535** [0,464; 0,605] | 0,476 |
| Weighted-F1 | 0,854 | 0,695 [0,671; 0,718] | 0,854 | 0,863 | 0,733 [0,674; 0,787] | 0,863 |

**Penjelasan gambar:** batang abu-abu = argmax, hijau = ambang prior, abu-abu gelap = tebakan mayoritas.
Garis hitam adalah IK 95%.

- **Akurasi dan weighted-F1** didominasi kelas bukan-Netral (90%). Keduanya paling tinggi untuk argmax
  dan mayoritas, padahal keduanya tidak pernah menebak Netral. Untuk kelas sekecil ini, kedua metrik
  itu menyesatkan.
- **Balanced accuracy** (rata-rata recall kedua kelas) dan **macro-F1** (rata-rata F1 kedua kelas)
  memberi bobot sama pada Netral. Keduanya hanya naik dengan ambang prior: balanced accuracy 0,64–0,70
  dibanding 0,50 untuk mayoritas.

## 9. Metrik per kelas: presisi, recall, spesifisitas, F1

![Metrik per kelas](gambar/n_s09_per_kelas.png)

| Kelas · cara | OOF presisi | OOF recall | OOF spesifisitas | OOF F1 | 2024 presisi | 2024 recall | 2024 spesifisitas | 2024 F1 |
|---|---|---|---|---|---|---|---|---|
| Netral · argmax | – | 0,000 | 1,000 | 0,000 | – | 0,000 | 1,000 | 0,000 |
| bukan-Netral · argmax | 0,901 | 1,000 | 0,000 | 0,948 | 0,907 | 1,000 | 0,000 | 0,951 |
| **Netral · prior** | **0,158** | **0,661** | 0,614 | **0,255** | **0,181** | **0,750** | 0,653 | **0,291** |
| bukan-Netral · prior | 0,943 | 0,614 | 0,661 | 0,743 | 0,962 | 0,653 | 0,750 | 0,778 |

**Penjelasan gambar:** setiap kelompok batang adalah satu kelas dengan satu cara memutuskan.
Biru = presisi, oranye = recall, abu-abu = spesifisitas, hitam = F1.

- **Presisi Netral 0,16–0,18:** dari tebakan Netral, hanya sekitar 1 dari 6 yang benar. Tetap 1,6–2
  kali porsi dasar Netral (9–10%).
- **Recall Netral 0,66–0,75:** dua pertiga sampai tiga perempat event Netral tertangkap.
- **Presisi bukan-Netral (NPV) 0,94–0,96:** kalau model bilang "bukan Netral", 94–96% benar.
- F1 Netral rendah (0,26–0,29) karena presisinya rendah. Ini batas alami untuk kelas yang hanya 10%.

## 10. ROC-AUC dan PR-AUC per kelas

![Kurva ROC dan presisi–recall per kelas](gambar/n_s10_roc_pr.png)

| Kelas | ROC-AUC OOF [IK] | ROC-AUC 2024 [IK] | PR-AUC OOF [IK] (dasar) | PR-AUC 2024 [IK] (dasar) |
|---|---|---|---|---|
| Netral | 0,691 [0,634; 0,738] | 0,765 [0,648; 0,870] | **0,218** [0,159; 0,292] (0,099) | **0,248** [0,139; 0,430] (0,093) |
| bukan-Netral | 0,691 (sama) | 0,765 (sama) | 0,949 [0,933; 0,962] (0,901) | 0,965 [0,934; 0,987] (0,907) |

**Penjelasan gambar:**

- **Panel kiri (ROC):** kurva makin jauh di atas diagonal, makin baik model mengurutkan. Pada model
  biner, ROC-AUC kedua kelas selalu sama.
- **Panel tengah dan kanan (presisi–recall):** garis titik adalah dasar (porsi kelas).
  - PR-AUC Netral **2,2–2,7 kali dasarnya**: di antara event yang paling "Netral" menurut model, porsi
    Netral sekitar dua kali rata-rata.
  - PR-AUC bukan-Netral 0,95–0,97, sedikit di atas dasar 0,90–0,91.
- **Per tahun** (lihat `metrik_tahap.json`): ROC-AUC 2019 0,676; 2020 0,663; 2021 0,655; 2022 0,695;
  2023 0,803. **Semua di atas 0,65**, jadi kemampuan membaca Netral stabil.

## Kesimpulan

1. Tahap N punya kemampuan **nyata dan stabil** untuk menebak apakah harga akan menyentuh salah satu
   barrier dalam 12 jam:
   - ROC-AUC 0,69 (OOF) dan 0,77 (2024);
   - lebih baik daripada prior di setiap lipatan;
   - kalibrasi OOF sangat baik.
2. Penggeraknya adalah **volatilitas dan waktu sentuhan** (f06, f08, f02), bukan bentuk candle.
3. Kemampuannya **sedang**. Presisi Netral 0,16–0,18 berarti sebagian besar tebakan Netral salah.
   Fitur yang khusus menjelaskan besar gerakan, seperti jadwal berita dan volatilitas tersirat, berpotensi
   meningkatkannya.
4. **Ambang 0,5 tidak berguna** untuk kelas sekecil ini. Ambang prior lebih tepat untuk menilai
   kemampuan. Dalam transaksi, tahap N tetap dipakai lewat aturan nilai harapan, bukan ambang.

## Lampiran: berkas

- Pelatihan dan peluang: `skrip/kaskade.py` → `kaskade_oof.csv`, `kaskade_calib.csv`,
  `model_akhir/model_N.txt`.
- Angka dan gambar dokumen: `skrip/dokumen_tahap.py` → `dokumen_tahap.json`, `gambar/n_s*.png`.
- Metrik per tahun dan ambang tambahan: `skrip/metrik_tahap.py` → `metrik_tahap.json`.
