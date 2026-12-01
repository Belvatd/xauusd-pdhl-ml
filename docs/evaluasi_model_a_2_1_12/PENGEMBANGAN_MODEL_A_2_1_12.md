# Pengembangan Model A dengan Label 2/1/12

**Sifat:** EKSPLORATIF, pasca-hoc (rencana: RENCANA_EKSPLORASI_FVG Bagian 10, dikunci di commit
`42aad00` sebelum walk-forward).
**Model:** LightGBM tiga kelas, 17 fitur blok A.
**Label:** target reversal 2 ATR, stop 1 ATR, horizon 12 candle H1, keputusan di close candle sentuhan
(k = 0).
**Data:** pengembangan (dev) 2016–2023 dan validasi/kalibrasi 2024. **Data uji 2025–Juli 2026 tidak
dibuka.**

## 0. Ringkasan

| Tahap | Hasil utama |
|---|---|
| 1. Pelabelan | 1.751 event dev: Reversal 27,5%, Continuation 61,5%, Netral 11,0%. Netral separuh dari label 2/1/8 (21%) karena horizonnya lebih panjang |
| 2. Walk-forward | Konfigurasi terpilih **d2_n100_m50**. Log loss OOF 0,8514, lebih baik daripada B0 (0,8768) dan B1 (0,8760) di **5 dari 5** lipatan |
| 3. Model akhir | Dilatih sekali pada 1.751 event dev, 300 pohon. Fitur terpakai terbanyak: f06 rezim volatilitas (21%) dan f08 urutan candle sesi (14%) |
| 4. Kalibrasi | τ = 0,9825, hampir tidak mengubah peluang. Log loss 2024 0,8539 vs B0 0,8913 |
| 5. Aturan keputusan (δ = 0,1) | OOF: 360 Reversal, 196 Continuation, 544 tidak transaksi, +0,039R per event (IK 95% −0,009 s.d. +0,092). 2024: +0,081R per event (IK −0,033 s.d. +0,21). **Keduanya belum berbeda nyata dari nol** |
| 6. Klasifikasi | Argmax hampir selalu Continuation (97–99%), sehingga balanced accuracy 0,33 dan MCC sekitar 0. AUC Netral 0,70 (OOF) dan 0,75 (2024). **AUC arah 0,557 (IK 0,516–0,598) di OOF**, di 2024 0,565 (IK 0,467–0,663) |

Bacaan singkat:

- Model 2/1/12 mengalahkan pembanding di log loss, dan keunggulan itu terutama datang dari Netral.
- AUC arah OOF adalah yang tertinggi dari tiga skema label (2/1/8: 0,528; 1/1/12: 0,538) dan satu-satunya
  yang IK-nya jelas tidak memuat 0,5. Efeknya kecil, dan 2024 belum bisa mengonfirmasinya karena IK-nya
  lebar.
- Aturan keputusan positif di OOF dan 2024, tetapi IK-nya masih memuat nol.

## 1. Pelabelan data 2/1/12

Label dihitung ulang dengan pipeline data yang sama dengan tesis, hanya T yang diganti dari 8 ke 12.
Bar dan sesi H1 identik (SHA-256) dengan run tesis. Event valid sama dengan run 1/1/12, karena jendela
12 candle lebih sering melintasi akhir pekan sehingga lebih banyak event dikeluarkan daripada di 2/1/8
(1.841 event).

| Bagian | Event | Reversal | Continuation | Netral |
|---|---|---|---|---|
| Dev 2016–2023 | 1.751 | 482 (27,5%) | 1.077 (61,5%) | 192 (11,0%) |
| Kalibrasi 2024 | 216 | 66 (30,6%) | 130 (60,2%) | 20 (9,3%) |
| Uji 2025–2026 | 330 | tidak dihitung | tidak dihitung | tidak dihitung |

![Sebaran label per skema dan per tahun](gambar/p01_label.png)

- **Netral turun dari 21% menjadi 11%.** Dengan 12 jam, harga lebih sering sempat menyentuh salah satu
  barrier. Kelas yang sebelumnya menjadi sumber keunggulan model A ikut mengecil.
- Di antara event yang menyentuh barrier, **30,9% Reversal** (IK 28,7–33,3%). Pada gerak acak, angka
  ini sekitar 33,3% (b/(a + b)). Artinya label ini tidak bias ke reversal.
- Porsi per tahun cukup stabil: Reversal 23–34%, Netral 7–14%.
- 15 event dev (0,9%) menyentuh kedua barrier dalam satu candle dan dilabeli Continuation (aturan
  konservatif tesis).

## 2. Walk-forward untuk memilih konfigurasi GB

Grid dan aturan pemilihan sama dengan tesis:

- grid: max_depth {2, 3} × n_estimators {100, 300} × min_child_samples {20, 50};
- lipatan validasi 2019–2023, masing-masing dilatih pada semua tahun sebelumnya;
- konfigurasi dengan log loss OOF gabungan terkecil dipilih.

![Grid konfigurasi dan perbandingan per lipatan](gambar/p02_walk_forward.png)

| Tahun | n | Model A | B0 | B1 | A − B0 |
|---|---|---|---|---|---|
| 2019 | 219 | 0,8545 | 0,8872 | 0,8865 | −0,0327 |
| 2020 | 215 | 0,8963 | 0,9182 | 0,9172 | −0,0218 |
| 2021 | 227 | 0,8675 | 0,8822 | 0,8815 | −0,0148 |
| 2022 | 227 | 0,8277 | 0,8475 | 0,8441 | −0,0197 |
| 2023 | 212 | 0,8106 | 0,8494 | 0,8516 | −0,0389 |
| **Gabungan** | 1.100 | **0,8514** | 0,8768 | 0,8760 | **−0,0254** |

- **d2_n100_m50** terpilih (0,8514), sama dengan model A 2/1/8. Model yang lebih dalam atau dengan lebih
  banyak pohon justru lebih buruk (0,86–0,91), tanda overfitting.
- Model A lebih baik daripada B0 dan B1 **di setiap lipatan**. Selisihnya (−0,025) separuh dari model
  A 2/1/8 (−0,051), sejalan dengan Netral yang juga separuh.
- B0 = porsi kelas data latih. B1 = porsi kelas menurut wick penolakan ≥ θ.
- Catatan teknis: judul laporan ablation otomatis di folder run masih menulis "label 2/1/8". Itu teks
  tetap di kode yang hash-nya tersegel dan tidak diubah; angka di dalamnya memakai label 2/1/12.

## 3. Model akhir

| Hal | Isi |
|---|---|
| Konfigurasi | max_depth 2, n_estimators 100, min_child_samples 50 (parameter lain sesuai Kunci-1) |
| Data latih | Seluruh dev 2016–2023, 1.751 event, purging 0 event |
| Pohon | 300 (100 iterasi × 3 kelas) |
| Berkas | model_A.txt, SHA-256 9e778a22…f8699d (manifest model akhir) |

Fitur yang paling banyak dipakai (porsi gain):

| Fitur | Gain | Fitur | Gain |
|---|---|---|---|
| f06 rezim volatilitas | 20,7% | a1 tren harian 5 | 6,8% |
| f08 urutan candle sesi | 14,4% | d2 wick D-1 | 5,6% |
| f07 momentum pendekatan | 7,7% | f02 rentang D-1 | 5,6% |
| f03 jarak level–open sesi | 7,2% | f09 posisi close | 4,6% |
| d1 body D-1 | 6,8% | f01, a6, f04 | < 1% masing-masing |

Polanya sama dengan model 2/1/8: fitur **waktu dan volatilitas** paling banyak dipakai. Fitur jenis
level (f01), sapuan dua sisi (a6), dan sesi (f04) hampir tidak dipakai.

## 4. Kalibrasi (validasi 2024)

Peluang model diskalakan dengan temperature scaling: p = softmax(z / τ). τ dicari dengan meminimalkan
log loss di 2024 (golden section).

| Prediktor (2024, n 216) | Log loss | Brier | ECE Reversal | ECE Continuation | ECE Netral |
|---|---|---|---|---|---|
| Model A sebelum τ | 0,8540 | 0,5244 | 0,037 | 0,035 | 0,034 |
| **Model A sesudah τ = 0,9825** | **0,8539** | 0,5247 | 0,039 | 0,027 | 0,026 |
| B0 | 0,8913 | 0,5372 | 0,030 | 0,013 | 0,017 |
| B1 | 0,8958 | 0,5409 | 0,057 | 0,049 | 0,017 |

![Reliabilitas 2024 sebelum dan sesudah τ](gambar/p03_kalibrasi.png)

- **τ hampir 1**, jadi model sudah terkalibrasi baik tanpa penyesuaian. Selisih log loss sebelum dan
  sesudah hanya 0,0001.
- Di 2024 model A lebih baik daripada B0 sebesar 0,037 log loss, lebih besar daripada di OOF.
- Kurva reliabilitas Netral mengikuti diagonal. Kurva Reversal naik-turun karena hanya 216 event yang
  dibagi ke 5 kelompok.
- Gladi alur pembukaan data uji yang dijalankan pada 2024 memberi log loss **0,853932, sama persis**
  dengan catatan model akhir. Alur siap dipakai bila data uji kelak dibuka.

## 5. Aturan keputusan

Peluang yang sudah dikalibrasi diubah menjadi nilai harapan (dalam R) untuk tiap aksi:

- **E_rev = p_rev · a/b − p_cont + p_net · m_rev** = 2·p_rev − p_cont + 0,559·p_net
- **E_cont = p_cont · b/a − p_rev + p_net · m_cont** = 0,5·p_cont − p_rev − 0,279·p_net

Aksi dengan E tertinggi diambil bila E ≥ δ. Bila tidak, tidak ada transaksi. δ utama 0,1.

m_rev = +0,559 adalah rata-rata R transaksi reversal pada 192 event Netral dev. Ketika tidak ada barrier
yang tersentuh dalam 12 jam, harga rata-rata sudah bergerak 0,56 ATR ke arah reversal. Nilainya hampir
sama dengan 2/1/8 (0,563). m_cont = −m_rev · b/a.

### 5.1 Contoh perhitungan (validasi 2024)

| Event | p (rev; cont; net) | E_rev | E_cont | Keputusan δ = 0,1 | Hasil |
|---|---|---|---|---|---|
| 2024-09-17, PDL | 0,367; 0,541; 0,092 | 0,734 − 0,541 + 0,052 = **+0,245** | 0,270 − 0,367 − 0,026 = −0,122 | **Reversal** | Reversal: +2R |
| 2024-10-01, PDH | 0,177; 0,764; 0,058 | 0,355 − 0,764 + 0,033 = −0,377 | 0,382 − 0,177 − 0,016 = **+0,188** | **Continuation** | Reversal: −1R |
| 2024-02-08, PDL | 0,321; 0,655; 0,024 | 0,641 − 0,655 + 0,013 = −0,001 | 0,328 − 0,321 − 0,007 = +0,0005 | **Tidak transaksi** (keduanya < 0,1) | Reversal (terlewat) |

Contoh pertama memperlihatkan hal yang sama dengan model 2/1/8. Continuation adalah kelas paling mungkin
(54%), tetapi Reversal dipilih karena imbal hasilnya 2:1 dan titik impasnya hanya 33,3%.

### 5.2 Hasil aturan keputusan

R kotor tanpa biaya. Tidak transaksi = 0R. IK 95% dihitung dengan bootstrap klaster mingguan.

| Strategi | OOF: Rev / Cont / tidak | OOF: R per event [IK] | OOF: R per transaksi | 2024: Rev / Cont / tidak | 2024: R per event [IK] | 2024: R per transaksi |
|---|---|---|---|---|---|---|
| SM δ = 0 | 553 / 547 / 0 | +0,046 [−0,017; 0,110] | +0,046 | 88 / 128 / 0 | +0,092 [−0,098; 0,280] | +0,092 |
| **SM δ = 0,1** | **360 / 196 / 544** | **+0,039 [−0,009; 0,092]** | **+0,076** | **44 / 37 / 135** | **+0,081 [−0,033; 0,210]** | **+0,216** |
| SM δ = 0,2 | 211 / 35 / 854 | +0,036 [0,001; 0,075] | +0,161 | 23 / 3 / 190 | +0,065 [0,008; 0,131] | +0,542 |
| SM δ = 0,3 | 114 / 1 / 985 | +0,014 [−0,013; 0,043] | +0,137 | 11 / 0 / 205 | +0,038 [−0,003; 0,086] | +0,751 |
| S0 selalu Reversal | 1.100 / 0 / 0 | −0,038 [−0,108; 0,037] | −0,038 | 216 / 0 / 0 | +0,068 [−0,123; 0,256] | +0,068 |
| S1 Reversal bila wick ≥ θ | 103 / 0 / 997 | +0,009 [−0,015; 0,034] | +0,099 | 22 / 0 / 194 | −0,027 [−0,085; 0,033] | −0,261 |
| S2 selalu Continuation | 0 / 1.100 / 0 | +0,019 [−0,019; 0,054] | +0,019 | 0 / 216 / 0 | −0,034 [−0,128; 0,062] | −0,034 |

![R per event menurut strategi](gambar/p04_aturan_keputusan.png)

Ketepatan transaksi SM δ = 0,1 dibanding titik impasnya:

| Jenis transaksi | OOF tepat | Titik impas | 2024 tepat |
|---|---|---|---|
| Reversal | 111/360 = **30,8%** | 33,3% | 19/44 = 43,2% |
| Continuation | 139/196 = **70,9%** | 66,7% | 19/37 = 51,4% |

OOF per tahun (SM δ = 0,1), dalam R per event:

| | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|
| R per event | +0,103 | +0,072 | +0,036 | **−0,064** | +0,051 |

Bacaan:

- **Aturan utama (δ = 0,1) positif di OOF dan 2024, tetapi IK keduanya memuat nol.** Belum bisa
  disimpulkan bahwa aturan ini menghasilkan R positif.
- Di OOF, ketepatan transaksi Reversal 30,8%, sedikit **di bawah** titik impas 33,3%. R positifnya
  ditopang transaksi Continuation (70,9% > 66,7%) dan event Netral yang ditutup di akhir horizon.
- 4 dari 5 tahun OOF positif. 2022 negatif.
- δ = 0,2 punya IK yang tidak memuat nol di OOF dan 2024. Namun δ itu bukan aturan utama yang dikunci,
  dan memilihnya sesudah melihat hasil adalah pemilihan pasca-hoc. Dengan hanya 26 transaksi di 2024,
  angka itu sangat rentan.
- Pembanding sederhana (selalu Reversal, selalu Continuation, aturan wick) berada di sekitar nol dengan
  tanda yang berganti antara OOF dan 2024.

## 6. Metrik evaluasi klasifikasi

Ada tiga cara mengubah peluang menjadi tebakan kelas:

- **Argmax:** kelas dengan peluang tertinggi.
- **Argmax terkoreksi prior:** peluang dibagi porsi kelas di dev (27,5% / 61,5% / 11,0%) sebelum
  dicari yang tertinggi. Cara ini menguji apakah model menaikkan peluang kelas kecil di atas porsi
  dasarnya.
- **Aturan keputusan** dari Bagian 5.

IK 95% dihitung dengan bootstrap klaster mingguan (1.000 ulangan).

### 6.1 Distribusi tebakan

![Kelas aktual dan kelas tebakan argmax](klasifikasi/k01_distribusi_aktual_prediksi.png)

Argmax menebak Continuation untuk **97% event OOF dan 99% event 2024**. Peluang Continuation hampir
selalu yang tertinggi, karena kelas ini 61,5% data dan model tidak cukup yakin untuk mengalahkannya.
Inilah sebabnya banyak metrik argmax terlihat buruk, walau log loss model lebih baik daripada
pembanding.

### 6.2 Metrik keseluruhan

| Metrik | OOF argmax [IK] | OOF prior | OOF mayoritas | 2024 argmax [IK] | 2024 prior | 2024 mayoritas |
|---|---|---|---|---|---|---|
| Akurasi | 0,616 [0,590; 0,645] | 0,365 | 0,630 | 0,606 [0,535; 0,681] | 0,435 | 0,602 |
| Balanced accuracy | 0,333 [0,324; 0,343] | 0,443 | 0,333 | 0,338 [0,333; 0,352] | 0,511 | 0,333 |
| Macro-F1 | 0,274 [0,257; 0,293] | 0,347 | 0,258 | 0,262 [0,234; 0,297] | 0,411 | 0,250 |
| Weighted-F1 | 0,493 | 0,387 | 0,487 | 0,464 | 0,459 | 0,452 |
| Cohen's kappa | −0,008 [−0,030; 0,017] | 0,067 | 0 | 0,021 [0,000; 0,063] | 0,148 | 0 |
| MCC | −0,018 [−0,070; 0,040] | 0,078 | 0 | 0,084 [0,000; 0,168] | 0,164 | 0 |

![Metrik keseluruhan](klasifikasi/k06_metrik_keseluruhan.png)

- **Akurasi argmax (0,616) di bawah tebakan mayoritas (0,630).** Akurasi menyesatkan bila satu kelas
  dominan, jadi tidak dipakai untuk menilai model ini.
- **Balanced accuracy** adalah rata-rata recall per kelas, dan bernilai 0,333 kalau tebakannya selalu
  satu kelas. Argmax tepat di angka itu. Sesudah koreksi prior naik ke 0,443 (OOF) dan 0,511 (2024),
  artinya model memang menggeser peluang ke arah yang benar, hanya tidak cukup jauh untuk mengalahkan
  Continuation.
- **Kappa dan MCC** mengukur kesesuaian di atas kebetulan (0 = setara kebetulan). Argmax OOF sekitar 0.
  Versi koreksi prior 0,07–0,16, kecil tetapi positif.

### 6.3 Metrik per kelas

| Kelas | n | Tebakan argmax | Presisi | Recall | Spesifisitas | F1 | F1 koreksi prior |
|---|---|---|---|---|---|---|---|
| **OOF** Reversal | 298 | 28 | 0,250 | 0,023 | 0,974 | 0,043 | 0,345 |
| Continuation | 693 | 1.069 | 0,627 | 0,967 | 0,020 | 0,760 | 0,424 |
| Netral | 109 | 3 | 0,333 | 0,009 | 0,998 | 0,018 | 0,273 |
| **2024** Reversal | 66 | 1 | 1,000 | 0,015 | 1,000 | 0,030 | 0,430 |
| Continuation | 130 | 214 | 0,607 | 1,000 | 0,023 | 0,756 | 0,498 |
| Netral | 20 | 1 | 0,000 | 0,000 | 0,995 | 0,000 | 0,304 |

![Presisi, recall, spesifisitas, dan F1 per kelas](klasifikasi/k05_metrik_per_kelas.png)

- **Presisi:** dari yang ditebak kelas X, berapa yang benar X.
- **Recall:** dari X yang sebenarnya, berapa yang tertebak.
- **Spesifisitas:** dari yang bukan X, berapa yang tidak ditebak X.
- **F1:** rata-rata harmonik presisi dan recall.

Dengan argmax, Reversal dan Netral hampir tidak pernah ditebak (recall ≤ 2%). Sesudah koreksi prior,
recall Netral naik ke 62–70% dan recall Reversal ke 39–44%, dengan presisi di atas porsi dasarnya
(Netral 17–19% vs 10%; Reversal 31–42% vs 27–31%).

### 6.4 Matriks konfusi

![Konfusi argmax](klasifikasi/k02_konfusi_argmax.png)

![Konfusi argmax terkoreksi prior](klasifikasi/k03_konfusi_koreksi_prior.png)

![Konfusi aturan keputusan](klasifikasi/k04_konfusi_aturan_keputusan.png)

Pada aturan keputusan (δ = 0,1, OOF), transaksi Reversal berasal dari 111 event Reversal, 215
Continuation, dan 34 Netral. Transaksi Continuation berasal dari 43 Reversal, 139 Continuation, dan 14
Netral. Hampir separuh event (544) tidak ditransaksikan, termasuk 339 dari 693 event Continuation.

### 6.5 ROC-AUC dan PR-AUC per kelas

| Kelas | ROC-AUC OOF | ROC-AUC 2024 | PR-AUC OOF (dasar) | PR-AUC 2024 (dasar) |
|---|---|---|---|---|
| Reversal | 0,572 | 0,563 | 0,317 (0,271) | 0,375 (0,306) |
| Continuation | 0,552 | 0,564 | 0,667 (0,630) | 0,650 (0,602) |
| **Netral** | **0,696** | **0,754** | 0,234 (0,099) | 0,226 (0,093) |
| Makro | 0,607 | 0,627 | | |

![Kurva ROC per kelas](klasifikasi/k07_roc_per_kelas.png)

![Kurva presisi-recall per kelas](klasifikasi/k08_pr_per_kelas.png)

- **ROC-AUC** mengukur kemampuan mengurutkan: peluang sebuah event kelas X mendapat skor lebih tinggi
  daripada event bukan X. Nilai 0,5 setara acak.
- **PR-AUC** (average precision) dibandingkan dengan porsi kelasnya (dasar). Netral paling jelas
  terbaca: PR-AUC 2,4 kali dasarnya.

### 6.6 AUC arah (Reversal vs Continuation)

Skor arah adalah p_rev / (p_rev + p_cont), dan event Netral dikeluarkan.

![ROC arah](klasifikasi/k09_roc_arah.png)

| | AUC arah | IK 95% (klaster mingguan) | n |
|---|---|---|---|
| OOF 2019–2023 | **0,557** | **0,516–0,598** | 991 |
| Validasi 2024 | 0,565 | 0,467–0,663 | 196 |

Ini **AUC arah OOF tertinggi** di antara tiga skema label model A, dan satu-satunya yang IK-nya jelas di
atas 0,5. Ada tiga catatan:

1. **Efeknya kecil.** AUC 0,557 berarti dalam 55,7% pasangan Reversal–Continuation, event Reversal
   mendapat skor arah lebih tinggi.
2. **2024 searah tetapi belum mengonfirmasi.** IK-nya lebar (196 event) dan memuat 0,5.
3. **Ada tiga skema label yang dicoba** (2/1/8, 1/1/12, 2/1/12). Kalau satu dari tiga tampak lebih
   baik, sebagian bisa karena kebetulan. Konfirmasi sah hanya dari data yang belum pernah dilihat.

### 6.7 Metrik biner Reversal vs Continuation

Event Netral dikeluarkan. Tebakan = Reversal bila p_rev > p_cont.

| | Akurasi [IK] | Mayoritas | Balanced accuracy | MCC [IK] |
|---|---|---|---|---|
| OOF | 0,685 [0,660; 0,713] | 0,699 | 0,497 | −0,019 [−0,075; 0,050] |
| 2024 | 0,668 [0,598; 0,739] | 0,663 | 0,508 | 0,101 [0,000; 0,197] |

![Konfusi biner](klasifikasi/k10_konfusi_biner.png)

Dengan ambang 50:50, model hampir tidak pernah menebak Reversal (28 dari 991 event OOF). Kemampuan
arah yang kecil (AUC 0,557) tidak cukup untuk mengalahkan "selalu Continuation" di ambang itu. Di label
2/1/12, ambang yang relevan untuk transaksi adalah titik impas 33,3%, bukan 50%. Itulah yang dipakai
aturan keputusan.

## 7. Perbandingan tiga skema label (model A)

| | 2/1/8 | 1/1/12 | **2/1/12** |
|---|---|---|---|
| Event dev | 1.841 | 1.751 | 1.751 |
| Porsi Rev / Cont / Net (dev) | 22 / 57 / 21% | 47 / 52 / 2% | 28 / 62 / 11% |
| Konfigurasi terpilih | d2_n100_m50 | d2_n100_m20 | d2_n100_m50 |
| τ | 1,051 | 1,093 | 0,983 |
| Log loss OOF (B0) | 0,9189 (0,9698) | 0,7741 (0,7706) | **0,8514 (0,8768)** |
| Selisih OOF terhadap B0 | −0,051 | +0,004 (kalah) | −0,025 |
| Log loss 2024 (B0) | 0,9386 (0,9967) | 0,7574 (0,7571) | 0,8539 (0,8913) |
| AUC Netral OOF / 2024 | 0,746 / 0,735 | 0,663 / 0,878* | 0,696 / 0,754 |
| **AUC arah OOF [IK]** | 0,528 [0,488; 0,565] | 0,538 [0,502; 0,576] | **0,557 [0,516; 0,598]** |
| AUC arah 2024 [IK] | 0,592 [0,494; 0,688] | 0,500 [0,421; 0,580] | 0,565 [0,467; 0,663] |
| Balanced accuracy argmax OOF | 0,359 | 0,345 | 0,333 |
| Balanced accuracy koreksi prior OOF / 2024 | 0,460 / 0,491 | 0,460 / 0,457 | 0,443 / 0,511 |
| MCC argmax OOF | 0,080 | 0,034 | −0,018 |

\* Netral 1/1/12 di 2024 hanya beberapa event, sehingga AUC-nya tidak stabil. Event 1/1/12 dan 2/1/12 sama, tetapi berbeda dengan 2/1/8, sehingga angka antar-kolom tidak
berpasangan penuh.

- **Keunggulan log loss mengikuti porsi Netral.** 2/1/8 (Netral 21%) unggul paling besar, 2/1/12 (11%)
  separuhnya, dan 1/1/12 (2%) tidak unggul sama sekali. Ini konsisten dengan temuan bahwa yang terbaca
  model adalah besar gerakan, bukan arah.
- **AUC arah naik sedikit di horizon 12 candle** (0,538–0,557) dibanding 8 candle (0,528). Bedanya
  kecil dan IK-nya saling tumpang tindih. Belum bisa disimpulkan bahwa horizon lebih panjang membuat
  arah lebih terbaca.

## 8. Kesimpulan

| Dugaan sebelum dijalankan (Bagian 10) | Hasil |
|---|---|
| Netral lebih jarang daripada 2/1/8 | **Sesuai:** 11,0% vs 21% |
| Keunggulan atas B0 tetap dari Netral dan mengecil | **Sesuai:** −0,025 vs −0,051. AUC Netral 0,70–0,75 tetap yang terkuat |
| AUC arah tetap sekitar 0,5 | **Sebagian tidak sesuai:** OOF 0,557 dengan IK di atas 0,5. Efeknya kecil, dan 2024 belum mengonfirmasi |

1. Alur pengembangan seperti tesis berjalan lengkap dan konsisten. Uji pemotongan fitur 0 beda, gladi
   2024 cocok persis, dan semua angka laporan dihitung ulang dari berkas tersimpan.
2. Model A 2/1/12 adalah model probabilistik yang lebih baik daripada pembanding (log loss OOF dan 2024),
   terutama karena membaca Netral.
3. Ada tanda lemah kemampuan membaca arah (AUC 0,557 di OOF). Ini temuan **eksploratif** yang perlu
   konfirmasi di data yang belum pernah dilihat.
4. Aturan keputusan δ = 0,1 memberi R positif di OOF (+0,039R per event) dan 2024 (+0,081R), tetapi
   IK keduanya memuat nol. Belum ada bukti keuntungan yang andal, dan biaya transaksi belum
   diperhitungkan.
5. Data uji 2025–Juli 2026 belum dibuka. Kalau peneliti memutuskan membukanya, aturan uji harus dikunci
   lebih dulu di adendum baru. Hasilnya tetap eksploratif, karena periode itu sudah dikenal dari evaluasi
   sebelumnya.

## Lampiran: pemeriksaan

- Bar dan sesi run 2/1/12 identik (SHA-256) dengan run tesis. Event identik dengan run 1/1/12.
  Verifikasi data 9/9 OK.
- Uji pemotongan fitur (4 titik potong) memberi 0 beda.
- Log loss 2024 yang dihitung ulang dari model akhir (0,853932) sama dengan catatan model akhir dan
  gladi.
- Rekomendasi δ = 0,1 yang dihitung ulang dari peluang sama dengan rekomendasi pipeline untuk semua
  216 event 2024.
- Segel model akhir 2/1/8 utuh. Laporan klasifikasi 2/1/8 yang dibuat ulang identik byte per byte.
- Label data uji 2/1/12 tidak dihitung. Tidak ada folder uji di run 2/1/12.
