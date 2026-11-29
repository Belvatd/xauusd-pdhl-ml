# Evaluasi Model Gradient Boosting pada Data Uji 2025–2026

Laporan metrik evaluasi pada data uji yang dibuka satu kali. Status 29 November 2026: pengujian selesai; hasil ini final untuk model Gradient Boosting.

## 1. Ringkasan

Model Gradient Boosting (LightGBM) dikembangkan untuk mengestimasi peluang harga emas (XAUUSD) berbalik atau menembus sesudah menyentuh harga tertinggi atau terendah hari sebelumnya (PDH/PDL). Selama pengembangan, model ini konsisten lebih baik daripada pembandingnya. Laporan ini menjawab apakah keunggulan itu bertahan pada data yang benar-benar baru: 341 sentuhan dari Januari 2025 sampai Juli 2026, yang tidak pernah dilihat selama pengembangan.

Dua pertanyaan diuji, dengan kriteria yang ditetapkan sebelum data uji dibuka:

**Tabel 1.** Pertanyaan, kriteria, dan putusan.

| Pertanyaan | Kriteria "didukung" | Hasil | Putusan |
|---|---|---|---|
| RQ1. Apakah peluang model lebih baik daripada peluang dasar (B0) dan heuristik wick (B1)? | Selisih log loss terhadap B0 **dan** B1 di bawah nol dengan keyakinan 95% | Log loss model lebih rendah, tetapi kedua interval memuat nol | **Tidak didukung** |
| RQ2. Apakah seleksi oleh model (SM) memberi hasil bersih lebih baik daripada mengambil semua sentuhan (S0) dan seleksi heuristik wick (S1)? | Selisih R bersih terhadap S0 **dan** S1 di atas nol dengan keyakinan 95%, pada suatu tingkat biaya | Lebih baik daripada S0; terhadap S1 tidak dapat disimpulkan | **Tidak didukung** pada semua tingkat biaya |

Hal penting lain:

- **Keunggulan model menyusut tajam.** Selisih log loss terhadap B0 adalah −0,0416 pada validasi 2019–2023 dan −0,0616 pada 2024, tetapi hanya −0,0117 pada data uji.
- **Komposisi pasar bergeser.** Pada data uji, harga lebih sering menembus level (Continuation 63,9%, dibandingkan dengan 56,6% pada pengembangan).
- **Tidak ada strategi yang menguntungkan.** Semua strategi, termasuk SM, memberi hasil negatif bahkan sebelum biaya.
- **Seleksi model tetap jauh lebih baik daripada mengambil semua sentuhan:** −0,05R per event dibandingkan dengan −0,20R untuk S0.

## 2. Cara pengujian

![Alur pengujian pada data uji](gambar/alur_evaluasi.svg)
*Gambar 1. Alur pengujian. Semua komponen model dan kriteria putusan ditetapkan sebelum data uji dibuka.*

Pengujian dirancang agar hasilnya tidak dapat dipengaruhi oleh peneliti:

- Model, kalibrasi τ = 1,0100, ambang keputusan δ = 0,1R, dan kedua pembanding dibekukan sebelum data uji dibuka. Model tidak dilatih ulang.
- Data uji dibuka satu kali. Peluang dan rekomendasi model dicatat lebih dulu, baru kemudian label setiap event dihitung dengan aturan yang sama seperti pada data pengembangan.
- Setiap selisih diberi interval kepercayaan 95% dengan *bootstrap* klaster mingguan (2.000 ulangan). Event dalam minggu yang sama diambil bersama karena kondisi pasarnya saling berkaitan.
- Interval yang memuat nol berarti **tidak dapat disimpulkan**: data tidak cukup untuk menyatakan model lebih baik atau lebih buruk. Ini berbeda dari "tidak lebih baik".

Ukuran utama RQ1 adalah **log loss**, yaitu −ln peluang yang diberikan pada label yang benar-benar terjadi; makin kecil makin baik. Ukuran utama RQ2 adalah **R bersih per event**: hasil dalam kelipatan risiko sesudah dikurangi biaya *spread*, dengan event yang tidak diberi rekomendasi dihitung 0R.

## 3. Data uji

Data uji berisi 341 event dalam 83 minggu (2 Januari 2025 sampai 30 Juli 2026): 195 sentuhan PDH dan 146 sentuhan PDL. Tidak ada event yang dikeluarkan saat pelabelan.

**Tabel 2.** Komposisi label pada data uji dan data pengembangan.

| Label | Data uji 2025–2026 | Pengembangan 2016–2023 |
|---|---|---|
| Reversal | 62 (18,2%) | 414 (22,5%) |
| Continuation | 218 (63,9%) | 1.042 (56,6%) |
| Netral | 61 (17,9%) | 385 (20,9%) |

Pergeseran ini penting untuk membaca semua hasil berikutnya. Pada data uji, harga lebih sering menembus level dan lebih jarang berbalik daripada tahun mana pun di data pengembangan. Proporsi Continuation 63,1% pada 2025 dan 65,3% pada 2026, di atas puncak pengembangan (61,0% pada 2022). Syarat wick panjang terpenuhi pada 37 event (10,9%), setara dengan data pengembangan.

## 4. RQ1: mutu peluang

**Tabel 3.** Mutu peluang pada data uji (341 event; makin kecil makin baik).

| Prediktor | Log loss | Brier | ECE Reversal | ECE Continuation | ECE Netral |
|---|---|---|---|---|---|
| **Gradient Boosting** | **0,9034** | **0,5344** | 0,0481 | 0,0934 | 0,0577 |
| B0, peluang dasar | 0,9151 | 0,5344 | 0,0431 | 0,0733 | 0,0302 |
| B1, heuristik wick | 0,9116 | 0,5323 | 0,0433 | 0,0747 | 0,0313 |

Skor **Brier** adalah rata-rata kuadrat selisih peluang dan kenyataan. **ECE** adalah rata-rata selisih antara peluang yang diberikan dan frekuensi yang teramati, dalam 10 kelompok peluang.

Log loss model adalah yang terendah dari ketiga prediktor, tetapi selisihnya kecil.

**Tabel 4.** Selisih log loss model terhadap pembanding (negatif berarti model lebih baik).

| Selisih | Rata-rata | Interval 95% | Ulangan bootstrap dengan selisih < 0 | Batas atas < 0? |
|---|---|---|---|---|
| Model − B0 | −0,0117 | −0,0443 sampai +0,0210 | 75,0% | Tidak |
| Model − B1 | −0,0082 | −0,0384 sampai +0,0229 | 69,1% | Tidak |

Kedua interval memuat nol, sehingga **RQ1 tidak didukung**. Arah selisihnya masih menguntungkan model (75% ulangan bootstrap menunjukkan model lebih baik daripada B0), tetapi dengan 341 event perbedaan sebesar ini tidak dapat dibedakan dari kebetulan.

![Log loss dari pengembangan sampai data uji](gambar/e1_jejak_logloss.png)
*Gambar 2. Log loss model, B0, dan B1 pada lima tahun validasi walk-forward, kalibrasi 2024, dan data uji.*

![Selisih log loss terhadap pembanding](gambar/e2_selisih_ik95.png)
*Gambar 3. Selisih log loss dengan interval kepercayaan 95% pada tiga periode.*

Gambar 2 dan 3 menunjukkan apa yang berubah. Selama pengembangan, jarak model ke kedua pembanding stabil sekitar 0,04 dan intervalnya jauh dari nol. Pada data uji, jarak itu menyempit menjadi sekitar 0,01. Yang berubah terutama pembanding: log loss B0 dan B1 pada data uji (0,915 dan 0,912) jauh lebih rendah daripada tahun mana pun di pengembangan, karena data uji didominasi Continuation dan peluang dasar memang condong ke Continuation.

Menurut jenis level, model lebih baik daripada kedua pembanding pada sentuhan PDH (0,9023, dibandingkan dengan B0 0,9241 dan B1 0,9176), tetapi sedikit lebih buruk pada PDL (0,9049, dibandingkan dengan 0,9030 dan 0,9037).

![Diagram reliabilitas 2024 dan data uji](gambar/e3_reliabilitas.png)
*Gambar 4. Diagram reliabilitas pada kalibrasi 2024 dan data uji.*

Gambar 4 memperlihatkan sumber kesalahan model. Pada 2024, titik-titik besar berada dekat diagonal. Pada data uji, semua titik Continuation berada di atas diagonal: misalnya, pada 131 event yang diberi peluang Continuation rata-rata 55%, Continuation benar-benar terjadi pada 63%. Model meremehkan Continuation, sesuai dengan pergeseran komposisi di Tabel 2. Itulah sebabnya ECE Continuation model (0,0934) lebih tinggi daripada pembanding.

## 5. Metrik pendukung

Metrik klasifikasi memperlakukan kelas dengan peluang tertinggi sebagai tebakan model. Metrik ini hanya pelengkap; tidak ada putusan yang bergantung padanya.

![Prediksi kelas pada data uji](gambar/e4_konfusi.png)
*Gambar 5. Matriks konfusi (kiri) dan jumlah tebakan dibandingkan dengan jumlah sebenarnya per kelas (kanan).*

**Tabel 5.** Metrik klasifikasi pada data uji.

| Prediktor | Akurasi | F1 makro | ROC-AUC Reversal | ROC-AUC Continuation | ROC-AUC Netral |
|---|---|---|---|---|---|
| **Gradient Boosting** | 62,2% | **0,290** | 0,529 | 0,560 | **0,677** |
| B0 | 63,9% | 0,260 | 0,500 | 0,500 | 0,500 |
| B1 | 63,9% | 0,260 | 0,493 | 0,523 | 0,544 |

Tiga hal terlihat dari Gambar 5 dan Tabel 5:

- **Model tidak pernah menebak Reversal.** Peluang Reversal model selalu di bawah peluang kelas lain. Ini sama dengan perilakunya pada data pengembangan.
- **Akurasi model sedikit di bawah B0,** karena B0 selalu menebak Continuation dan Continuation mencapai 63,9% data uji. F1 makro, yang menimbang ketiga kelas secara seimbang, tetap lebih tinggi pada model.
- **Kemampuan mengurutkan terbaik ada pada kelas Netral** (AUC 0,677). Untuk Reversal, AUC 0,529 hampir sama dengan tebakan acak.

![Kurva ROC per kelas](gambar/e5_roc.png)
*Gambar 6. Kurva ROC satu-lawan-semua untuk tiga kelas pada data uji.*

## 6. RQ2: hasil seleksi sesudah biaya

Model memberi rekomendasi bila nilai harapan sebuah posisi minimal δ = 0,1R; bila tidak, model abstain. Strategi ini (SM) dibandingkan dengan S0, yang mengambil posisi reversal pada setiap sentuhan, dan S1, yang mengambil reversal hanya bila rasio wick minimal 2/3. Biaya diuji pada enam tingkat spread, dari 0 sampai 1 USD per ons.

**Tabel 6.** Hasil ketiga strategi pada data uji, tanpa biaya dan dengan spread 1 USD per ons.

| Strategi | Cakupan | Transaksi | R bersih per event, spread 0 | R bersih per event, spread 1 | Penurunan terdalam (R) |
|---|---|---|---|---|---|
| **SM (model)** | 42,8% | 146 (116 reversal, 30 continuation) | −0,0487 | −0,0817 | 17,0 |
| S0 | 100,0% | 341 | −0,1981 | −0,2830 | 70,2 |
| S1 | 10,9% | 37 | −0,0066 | −0,0171 | 7,2 |

Semua strategi rugi, bahkan sebelum biaya, dan tidak ada yang mencapai titik impas pada spread berapa pun. Penyebab utamanya pasar itu sendiri: pada data uji, posisi reversal hanya benar pada 18,2% event, jauh di bawah titik impas 33,3% untuk rasio target dan stop 2:1. Rekomendasi reversal model sedikit lebih tepat (19,8%), tetapi tetap jauh di bawah titik impas.

![R bersih kumulatif](gambar/e6_r_kumulatif.png)
*Gambar 7. R bersih kumulatif SM, S0, dan S1 menurut waktu, tanpa biaya dan dengan spread 0,25 USD per ons.*

**Tabel 7.** Selisih R bersih per event SM terhadap S0 dan S1 (positif berarti SM lebih baik).

| Spread (USD/oz) | SM − S0 | Interval 95% | Tafsir | SM − S1 | Interval 95% | Tafsir |
|---|---|---|---|---|---|---|
| 0 | +0,1494 | [+0,0510; +0,2579] | lebih baik | −0,0421 | [−0,1195; +0,0308] | tidak dapat disimpulkan |
| 0,15 | +0,1572 | [+0,0586; +0,2659] | lebih baik | −0,0455 | [−0,1231; +0,0273] | tidak dapat disimpulkan |
| 0,25 | +0,1624 | [+0,0634; +0,2709] | lebih baik | −0,0478 | [−0,1257; +0,0250] | tidak dapat disimpulkan |
| 0,35 | +0,1676 | [+0,0688; +0,2765] | lebih baik | −0,0500 | [−0,1281; +0,0230] | tidak dapat disimpulkan |
| 0,5 | +0,1754 | [+0,0764; +0,2846] | lebih baik | −0,0534 | [−0,1321; +0,0198] | tidak dapat disimpulkan |
| 1 | +0,2013 | [+0,1018; +0,3115] | lebih baik | −0,0646 | [−0,1436; +0,0095] | tidak dapat disimpulkan |

![Selisih R bersih menurut spread](gambar/e7_selisih_r_spread.png)
*Gambar 8. Selisih R bersih per event SM terhadap S0 dan S1 pada enam tingkat spread, dengan interval kepercayaan 95%.*

SM jelas lebih baik daripada S0 pada semua tingkat biaya, dan keunggulannya bertambah ketika biaya naik, karena SM bertransaksi jauh lebih jarang. Terhadap S1, SM sedikit lebih buruk, tetapi intervalnya memuat nol di semua tingkat biaya. RQ2 memerlukan keunggulan terhadap kedua pembanding, sehingga **RQ2 tidak didukung** pada spread mana pun.

![Cakupan dan hasil untuk berbagai ambang δ](gambar/e8_cakupan_kinerja.png)
*Gambar 9. Cakupan dan R bersih per event SM untuk empat ambang δ, dibandingkan dengan S0 dan S1.*

Gambar 9 menunjukkan bahwa ambang yang lebih ketat membuat kerugian per event mengecil: dari −0,0655R tanpa ambang menjadi −0,0346R pada δ = 0,3R, dengan cakupan tinggal 5,9%. Namun tidak ada ambang yang membuat SM positif atau melampaui S1. Gambar ini hanya gambaran; ambang tidak dipilih dari data uji.

## 7. Interpretasi model

![Kontribusi fitur TreeSHAP](gambar/e9_shap.png)
*Gambar 10. Rata-rata besar kontribusi tiap fitur terhadap skor model, dipisah per kelas.*

Kontribusi fitur diukur dengan TreeSHAP pada 1.841 event pengembangan. Fitur paling berpengaruh adalah waktu sejak sesi dibuka, rezim volatilitas, dan rentang hari sebelumnya, dan sebagian besar pengaruhnya mengarah ke kelas Netral. Ini sejalan dengan hasil bahwa kemampuan model membedakan event terbaik pada kelas Netral (Tabel 5). Rasio wick penolakan, dasar heuristik B1, berada di urutan kesembilan. SHAP mengukur kontribusi terhadap skor model, bukan hubungan sebab-akibat.

## 8. Berdampingan dengan LSTM

Model LSTM diuji pada event, pembanding, dan aturan yang sama, dan dilaporkan dalam dokumen tersendiri. Perbandingan berikut deskriptif: tidak mengubah putusan RQ1 maupun RQ2 dan tidak dipakai untuk memilih model.

**Tabel 8.** Gradient Boosting dan LSTM pada data uji.

| Ukuran | Gradient Boosting | LSTM | Selisih LSTM − GB [interval 95%] |
|---|---|---|---|
| Log loss | 0,9034 | 0,9260 | +0,0226 [+0,0016; +0,0422] |
| Putusan RQ1 | tidak didukung | tidak didukung | – |
| R bersih per event SM, spread 0 | −0,0487 | −0,1052 | −0,0565 [−0,1335; +0,0218] |
| Putusan RQ2 | tidak didukung | tidak didukung | – |

Log loss Gradient Boosting lebih rendah daripada LSTM pada data uji, dan interval selisihnya tidak memuat nol. Selisih hasil seleksinya tidak dapat disimpulkan. Rekomendasi kedua model sama pada 55,7% event.

## 9. Temuan utama

1. **Keunggulan selama pengembangan tidak terbukti pada data baru.** Log loss model tetap terendah, tetapi selisihnya terhadap B0 menyusut dari sekitar 0,04 menjadi 0,01 dan tidak lagi dapat dibedakan dari kebetulan.
2. **Pasar pada 2025–2026 lebih condong menembus level.** Continuation naik menjadi 63,9% dan Reversal turun menjadi 18,2%. Pergeseran ini membuat pembanding yang sederhana sulit dikalahkan.
3. **Model meremehkan Continuation pada data uji.** Peluang yang terkalibrasi baik pada 2024 menjadi terlalu rendah untuk Continuation pada 2025–2026.
4. **Model tidak pernah memilih Reversal sebagai kelas paling mungkin,** dan kemampuannya mengurutkan event Reversal hampir sama dengan acak (AUC 0,529).
5. **Seleksi model mengurangi kerugian, tetapi tidak menghasilkan keuntungan.** SM rugi jauh lebih kecil daripada S0, tetapi tidak lebih baik daripada heuristik wick, dan tidak ada strategi yang impas.
6. **Posisi reversal di PDH/PDL tidak menguntungkan pada periode uji.** Rekomendasi reversal model hanya benar pada 19,8% kasus, jauh di bawah titik impas 33,3%.

## 10. Keterbatasan

- **Data uji terbatas:** 341 event dalam 83 minggu. Selisih log loss sekitar 0,01 memerlukan data jauh lebih banyak untuk dapat dipastikan.
- **Satu periode uji.** Hasil mencerminkan pasar 2025–2026, yang komposisinya berbeda dari periode pengembangan. Kesimpulan tidak dapat digeneralisasi ke periode lain tanpa pengujian baru.
- **Model tidak dikalibrasi ulang.** Ini disengaja agar pengujian jujur, tetapi berarti model tidak menyesuaikan diri dengan pergeseran pasar.
- **Biaya dimodelkan sebagai spread tetap.** Slippage dan biaya lain tidak diperhitungkan.
- **Tidak ada klaim profitabilitas** di luar periode uji.
