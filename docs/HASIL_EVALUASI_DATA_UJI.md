# Hasil Evaluasi Data Uji: Metrik dan Putusan RQ1/RQ2

> **Ringkasan putusan.** Gradient Boosting (GB) dan LSTM dievaluasi satu kali pada data uji tertutup
> (Januari 2025–Juli 2026; 341 sentuhan, 83 minggu). Keduanya diperlakukan sebagai dua model yang setara:
> kriteria, pembanding, dan prosedurnya sama.
>
> | Model | RQ1: peluang lebih baik daripada B0 **dan** B1 | RQ2: R bersih lebih baik daripada S0 **dan** S1 |
> | --- | --- | --- |
> | **Gradient Boosting** | **tidak didukung** | **tidak didukung** di spread mana pun |
> | **LSTM** | **tidak didukung** | **tidak didukung** di spread mana pun |
>
> - **RQ1.** Kedua model tidak terbukti lebih baik daripada B0 dan B1. Semua interval 95% selisih log loss
>   memuat 0, jadi hasilnya *tidak dapat disimpulkan*, bukan bukti bahwa model lebih buruk. Keunggulan yang
>   jelas pada data pengembangan (selisih ≈ −0,04 sampai −0,05) mengecil di data uji.
> - **RQ2.** Seleksi model (SM) lebih baik daripada mengambil semua sentuhan (S0), tetapi tidak lebih baik
>   daripada heuristik *wick* (S1). Karena RQ2 mensyaratkan keduanya, putusannya tidak didukung. R bersih
>   semua strategi negatif di periode uji.

Sumber angka: `runs/tesis/eksekusi_uji/evaluasi/laporan_evaluasi_uji.md` dan
`evaluasi_uji_rekonsiliasi.json`, dibuat dari berkas prediksi beku pada 29 Nov 2026. Putusan ini
**disegel** (lihat §9). Prosedur eksekusi dan cara kerja kode ada di
[EVALUASI_DATA_UJI.md](EVALUASI_DATA_UJI.md); ketetapan yang berlaku ada di
[KETETAPAN_PENELITIAN.md](KETETAPAN_PENELITIAN.md).

---

## 1. Apa yang dievaluasi

| Aspek | Isi |
| --- | --- |
| Data | Data uji tertutup, `session_date` 2025-01-02 s.d. 2026-07-30: 360 sentuhan tercatat, 341 valid, **341 dievaluasi** dalam 83 minggu. Tidak ada sentuhan yang dikeluarkan saat pelabelan. |
| Label | *Triple barrier* a = 2, b = 1, T = 8 candle, aturan yang sama dengan data pengembangan. Kelas: Reversal 62 (18,2%), Continuation 218 (63,9%), Netral 61 (17,9%). PDH 195, PDL 146. |
| Model | GB (LightGBM, 15 fitur potret) dan LSTM (urutan 46 candle × 13 fitur, ensemble 5 seed), masing-masing dengan kalibrasi τ dan aturan keputusan dari tahap pemodelan. |
| Pembanding peluang (RQ1) | **B0**: peluang dasar tiap kelas. **B1**: aturan heuristik *wick* penolakan (f13 ≥ 2/3). |
| Pembanding strategi (RQ2) | **S0**: ambil semua sentuhan sebagai reversal. **S1**: ambil sentuhan dengan *wick* ≥ 2/3 (37 sentuhan). **SM**: rekomendasi model, δ = 0,1R. |
| Pelaksanaan | Model, τ, ambang keputusan, δ, pembanding, dan kriteria dibekukan sebelum data uji dibuka. Data uji dibuka **satu kali** (29 Nov 2026, 18:18 WIB). Prediksi dicatat sidiknya sebelum label dihitung, lalu dibekukan. Semua evaluasi hanya membaca berkas beku. |
| Uji statistik | Bootstrap klaster mingguan, 2.000 ulangan, seed 20261117, indeks ulangan sama untuk semua selisih. |

## 2. Metrik evaluasi

| Metrik | Mengukur | Arah baik | Dipakai untuk |
| --- | --- | --- | --- |
| **Log loss** (multikelas, ln) | Seberapa besar peluang yang diberikan pada kelas yang benar-benar terjadi | lebih kecil | Metrik utama RQ1 |
| **D0, D1** | Rerata selisih log loss per sentuhan: model − B0 dan model − B1 | negatif | Putusan RQ1 |
| **Brier** | Kuadrat jarak vektor peluang ke label | lebih kecil | Pendukung RQ1 |
| **ECE** per kelas | Selisih rata-rata antara peluang dan frekuensi teramati (satu-lawan-semua, 10 bin selebar 0,1) | lebih kecil | Kalibrasi |
| Precision, recall, F1, ROC-AUC, PR-AUC | Kemampuan memilah kelas bila kelas prediksi = peluang tertinggi | lebih besar | Pendukung saja; tidak ada putusan yang bergantung padanya |
| **R bersih per sentuhan** | R − S · c, dengan c = 1/(b·ATR) untuk reversal, 1/(a·ATR) untuk continuation, 0 untuk abstain | lebih besar | Metrik utama RQ2 |
| **ΔR̄** | Selisih R bersih per sentuhan: SM − S0 dan SM − S1 | positif | Putusan RQ2 |
| Cakupan, R kumulatif, *drawdown*, spread impas S\* | Seberapa sering strategi bertindak, lintasan hasil, dan spread tertinggi yang masih impas | — | Deskriptif |

**Kriteria putusan** (ditetapkan sebelum data uji dibuka, berlaku per model):

- **RQ1 didukung** bila batas atas interval 95% D0 **dan** D1 sama-sama < 0.
- **RQ2 didukung pada spread S** bila batas bawah interval 95% ΔR̄ terhadap S0 **dan** S1 sama-sama > 0.
  Spread yang diperiksa: 0; 0,15; 0,25; 0,35; 0,5; 1 USD/oz.
- Interval yang memuat 0 berarti *tidak dapat disimpulkan*, bukan *tidak lebih baik*. Interval 97,5% hanya
  dilaporkan sebagai sensitivitas bila kedua model diperlakukan sebagai satu keluarga uji.

## 3. RQ1: kualitas estimasi peluang

### 3.1 Log loss, Brier, dan ECE

| Prediktor | n | Log loss | Brier | ECE Rev | ECE Cont | ECE Net |
| --- | --- | --- | --- | --- | --- | --- |
| **GB** | 341 | 0,9034 | 0,5344 | 0,0481 | 0,0934 | 0,0577 |
| GB, PDH | 195 | 0,9023 | 0,5329 | 0,0578 | 0,0918 | 0,0494 |
| GB, PDL | 146 | 0,9049 | 0,5364 | 0,0397 | 0,0959 | 0,0766 |
| **LSTM** | 341 | 0,9260 | 0,5492 | 0,0622 | 0,1242 | 0,0725 |
| LSTM, PDH | 195 | 0,9219 | 0,5457 | 0,0871 | 0,1184 | 0,0643 |
| LSTM, PDL | 146 | 0,9315 | 0,5538 | 0,0485 | 0,1320 | 0,1058 |
| **B0** | 341 | 0,9151 | 0,5344 | 0,0431 | 0,0733 | 0,0302 |
| B0, PDH | 195 | 0,9241 | 0,5407 | 0,0505 | 0,0648 | 0,0143 |
| B0, PDL | 146 | 0,9030 | 0,5259 | 0,0331 | 0,0847 | 0,0516 |
| **B1** | 341 | 0,9116 | 0,5323 | 0,0433 | 0,0747 | 0,0313 |
| B1, PDH | 195 | 0,9176 | 0,5365 | 0,0504 | 0,0657 | 0,0137 |
| B1, PDL | 146 | 0,9037 | 0,5266 | 0,0339 | 0,0888 | 0,0548 |

### 3.2 Selisih log loss dan putusan RQ1

| Selisih | D (rerata) | Interval 95% | Ulangan D < 0 | Interval 97,5% (sensitivitas) | Batas atas < 0 |
| --- | --- | --- | --- | --- | --- |
| GB − B0 | −0,0117 | [−0,0443; +0,0210] | 75,0% | [−0,0485; +0,0246] | tidak |
| GB − B1 | −0,0082 | [−0,0384; +0,0229] | 69,1% | [−0,0436; +0,0264] | tidak |
| **Putusan RQ1, GB** |  |  |  |  | **tidak didukung** |
| LSTM − B0 | +0,0109 | [−0,0233; +0,0467] | 27,1% | [−0,0292; +0,0501] | tidak |
| LSTM − B1 | +0,0144 | [−0,0188; +0,0489] | 20,2% | [−0,0255; +0,0527] | tidak |
| **Putusan RQ1, LSTM** |  |  |  |  | **tidak didukung** |

**Cara membaca.** Untuk GB, titik tengah selisihnya negatif (GB sedikit lebih baik daripada B0 dan B1,
69–75% ulangan bootstrap di bawah 0), tetapi intervalnya memuat 0. Untuk LSTM, titik tengahnya positif
(LSTM sedikit lebih buruk), dan intervalnya juga memuat 0. Jadi pada data uji, tidak satu pun model dapat
dibuktikan memberi peluang yang lebih baik daripada peluang dasar maupun aturan *wick*. Putusan ini tidak
berubah pada interval 97,5%. Per level, titik tengah kedua model lebih baik daripada B0 pada PDH (GB 0,9023,
LSTM 0,9219, B0 0,9241); terhadap B1 (0,9176) hanya GB yang lebih rendah. Pada PDL, log loss kedua model
lebih tinggi daripada B0 (0,9030) dan B1 (0,9037). Rincian per level ini deskriptif; putusan memakai
seluruh 341 sentuhan.

### 3.3 Kalibrasi

![Gambar U.1](hasil_uji/gambar/gambar_r1_1_reliabilitas.png)

*Gambar U.1 · Diagram reliabilitas GB (atas) dan LSTM (bawah): kalibrasi 2024 sebelum τ, sesudah τ, dan
data uji. Garis diagonal = kalibrasi sempurna; angka di titik = jumlah sentuhan per bin.*

**Cara membaca.** ECE kedua model pada data uji lebih tinggi daripada B0 dan B1, terutama untuk
Continuation (GB 0,0934, LSTM 0,1242, B0 0,0733). Di panel kanan, titik Continuation kedua model berada di
atas diagonal: Continuation terjadi lebih sering daripada yang diperkirakan model. Ini sejalan dengan
bergesernya komposisi kelas: Continuation 63,9% di data uji, padahal 56,6% di data pengembangan 2016–2023
(lihat §5). Pada kalibrasi 2024, GB praktis sudah terkalibrasi (τ = 1,01), sedangkan LSTM memerlukan
τ = 1,24.

### 3.4 Metrik klasifikasi pendukung (kelas prediksi = peluang tertinggi)

| Prediktor, kelas | n diprediksi | Precision | Recall | F1 | ROC-AUC | PR-AUC | Prevalensi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB, Reversal | 0 | – | 0,000 | 0,000 | 0,529 | 0,197 | 0,182 |
| GB, Continuation | 325 | 0,640 | 0,954 | 0,766 | 0,560 | 0,698 | 0,639 |
| GB, Netral | 16 | 0,250 | 0,066 | 0,104 | 0,677 | 0,276 | 0,179 |
| **GB, makro** |  |  |  | **0,290** |  |  | akurasi 0,622 |
| LSTM, Reversal | 0 | – | 0,000 | 0,000 | 0,499 | 0,188 | 0,182 |
| LSTM, Continuation | 310 | 0,648 | 0,922 | 0,761 | 0,553 | 0,688 | 0,639 |
| LSTM, Netral | 31 | 0,355 | 0,180 | 0,239 | 0,644 | 0,286 | 0,179 |
| **LSTM, makro** |  |  |  | **0,333** |  |  | akurasi 0,622 |
| **B0 dan B1, makro** |  |  |  | **0,260** |  |  | akurasi 0,639 |

**Matriks konfusi** (baris = kelas aktual, kolom = kelas prediksi)

Gradient Boosting:

| Aktual \ Prediksi | Reversal | Continuation | Netral |
| --- | --- | --- | --- |
| Reversal | 0 | 60 | 2 |
| Continuation | 0 | 208 | 10 |
| Netral | 0 | 57 | 4 |

LSTM:

| Aktual \ Prediksi | Reversal | Continuation | Netral |
| --- | --- | --- | --- |
| Reversal | 0 | 59 | 3 |
| Continuation | 0 | 201 | 17 |
| Netral | 0 | 50 | 11 |

**Cara membaca.** Bila kelas prediksi diambil dari peluang tertinggi, tidak satu pun sentuhan diprediksi
Reversal oleh kedua model, karena peluang Reversal hampir tidak pernah menjadi yang terbesar. Kedua model
hampir selalu menebak Continuation, sama seperti B0. Model tetap memilah kelas sedikit lebih baik daripada
acak untuk Netral (ROC-AUC 0,68 dan 0,64) dan Continuation (0,56 dan 0,55). Untuk Reversal, kemampuan
memilahnya mendekati acak (0,53 dan 0,50). Metrik ini hanya pendukung: aturan keputusan RQ2 tidak memakai
peluang tertinggi, melainkan nilai harapan R dengan ambang δ.

### 3.5 Perbandingan dengan walk-forward 2019–2023

| Model | Data | n | Log loss model | Log loss B0 | D0 | D1 |
| --- | --- | --- | --- | --- | --- | --- |
| GB | Walk-forward gabungan (pengembangan) | 1.152 | 0,9282 | 0,9698 | −0,0416 | −0,0396 |
| GB | **Data uji** | 341 | 0,9034 | 0,9151 | −0,0117 | −0,0082 |
| LSTM | Walk-forward gabungan (pengembangan) | 1.152 | 0,9185 | 0,9698 | −0,0513 | −0,0493 |
| LSTM | **Data uji** | 341 | 0,9260 | 0,9151 | +0,0109 | +0,0144 |

**Cara membaca.** Pada walk-forward, kedua model lebih baik daripada B0 dan B1 di setiap tahun 2019–2023.
Di data uji, log loss B0 jauh lebih rendah (0,9151 vs 0,9698) karena kelas Continuation lebih dominan,
sehingga peluang dasar saja sudah menjadi pembanding yang lebih sulit dikalahkan. Keunggulan GB mengecil
menjadi sekitar seperempatnya. Untuk LSTM, keunggulannya hilang. Walk-forward adalah prediksi
*out-of-fold* tanpa τ, jadi tabel ini menunjukkan kestabilan, bukan bukti keunggulan.

## 4. RQ2: hasil seleksi sesudah biaya

### 4.1 Kinerja strategi (pilihan spread)

| S (USD/oz) | Strategi | Cakupan | Transaksi | R bersih/sentuhan | R bersih/transaksi | R kumulatif | Maks. *drawdown* (R) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | SM GB | 42,8% | 146 | −0,0487 | −0,1137 | −16,60 | 17,02 |
| 0 | SM LSTM | 49,3% | 168 | −0,1052 | −0,2135 | −35,87 | 35,87 |
| 0 | S0 | 100,0% | 341 | −0,1981 | −0,1981 | −67,55 | 70,15 |
| 0 | S1 | 10,9% | 37 | −0,0066 | −0,0604 | −2,23 | 7,22 |
| 0,25 | SM GB | 42,8% | 146 | −0,0569 | −0,1330 | −19,42 | 19,42 |
| 0,25 | SM LSTM | 49,3% | 168 | −0,1150 | −0,2334 | −39,22 | 39,22 |
| 0,25 | S0 | 100,0% | 341 | −0,2193 | −0,2193 | −74,79 | 77,26 |
| 0,25 | S1 | 10,9% | 37 | −0,0092 | −0,0846 | −3,13 | 7,75 |
| 1 | SM GB | 42,8% | 146 | −0,0817 | −0,1908 | −27,86 | 27,86 |
| 1 | SM LSTM | 49,3% | 168 | −0,1445 | −0,2932 | −49,26 | 49,26 |
| 1 | S0 | 100,0% | 341 | −0,2830 | −0,2830 | −96,50 | 98,59 |
| 1 | S1 | 10,9% | 37 | −0,0171 | −0,1572 | −5,81 | 9,36 |

Keenam spread (0; 0,15; 0,25; 0,35; 0,5; 1) ada di laporan lengkap. Urutan strateginya sama di setiap
spread: S1 > SM GB > SM LSTM > S0.

### 4.2 Selisih R bersih dan putusan RQ2

**Gradient Boosting**

| S | ΔR̄ SM − S0 [IK95] | ΔR̄ SM − S1 [IK95] | RQ2 |
| --- | --- | --- | --- |
| 0 | +0,1494 [+0,0510; +0,2579] | −0,0421 [−0,1195; +0,0308] | tidak |
| 0,15 | +0,1572 [+0,0586; +0,2659] | −0,0455 [−0,1231; +0,0273] | tidak |
| 0,25 | +0,1624 [+0,0634; +0,2709] | −0,0478 [−0,1257; +0,0250] | tidak |
| 0,35 | +0,1676 [+0,0688; +0,2765] | −0,0500 [−0,1281; +0,0230] | tidak |
| 0,5 | +0,1754 [+0,0764; +0,2846] | −0,0534 [−0,1321; +0,0198] | tidak |
| 1 | +0,2013 [+0,1018; +0,3115] | −0,0646 [−0,1436; +0,0095] | tidak |

Terhadap S0: **lebih baik** di semua spread. Terhadap S1: *tidak dapat disimpulkan* di semua spread.

**LSTM**

| S | ΔR̄ SM − S0 [IK95] | ΔR̄ SM − S1 [IK95] | RQ2 |
| --- | --- | --- | --- |
| 0 | +0,0929 [−0,0066; +0,1905] | −0,0986 [−0,1800; −0,0160] | tidak |
| 0,15 | +0,0997 [+0,0001; +0,1970] | −0,1030 [−0,1845; −0,0201] | tidak |
| 0,25 | +0,1043 [+0,0045; +0,2016] | −0,1058 [−0,1879; −0,0226] | tidak |
| 0,35 | +0,1089 [+0,0091; +0,2066] | −0,1087 [−0,1906; −0,0253] | tidak |
| 0,5 | +0,1157 [+0,0159; +0,2142] | −0,1130 [−0,1947; −0,0297] | tidak |
| 1 | +0,1386 [+0,0389; +0,2354] | −0,1274 [−0,2099; −0,0435] | tidak |

Terhadap S0: **lebih baik** mulai S = 0,15 (pada S = 0 *tidak dapat disimpulkan*). Terhadap S1: **lebih
buruk** di semua spread.

**Cara membaca.** Kedua model berhasil menyaring sentuhan yang buruk: dibandingkan mengambil semua sentuhan
(S0), SM kehilangan jauh lebih sedikit R, dan keunggulan ini bertambah saat spread naik karena SM
bertransaksi lebih jarang. Namun heuristik *wick* (S1) hanya bertransaksi pada 37 sentuhan (10,9%) dan rugi
paling kecil. GB tidak dapat dibedakan dari S1, sedangkan LSTM lebih buruk daripada S1 secara meyakinkan.
Karena RQ2 mensyaratkan SM lebih baik daripada S0 **dan** S1, putusannya tidak didukung untuk kedua model di
semua spread.

![Gambar U.2](hasil_uji/gambar/gambar_r2_1_r_kumulatif.png)

*Gambar U.2 · R bersih kumulatif SM, S0, dan S1 pada data uji, spread 0 dan 0,25 USD/oz. Atas: GB. Bawah:
LSTM. Abstain = 0R.*

### 4.3 Spread impas dan presisi rekomendasi

| Strategi | Σ R kotor | Σ c | S\* (USD/oz) | Rekomendasi reversal | Precision reversal |
| --- | --- | --- | --- | --- | --- |
| SM GB | −16,60 | 11,256 | tidak impas | 116 | 19,8% |
| SM LSTM | −35,87 | 13,388 | tidak impas | 161 | 18,6% |
| S0 | −67,55 | 28,957 | tidak impas | 341 | 18,2% |
| S1 | −2,23 | 3,581 | tidak impas | 37 | 16,2% |

**Cara membaca.** Bahkan tanpa spread, R kotor semua strategi negatif, sehingga tidak ada spread yang
membuatnya impas. Dengan a = 2 dan b = 1, rekomendasi reversal baru impas bila benar pada sekitar 33,3%
rekomendasi (b/(a + b), tanpa memperhitungkan Netral). Precision reversal semua strategi berada di 16–20%,
mendekati proporsi Reversal di data uji (18,2%). Artinya, sentuhan yang dipilih model tidak lebih sering
berbalik daripada sentuhan secara umum.

### 4.4 Kurva cakupan–kinerja δ

| Model | δ (R) | Cakupan | Rev / Cont | R bersih/sentuhan, S = 0 | S = 0,25 | S = 1 |
| --- | --- | --- | --- | --- | --- | --- |
| GB | 0 | 100,0% | 192 / 149 | −0,0655 | −0,0821 | −0,1321 |
| GB | **0,1** | 42,8% | 116 / 30 | −0,0487 | −0,0569 | −0,0817 |
| GB | 0,2 | 12,3% | 39 / 3 | −0,0371 | −0,0398 | −0,0476 |
| GB | 0,3 | 5,9% | 20 / 0 | −0,0346 | −0,0359 | −0,0400 |
| LSTM | 0 | 100,0% | 259 / 82 | −0,1208 | −0,1395 | −0,1956 |
| LSTM | **0,1** | 49,3% | 161 / 7 | −0,1052 | −0,1150 | −0,1445 |
| LSTM | 0,2 | 21,4% | 73 / 0 | −0,0316 | −0,0358 | −0,0481 |
| LSTM | 0,3 | 8,5% | 29 / 0 | −0,0350 | −0,0365 | −0,0408 |

![Gambar U.3](hasil_uji/gambar/gambar_r2_2_cakupan_kinerja.png)

*Gambar U.3 · Kurva cakupan–kinerja δ ∈ {0; 0,1; 0,2; 0,3}R untuk SM GB dan SM LSTM; setiap garis = satu
spread.*

**Cara membaca.** Makin ketat δ, makin sedikit transaksi dan makin kecil kerugian per sentuhan, tetapi tidak
ada δ yang membuat R bersih positif. Analisis utama tetap δ = 0,1R; δ tidak dipilih dari data uji, sehingga
kurva ini deskriptif.

## 5. Kondisi data uji

| Data | Tahun | n | Reversal | Continuation | Netral |
| --- | --- | --- | --- | --- | --- |
| Data uji | 2025 | 217 | 18,0% | 63,1% | 18,9% |
| Data uji | 2026 (s.d. Juli) | 124 | 18,5% | 65,3% | 16,1% |
| Pengembangan | 2016–2023 | 1.841 | 22,5% | 56,6% | 20,9% |
| Pengembangan, rentang per tahun | 2016–2023 | 226–236 per tahun | 16,2%–28,6% | 51,1%–61,0% | 14,2%–27,9% |

| Waktu hingga *barrier* pertama (candle) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Netral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Data uji (n = 341) | 90 | 66 | 34 | 19 | 24 | 19 | 15 | 13 | 61 (17,9%) |
| Pengembangan (n = 1.841) | 450 | 293 | 170 | 128 | 134 | 117 | 97 | 67 | 385 (20,9%) |

**Cara membaca.** Pada 2025–2026, harga emas lebih sering menembus level PDH/PDL daripada berbalik.
Proporsi Continuation (63–65%) lebih tinggi daripada tahun pengembangan mana pun (paling tinggi 61,0% pada
2022). Pergeseran ini menjelaskan mengapa B0 lebih sulit dikalahkan di data uji dan mengapa semua strategi
yang bertaruh pada reversal rugi. Penjelasan ini dugaan dari data deskriptif, bukan hasil uji.

## 6. GB dan LSTM berdampingan (deskriptif)

| Ukuran | Nilai |
| --- | --- |
| Selisih log loss LSTM − GB | +0,0226 [+0,0016; +0,0422] |
| Kesepakatan rekomendasi SM (δ = 0,1R) | 55,7% sentuhan sama; 5 sentuhan berlawanan arah |
| ΔR̄ SM GB − SM LSTM, S = 0 | +0,0565 [−0,0218; +0,1335], tidak dapat disimpulkan (sama di semua spread) |

| SM GB \ SM LSTM | Reversal | Continuation | Abstain |
| --- | --- | --- | --- |
| Reversal | 78 | 2 | 36 |
| Continuation | 3 | 1 | 26 |
| Abstain | 80 | 4 | 111 |

Pada data uji, log loss GB lebih rendah daripada LSTM dan intervalnya tidak memuat 0. Pada R bersih, selisih
keduanya tidak dapat disimpulkan. Perbandingan antarmodel ini deskriptif: tidak mengubah putusan RQ1 maupun
RQ2 tiap model, dan tidak dipakai untuk memilih model sesudah hasil uji terlihat.

## 7. Interpretasi model GB (TreeSHAP)

| Fitur | Rev | Cont | Net | Jumlah |
| --- | --- | --- | --- | --- |
| f08 waktu sejak open sesi | 0,0838 | 0,0453 | 0,3431 | 0,4721 |
| f06 rezim volatilitas | 0,0632 | 0,0470 | 0,1172 | 0,2275 |
| f02 rentang hari sebelumnya | 0,0779 | 0,0069 | 0,1130 | 0,1978 |
| f04 sesi | 0,0319 | 0,0000 | 0,1515 | 0,1834 |
| f10 penetrasi | 0,1184 | 0,0100 | 0,0293 | 0,1577 |
| f09 posisi close | 0,0610 | 0,0141 | 0,0446 | 0,1198 |
| f15 PE48 | 0,0289 | 0,0312 | 0,0529 | 0,1130 |
| f07 momentum pendekatan | 0,0696 | 0,0419 | 0,0000 | 0,1115 |
| f13 *wick* penolakan | 0,0097 | 0,0696 | 0,0203 | 0,0996 |

Rata-rata |SHAP| pada 1.841 sentuhan pengembangan, satuan skor mentah (logit) per kelas; enam fitur lain di
bawah 0,09. Nilai SHAP per sentuhan uji ada di `beku/shap_uji_gb.csv`.

![Gambar U.4](hasil_uji/gambar/gambar_s1_shap_gb.png)

*Gambar U.4 · Kiri: rata-rata |SHAP| per fitur dan kelas. Kanan: ketergantungan SHAP Reversal pada f13
(*wick* penolakan), dengan ambang heuristik 2/3.*

**Cara membaca.** Waktu sejak open sesi, rezim volatilitas, dan rentang hari sebelumnya paling banyak
menggeser skor, terutama untuk kelas Netral. Untuk Reversal, fitur terpenting adalah kedalaman penetrasi
melewati level. *Wick* penolakan hanya menaikkan skor Reversal sedikit (≤ 0,04 logit) dan efeknya tidak
berubah tajam di ambang 2/3. SHAP adalah aproksimasi kontribusi fitur terhadap skor model, bukan bukti
kausal. LSTM tidak punya padanan TreeSHAP sehingga tidak diinterpretasi di sini.

## 8. Temuan

1. **RQ1 tidak didukung untuk GB maupun LSTM.** Semua interval 95% selisih log loss terhadap B0 dan B1
   memuat 0. Titik tengah GB sedikit di bawah pembanding (−0,0117 dan −0,0082), titik tengah LSTM sedikit
   di atasnya (+0,0109 dan +0,0144).
2. **Keunggulan pada data pengembangan tidak bertahan.** Selisih walk-forward −0,04 (GB) dan −0,05 (LSTM)
   mengecil menjadi −0,01 (GB) dan berbalik menjadi +0,01 (LSTM).
3. **Komposisi kelas bergeser.** Continuation naik menjadi 63,9% (pengembangan 56,6%) dan model
   meremehkannya; ECE Continuation kedua model lebih buruk daripada B0. Ini dugaan penyebab utama temuan 1
   dan 2.
4. **Model tidak pernah memprediksi Reversal sebagai kelas tertinggi**, dan kemampuan memilah Reversal
   mendekati acak (ROC-AUC 0,53 dan 0,50).
5. **RQ2 tidak didukung untuk GB maupun LSTM di semua spread.** SM lebih baik daripada S0 (GB di semua
   spread, LSTM mulai S = 0,15), tetapi tidak lebih baik daripada S1: GB tidak dapat disimpulkan, LSTM lebih
   buruk.
6. **Tidak ada strategi yang menguntungkan di periode uji**, termasuk sebelum biaya. Precision reversal
   16–20%, jauh di bawah titik impas 33,3%. Tidak ada klaim profitabilitas di luar periode ini.

## 9. Integritas eksekusi dan segel putusan

| Butir | Nilai |
| --- | --- |
| Commit kode | `8ee09c4a7eff81dc45e6736c6bd2caec49690ae8` |
| Model dan aturan dibekukan | GB dan LSTM: 29 Nov 2026 00:33 WIB |
| Gladi pada kalibrasi 2024 sebelum pembukaan | 8/8 cek cocok (label, fitur, prediksi, keputusan, metrik; selisih ≤ 1,2·10⁻¹¹) |
| Hash ketiga berkas data uji | cocok dengan manifest (341 sentuhan valid) |
| Data uji dibuka | 29 Nov 2026 18:18:18 WIB, **1 kali** |
| Sidik prediksi sebelum pelabelan | `09ebf0ee5c2525b51aefab123acc15afe36881a7f760f7385be170ef2f66f09f` |
| Berkas beku (hanya-baca) | `prediksi_uji_beku.csv`, `label_uji.csv`, `fitur_uji_gb.csv`, `shap_uji_gb.csv`, `ringkasan_eksekusi.json` di `runs/tesis/eksekusi_uji/beku/` |
| Putusan disegel | 29 Nov 2026 19:44:18 WIB; folder `evaluasi/` hanya-baca; manifest [segel_uji/MANIFEST_EVALUASI_UJI.json](segel_uji/MANIFEST_EVALUASI_UJI.json) |
| Log pembukaan | `log_pembukaan.jsonl` (salinan: [segel_uji/log_pembukaan.jsonl](segel_uji/log_pembukaan.jsonl)): mulai → prediksi_selesai → beku → evaluasi → putusan_dikunci |
| Lingkungan prediksi | GB: Python 3.10.21, LightGBM 4.7.0. LSTM: Python 3.13.14, PyTorch 2.15.0. |

Keempat gambar di `docs/hasil_uji/gambar/` adalah salinan identik berkas di
`runs/tesis/eksekusi_uji/evaluasi/`; SHA-256-nya tercatat di manifest segel.

**Memverifikasi putusan.** Putusan dibuktikan dengan mencocokkan SHA-256 berkas di
`runs/tesis/eksekusi_uji/evaluasi/` terhadap manifest segel. Folder `evaluasi/` sengaja dibuat hanya-baca,
sehingga perintah `python -m model.evaluasi_uji jalankan` tidak lagi dapat menulis ulang hasil di sana.
Bendera `--buka-data-uji` tidak boleh dipakai lagi.

Belum dikerjakan: sensitivitas label (9 kombinasi a × T) dan pembanding responden, yang hanya memakai data
pengembangan.
