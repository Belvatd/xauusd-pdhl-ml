# Hasil Eksplorasi FVG: Ablation Walk-Forward (Gradient Boosting, label 2/1/8)

> **EKSPLORATIF / PASCA-HOC.** Spesifikasi: `docs/RENCANA_EKSPLORASI_FVG.md` (dikunci `47e4de1`).
> Kode dan aturan bacaan di-commit sebelum label dibaca (`9a7d00f`). Hanya data pengembangan
> 2016–2023; data kalibrasi 2024 dan data uji belum dipakai.

**Tanggal:** 30 November 2026. **Keluaran:** `runs/tesis/model/eksplorasi_fvg/`.
**Perintah:** `PYTHONPATH=src <venv GB> -m model.eksplorasi_fvg semua --config configs/tesis.json`.

## 1. Pemeriksaan fitur

- 1.841 event dev dan 227 event kalibrasi. Uji pemotongan pada 4 titik: tidak ada beda.
- Frekuensi blok F sama persis dengan spesifikasi §5: F1 58,7%, F2 17,8%, F3/F4 84 event, F5 272,
  F6 200. Median ATR harian/ATR H1 yang dihitung ulang = 5,5699 (spesifikasi K = 5,57).
- Kolom yang sama dengan GB tesis (f01–f10, f13, dan penanda B1) identik untuk setiap event.

## 2. Hasil ablation

Validasi 2019–2023, grid dan aturan pemilihan GB tesis. Kedua himpunan memilih `d2_n100_m50`.

| Tahun | A | A+F | A+F − A |
|---|---|---|---|
| 2019 | 0,8933 | 0,8887 | −0,0046 |
| 2020 | 0,9657 | 0,9687 | +0,0030 |
| 2021 | 0,9051 | 0,9004 | −0,0047 |
| 2022 | 0,9122 | 0,9127 | +0,0005 |
| 2023 | 0,9188 | 0,9191 | +0,0003 |
| **Gabungan** | **0,9189** | **0,9177** | **−0,0011** |

**Bacaan aturan:** A+F lebih baik pada 2 dari 5 lipatan (2019, 2021); syarat ≥ 3.
**Blok F tidak membantu** menurut aturan yang ditetapkan sebelum dihitung.

| Himpunan | Log loss OOF | − B0 | − B1 |
|---|---|---|---|
| GB tesis (15 fitur) | 0,9282 | −0,0416 | −0,0396 |
| A | 0,9189 | −0,0509 | −0,0489 |
| A+F | 0,9177 | −0,0521 | −0,0500 |

Porsi gain model A+F (dilatih pada seluruh dev): blok F 4,2% (F1 2,3%, F2 1,7%, F5 0,1%, F6 0,1%,
F3/F4 0%). Lima teratas: f08 24,3%, f06 12,3%, f02 7,4%, sesi London 7,4%, c2 5,6%.

## 3. Dari mana perbaikan log loss datang (deskriptif, pasca-hoc)

AUC pada OOF 2019–2023 (1.152 event), konfigurasi terpilih masing-masing:

| Himpunan | Reversal vs lainnya | Netral vs lainnya | Arah (Reversal vs Continuation, tanpa Netral) |
|---|---|---|---|
| GB tesis | 0,560 | 0,730 | 0,514 |
| A | 0,574 | 0,746 | 0,528 |
| A+F | 0,581 | 0,748 | 0,535 |

## 4. Temuan

1. **FVG tidak menambah informasi arah yang berarti.** AUC arah naik dari 0,528 ke 0,535 dan log
   loss gabungan turun 0,0011. Arah tetap hampir lempar koin, sama dengan semua eksplorasi
   sebelumnya.
2. **F3/F4 tidak dipakai model sama sekali** (gain 0%). Ini sesuai perkiraan di rencana: 84 event
   dalam 8 tahun terlalu sedikit. Hasil ini tidak membuktikan bahwa kasus "candle mengisi FVG" tidak
   penting; datanya saja yang terlalu jarang.
3. **Model A lebih baik daripada GB tesis** (0,9189 vs 0,9282). Perbaikannya terutama di Netral
   (AUC 0,730 → 0,746), bukan di arah. Model A berbeda dari GB tesis pada c1, c2, d1, d2, a1, a6
   (masuk) dan f11, f12, f14, f15 (keluar). Perbandingan ini **tidak** ditetapkan sebelum dihitung
   dan GB tesis sudah disegel, jadi angka ini hanya deskriptif. Model A tidak boleh menggantikan GB
   tesis.
4. Fitur yang paling berguna tetap fitur "kapan" (f08 waktu sejak open sesi, f06 rezim volatilitas,
   sesi London), sama dengan diagnosis hasil negatif sebelumnya.

## 5. Model akhir dan kalibrasi 2024

Konfigurasi `d2_n100_m50` untuk kedua model, dilatih sekali pada dev (purging seperti GB tesis).

| Model | τ | Log loss 2024 sebelum → sesudah τ | B0 | B1 |
|---|---|---|---|---|
| A | 1,0510 | 0,9390 → 0,9386 | 0,9967 | 1,0013 |
| A+F | 1,0538 | 0,9406 → 0,9402 | 0,9967 | 1,0013 |

m_rev = 0,5627 (Netral dev). Gladi 2024 dengan alur pembukaan uji yang sama menghasilkan log loss
yang identik dengan model akhir untuk kedua model.

## 6. Rencana evaluasi data uji (ditetapkan sebelum dibuka, 30 Nov 2026)

Peneliti meminta data uji dibuka. Aturannya ditetapkan di sini sebelum data uji dibaca.

- **Kedua model (A dan A+F) dievaluasi.** Tidak ada pemilihan model sesudah melihat hasil uji.
- Data uji 2025 – Jul 2026 dibaca lewat izin protokol (hash kunci uji dicek). Prediksi kedua model
  dan SHA-256-nya dicatat di log **sebelum** label dibaca.
- Kriteria sama dengan evaluasi tesis: RQ1 (log loss terhadap B0/B1, bootstrap klaster mingguan,
  seed tetap), RQ2 (aturan keputusan δ = 0,1 terhadap S0/S1 pada setiap spread). B0/B1 diambil dari
  model akhir GB tesis yang sudah disegel.
- Tambahan deskriptif: selisih log loss A+F − A dengan IK 95% bootstrap yang sama.
- Hasilnya **eksploratif**: data uji sudah pernah dibuka untuk GB/LSTM tesis, dan fitur ini dirancang
  sesudah hasil itu diketahui. Hasil ini tidak mengubah putusan tesis dan tidak dipakai memilih model.

## 7. Hasil data uji (dibuka 30 Nov 2026 15:46, commit `c96d154`)

341 event (Reversal 62, Continuation 218, Netral 61), 83 minggu, 2025-01-02 – 2026-07-30. Prediksi
kedua model dicatat di log sebelum label dibaca. Keluaran:
`runs/tesis/model/eksplorasi_fvg/uji/20261130-154649/`.

**RQ1** (IK 95% bootstrap klaster mingguan, 2.000 ulangan):

| Model | Log loss | − B0 [IK 95%] | − B1 [IK 95%] | Putusan |
|---|---|---|---|---|
| A | 0,8955 | −0,0196 [−0,0524; +0,0125] | −0,0161 [−0,0478; +0,0146] | tidak didukung |
| A+F | 0,8989 | −0,0162 [−0,0482; +0,0157] | −0,0127 [−0,0440; +0,0183] | tidak didukung |

B0 0,9151; B1 0,9116; GB tesis pada data yang sama 0,9034 (acuan).
**A+F − A = +0,0034 [−0,0009; +0,0076]**; A+F lebih buruk pada 93% ulangan bootstrap.

| Model | AUC arah (tanpa Netral) | AUC Netral | Recall Reversal |
|---|---|---|---|
| A | 0,482 | 0,712 | 0 |
| A+F | 0,469 | 0,711 | 0 |

**RQ2** (δ = 0,1): tidak didukung pada spread mana pun untuk kedua model.

| Strategi | Transaksi | Σ R kotor | R̄ per event (spread 0) |
|---|---|---|---|
| SM model A | 150 (129 reversal, 21 continuation) | −25,2 | −0,074 |
| SM model A+F | 143 (126 reversal, 17 continuation) | −27,2 | −0,080 |
| S0 selalu reversal | 341 | −67,5 | −0,198 |
| S1 aturan wick | – | −2,2 | −0,007 |

SM lebih baik daripada S0 (IK positif pada semua spread), tetapi lebih buruk daripada S1 (IK negatif
pada sebagian spread).

## 8. Temuan sesudah data uji

1. **FVG tidak membantu di data uji.** Arah selisihnya bahkan sedikit memperburuk (+0,0034), sama
   dengan bacaan ablation pada dev.
2. **Model A memberi log loss uji terendah sejauh ini** (0,8955 vs GB tesis 0,9034), tetapi belum
   lebih baik daripada B0/B1 secara meyakinkan. Perbaikannya berasal dari Netral (AUC 0,71), bukan
   arah.
3. **Arah tidak terprediksi di 2025–2026** (AUC 0,47–0,48, di bawah lempar koin). Model tidak pernah
   menebak Reversal sebagai kelas teratas.
4. **Pilihan reversal tetap merugi**, seperti GB tesis: sebagian besar transaksi reversal muncul
   karena peluang Netral ("harga tidak bergerak jauh"), bukan karena model membaca pembalikan.

## 9. Label 1/1/12 (data 2016, rencana Bagian 7; kode `5d3473c`)

Run `runs/fvg_1_1_12/`: dev 1.751 event (Reversal 819, Continuation 902, Netral 30), kalibrasi 216.
Fitur dihitung dengan kode yang sama; uji pemotongan pada 4 titik tidak ada beda. Frekuensi: F1
59,1% (13,9% dalam target 1 ATR), F2 17,6%, F3/F4 80 event, F5 257, F6 193. Median ATR harian/ATR H1
= 5,5719 (K tetap 5,57). B0/B1 dihitung ulang untuk label ini.

| Tahun | A | A+F | A+F − A |
|---|---|---|---|
| 2019 | 0,7797 | 0,7719 | −0,0077 |
| 2020 | 0,8034 | 0,8096 | +0,0062 |
| 2021 | 0,7923 | 0,7906 | −0,0016 |
| 2022 | 0,7607 | 0,7623 | +0,0016 |
| 2023 | 0,7336 | 0,7372 | +0,0036 |
| **Gabungan** | **0,7741** | **0,7745** | **+0,0004** |

Kedua himpunan memilih `d2_n100_m20`. **Bacaan aturan:** A+F lebih baik pada 2 dari 5 lipatan;
**blok F tidak membantu.**

| Himpunan | Log loss OOF | − B0 (0,7706) | − B1 (0,7705) | AUC arah | AUC Netral |
|---|---|---|---|---|---|
| A | 0,7741 | +0,0035 | +0,0036 | 0,538 | 0,663 |
| A+F | 0,7745 | +0,0039 | +0,0040 | 0,532 | 0,670 |

Porsi gain blok F 7,1%. Fitur dengan gain terbesar: a1 tren 5 hari 15,4%, f08 12,4%, f03 8,5%.

**Temuan 1/1/12:**

1. **Dugaan terpenuhi.** Kedua model **lebih buruk daripada B0 dan B1** di data pengembangan. Begitu
   Netral hilang dari label, keunggulan model ikut hilang, sama dengan Adendum 13 pada data 2010.
2. **FVG tetap tidak membantu**, dan selisihnya (+0,0004) jauh di dalam derau.
3. AUC arah sedikit di atas 0,5 (0,53–0,54), tetapi tidak cukup untuk mengalahkan tebakan frekuensi
   kelas. Fitur terkuat sekarang tren harian (a1), yang sebelumnya terbukti bergantung pada rezim.
4. **Model akhir dan data uji tidak dikerjakan.** Dengan log loss pengembangan yang sudah kalah dari
   B0, kriteria RQ1 di data uji praktis tidak mungkin terpenuhi. Membukanya tetap keputusan
   peneliti.

## 10. Data uji label 1/1/12 (dibuka 30 Nov 2026 16:10, commit `9ca3f62`)

Aturan: rencana Bagian 8. 330 event (Reversal 137, Continuation 191, Netral 2), semuanya berlabel.
Prediksi dicatat di log sebelum label dibaca. Keluaran:
`runs/fvg_1_1_12/model/eksplorasi_fvg/uji/20261130-161021/`.

**Perbandingan utama: aturan keputusan model A (δ = 0,1) vs S2 "selalu continuation"**

| Spread (USD) | R̄ SM model A | R̄ S2 | ΔR̄ [IK 95%] |
|---|---|---|---|
| 0 | +0,0091 | +0,1640 | −0,1549 [−0,2660; −0,0458] |
| 0,15 | +0,0040 | +0,1512 | −0,1472 [−0,2583; −0,0390] |
| 0,25 | +0,0007 | +0,1427 | −0,1421 [−0,2531; −0,0339] |
| 0,35 | −0,0027 | +0,1342 | −0,1369 [−0,2479; −0,0290] |
| 0,5 | −0,0077 | +0,1215 | −0,1292 [−0,2405; −0,0213] |
| 1 | −0,0246 | +0,0790 | −0,1036 [−0,2145; +0,0025] |

**Model A tidak mengalahkan S2. Sebaliknya, S2 lebih baik secara meyakinkan pada spread 0–0,5.**
Σ R kotor: SM +3,0 vs S2 +54,1.

| | Model A | Model A+F |
|---|---|---|
| Transaksi aturan keputusan | 139 (47 reversal, 92 continuation) | 146 (49 reversal, 97 continuation) |
| Ketepatan transaksi [IK Wilson 95%] | 51,1% [42,9; 59,2] | 52,7% [44,7; 60,7] |
| S2 benar | 57,9% [52,5; 63,1] | sama |
| 20% paling yakin continuation benar | 55,4% | 58,5% |
| 20% paling yakin reversal benar | 43,1% | 44,6% |
| AUC arah | 0,501 | 0,503 |
| Log loss (B0 0,7240; B1 0,7210) | 0,7384 | 0,7371 |
| − B0 [IK 95%] | +0,0144 [−0,0075; +0,0351] | +0,0131 [−0,0089; +0,0341] |

RQ1 dan RQ2 tidak didukung untuk kedua model. Porsi Continuation: PDH 61,3%, PDL 54,2%.

**Temuan:**

1. **"Sinyal tebakan yakin" di OOF tidak bertahan.** Di 2019–2023, 20% tebakan continuation paling
   yakin benar 59,7%. Di data uji hanya 55,4%, lebih rendah daripada porsi Continuation keseluruhan
   (58%). Seleksi model tidak menambah apa pun di atas tebakan "selalu continuation".
2. **Arah tepat acak di data uji** (AUC 0,50). Ketepatan transaksi 51% berada di sekitar titik impas
   1:1, sehingga aturan keputusan hampir nol R.
3. **Yang untung di 2025–2026 adalah "selalu continuation"** (+0,16R per event). Itu cerminan reli
   emas, bukan kemampuan model. S2 tidak diusulkan sebagai strategi: aturan itu tidak diuji sebagai
   hipotesis sebelumnya, dan di label 2/1/8 kalibrasi 2024 ia merugi.
4. Untuk pertanyaan peneliti ("minimal 55–60%"): pada data yang belum dipakai melatih, ketepatan
   arah model 51%. IK-nya (43–59%) terlalu lebar untuk menutup kemungkinan 55%, tetapi juga sama
   sekali tidak mendukungnya.

## 11. Adendum fitur FVG ya/tidak (rencana Bagian 9; PASCA-HOC, data dev; kode `01126f0`)

F1b (ada FVG fresh sampai level seberang), F2b (ada FVG fresh di luar stop sampai 5,57 ATR), F3b
(candle sentuhan masuk ke FVG fresh), F5, F6; F4 dibuang. F1b lolos uji pemotongan.

| Label | A | A+Fb | A+Fb − A | Lipatan A+Fb lebih baik | B0 | Porsi gain blok Fb |
|---|---|---|---|---|---|---|
| 2/1/8 | 0,9189 | 0,9191 | +0,0002 | 2 dari 5 | 0,9698 | 0,1% |
| 1/1/12 | 0,7741 | 0,7762 | +0,0021 | 2 dari 5 | 0,7706 | 1,7% |

Frekuensi F1b di dev: 988 event (2/1/8) dan 943 event (1/1/12).

**Temuan:** versi ya/tidak juga **tidak membantu** pada kedua label, dan model hampir tidak memakainya
(gain ≤ 1,7%). Ini sesuai dugaan: "ada atau tidak" sudah tersirat dari nilai kosong pada versi jarak,
dan F1b hanya berbeda dari "F1 terisi" pada sekitar 7% event. Data uji tidak dibuka untuk versi ini.

## 12. Sensitivitas m_rev, model A label 2/1/8 (PASCA-HOC, sesudah data uji dibuka)

m_rev (rata-rata R reversal event Netral dev, 0,563) diganti 0–1,0 tanpa mengubah peluang model;
m_cont = −m_rev/2, δ = 0,1. Detail, tabel, dan gambar ada di
[evaluasi_model_a_218/EVALUASI_MODEL_A_2_1_8.md](evaluasi_model_a_218/EVALUASI_MODEL_A_2_1_8.md)
Bagian 5.10.

| m_rev | OOF ΣR | 2024 ΣR | Uji ΣR | Uji: Rev / Cont |
|---|---|---|---|---|
| 0 | +22,9 | +6,0 | −5,6 | 30 / 81 |
| 0,563 (dipakai) | +15,1 | +22,1 | −25,2 | 129 / 21 |
| 1,0 | +11,9 | +10,8 | −49,9 | 205 / 7 |

(spread 0; S2 selalu continuation: OOF +15,3, 2024 −9,3, uji +33,8)

**Temuan:** m_rev hanya menggeser campuran Reversal dan Continuation. Data dev tidak menunjuk satu nilai
(OOF tanpa pola, 2024 paling baik di 0,56–0,7). Uji paling baik di 0, tetapi tetap rugi dan kalah dari
S2. R reversal event Netral rata-rata positif di setiap periode (0,43–0,64), jadi 0 tidak didukung data.
Kesimpulan RQ2 tidak berubah.
