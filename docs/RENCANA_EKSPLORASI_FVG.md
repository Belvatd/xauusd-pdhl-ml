# Rencana Eksplorasi: Fitur FVG dan Candle Sentuhan (Gradient Boosting, label 2/1/8)

**Status:** spesifikasi fitur **dikunci** 30 November 2026 oleh peneliti, sebelum fitur dihitung
untuk model dan sebelum label dibaca. Perubahan sesudah ini dicatat sebagai adendum.

**Sifat:** eksploratif, pasca-hoc. Tidak mengubah ketetapan penelitian maupun putusan RQ1/RQ2 yang
disegel. **Hanya Gradient Boosting** (keputusan peneliti, 30 Nov 2026). Itu soal cakupan eksplorasi,
bukan karena LSTM kalah, dan hasilnya tidak dibaca sebagai perbandingan GB vs LSTM.

## 1. Data, label, dan pembagian

Skema tesis yang berlaku (`runs/tesis/`). Label lain diuji sesudah eksplorasi ini selesai.

| Hal | Isi |
|---|---|
| Data | `data/raw/XAUUSD_H1.csv`, run `runs/tesis/data/` (bar mulai 2015 sebagai pemanasan) |
| Pengembangan | 2016–2023, 1.841 event; walk-forward seperti GB tesis |
| Kalibrasi | 2024, 227 event |
| Uji | 2025 – Jul 2026, 341 event. **Sudah dibuka 29 Nov 2026**; dievaluasi sekali lewat berkas `beku/` (pola regresi logistik, Adendum 6) |
| Label | a = 2, b = 1, T = 8 (target reversal 2 ATR, stop 1 ATR); tiga kelas termasuk Netral |
| Event | sentuhan pertama per sesi; bar keputusan = candle sentuhan; entry = close candle sentuhan |

## 2. Konvensi

- **Point-in-time:** hanya bar sampai bar keputusan dan sesi yang sudah selesai.
- **Satuan jarak:** ATR14 H1 pada bar keputusan, kecuali disebut ATR harian (`atr14_d_prev`).
- **Arah:** d = +1 (PDH) / −1 (PDL). Positif = searah tembusan (continuation). Semua fitur
  dicerminkan untuk PDL.
- **Sesi:** 17.00–17.00 NY; urutan candle dihitung sejak 18.00 NY.

## 3. Definisi FVG (dikunci sebelum fitur dihitung)

| Aturan | Isi |
|---|---|
| Jenis | **BISI** (FVG bullish) di candle j: `low[j] > high[j−2]`, zona [high[j−2], low[j]]. **SIBI** (FVG bearish): `high[j] < low[j−2]`, zona [high[j], low[j−2]] |
| Sah | Sesudah candle ketiga (j) tutup. H1: j sebelum candle yang diperiksa. Daily: sesi j sudah selesai |
| Ukuran minimum | ≥ 0,2 × ATR14 timeframe sendiri pada candle j (H1: ATR H1, Daily: ATR harian) |
| Akhir pekan | FVG H1 yang tiga candle-nya melintasi akhir pekan (`hours_since_prev` > 2) dibuang |
| Fresh | Belum ada candle sesudah j yang menembus bibir terdekat zona |
| Belum tertutup (F5, F6) | Belum ada candle sesudah j yang menembus bibir terjauh zona |
| Lookback | H1: 120 candle (~5 sesi). Daily: 20 sesi |

FVG fresh di bawah harga selalu BISI dan di atas harga selalu SIBI (jenis lain pasti sudah
tersentuh), jadi F1–F4 tidak perlu mencatat jenis.

## 4. Daftar fitur

### Blok A — dasar

| Kode | Usulan | Definisi |
|---|---|---|
| f01 | — | Jenis level (PDH = 1, PDL = 0) |
| c1 | #1 | Body candle sentuhan: d·(close − open)/ATR |
| c2 | #1 | Rentang candle sentuhan: (high − low)/ATR |
| f13 | #1, #6 | Wick penolakan: wick sisi level / rentang candle |
| f10 | tambahan | Penetrasi/sweep: d·(ekstrem candle − level)/ATR |
| f09 | #7, #10 | Posisi close: d·(close − level)/ATR |
| f03 | #8 | Jarak level ke open sesi 18.00: d·(level − open sesi)/ATR |
| f06 | tambahan | Rezim volatilitas: ATR H1 / rata-rata ATR H1 120 candle |
| f07 | tambahan | Momentum pendekatan: d·(close − close 6 candle lalu)/ATR |
| d1 | #5 | Body candle D-1: d·(close − open)/rentang D-1 |
| d2 | #5 | Wick D-1 sisi level / rentang D-1 (atas untuk PDH) |
| f02 | #5 | Rentang D-1 / ATR harian |
| a1 | #5 | Tren 5 hari: d·(close D-1 − close D-6)/ATR harian |
| a6 | #9 | Level seberang sudah tersentuh di sesi ini sebelum candle sentuhan (0/1) |
| f04, f05, f08 | #11 | Sesi (Asia/London/NY), hari, urutan candle sejak 18.00 |

### Blok F — FVG

K = **5,57 ATR H1**, tetap: median ATR harian / ATR H1 pada event pengembangan 2016–2023.

| Kode | Usulan | Definisi | Kosong bila |
|---|---|---|---|
| F1 | #2a | Jarak entry ke bibir terdekat FVG H1 fresh ke arah reversal, dalam (0, K] ATR | tidak ada |
| F2 | #2b | Jarak entry ke bibir terdekat FVG H1 fresh ke arah continuation **di luar stop**, dalam (1, K] ATR | tidak ada |
| F3 | #3 | Kedalaman isi FVG **H1** fresh di luar level oleh candle sentuhan: (ekstrem − bibir dekat)/tinggi zona. 0 = baru menyentuh bibir, > 1 = lewat bibir jauh | tidak tersentuh |
| F4 | #3 | Posisi close candle sentuhan terhadap zona F3: (close − bibir dekat)/tinggi zona, dikali d. < 0 = ditolak, 0–1 = di dalam, > 1 = tembus | tidak tersentuh |
| F5 | #4 | Level berada **di dalam** (tegas, bukan di bibir) SIBI H1 untuk PDH / BISI H1 untuk PDL yang belum tertutup, dicek s.d. candle sebelum sentuhan (0/1) | — |
| F6 | #4 | Sama dengan F5 untuk FVG Daily (0/1) | — |

Fresh untuk F1 dan F2 dicek sampai bar keputusan; untuk F3 dan F4 sampai candle sebelum sentuhan.
Jadi FVG yang dimakan candle sentuhan masuk ke F3/F4, bukan ke F2.

Gambaran: `rencana_fvg/ilustrasi_F5_F6.png` (F5/F6) dan `rencana_fvg/ilustrasi_F3_F4_h1.png`
(F3/F4: ditolak, di dalam, tembus), dari event pengembangan. Arti f06, f07, dan f10 ada di
`rencana_fvg/ilustrasi_f06_f07_f10.png`. Skripnya ada di `rencana_fvg/skrip/`.

## 5. Frekuensi di data pengembangan (2016–2023, tanpa label)

| Fitur | Event terisi | Catatan |
|---|---|---|
| F1 | 58,7%; 31,1% dalam 2 ATR (target reversal) | median jarak 1,9 ATR |
| F2 | 17,8% | median jarak 2,4 ATR |
| F3/F4 | 84 event (4,6%), 7–15 per tahun | kedalaman median 0,59 |
| F5 | 272 (14,8%) | zona searah (BISI di PDH) hanya 1 event, diabaikan |
| F6 | 200 (10,9%) | zona searah 15 event, diabaikan |

## 6. Catatan kritis

1. **Data uji bukan data buta.** 2025–2026 sudah dibuka dan didiagnosis (rezim 2025–26, kegagalan
   reversal PDH). Model ini dirancang sesudah itu, sehingga hasil ujinya eksploratif. Konfirmasi sah
   hanya dari data sesudah Juli 2026.
2. **F3/F4 jarang.** 84 event dalam 8 tahun, sekitar 10 per tahun. GB dengan ukuran daun minimum
   puluhan event hampir tidak bisa memecah pada fitur ini. Hasil F3/F4 kemungkinan besar tidak
   terbaca; itu bukan bukti bahwa kasusnya tidak penting.
3. **Versi Daily #3 ditinggalkan.** Pada versi Daily, sebagian besar kasus (140 dari 174 pada data
   2010–2019) adalah SIBI yang dibentuk D-3..D-1. Bibir bawahnya = high D-1 = PDH, sehingga setiap
   sentuhan otomatis "mengisi" zona itu. Versi H1 tidak punya kasus seperti itu (0 dari 84).
   Kasus serupa pada F6 (level tepat di bibir) dibuang lewat syarat "di dalam secara tegas".
4. **Blok A sebagian besar sudah ada di GB tesis** (f03, f06, f07, f09, f10, f13, f02, f04, f05,
   f08). Di label 1/1/12 (Adendum 13) AUC arah kolom-kolom ini 0,46–0,54. Nilai baru eksplorasi ini
   ada di blok F dan d1/d2.
5. **Rancangan ablation:** model A (blok A) dan model A+F, keduanya walk-forward dengan kisi dan
   aturan GB tesis. Blok F dinilai membantu bila log loss OOF A+F lebih kecil daripada A pada
   mayoritas lipatan. Aturan ini ditetapkan sebelum fitur dihitung.
6. **K dipilih tanpa label.** Alternatif "jangkauan harga sesudah keputusan" ditolak karena dekat
   dengan label.
7. **Risiko rezim** pada a1, d1, dan d2 (tren harian). Efeknya wajib dilaporkan per tahun.

## 7. Adendum: label 1/1/12 (30 November 2026, sebelum fitur dan label 1/1/12 dibaca)

Permintaan peneliti: eksplorasi yang sama, data mulai 2016, label diganti 1/1/12.

| Hal | Isi |
|---|---|
| Run data | `runs/fvg_1_1_12/` dari `configs/fvg_1_1_12.json` (pipeline yang sama). Bar dan sesi identik dengan run tesis; event dev 1.751, kalibrasi 216, uji 330 (lebih sedikit karena jendela 12 candle lebih sering melintasi akhir pekan) |
| Label | a = 1, b = 1, T = 12, k = 0. Pada dev: Reversal 819, Continuation 902, Netral 30 |
| Fitur | Sama persis dengan Bagian 3–4: definisi FVG, K = 5,57 ATR H1 (tetap), batas stop 1 ATR. Target reversal sekarang 1 ATR, jadi frekuensi "F1 dalam target" dilaporkan pada 1 ATR |
| Model | GB saja, tiga kelas seperti sebelumnya (Netral tetap kelas sendiri walau hanya ~2%), grid dan aturan pemilihan sama. Parameter Kunci-1 selain a/b tetap; a/b diganti 1/1 untuk nilai harapan R |
| Pembanding | B0/B1 dihitung ulang dengan label 1/1/12 (walk-forward yang sama) |
| Aturan bacaan | Sama: blok F membantu bila log loss OOF A+F < A pada ≥ 3 dari 5 lipatan |

**Dugaan sebelum dihitung:** keunggulan model A di label 2/1/8 datang dari Netral. Di 1/1/12 Netral
hampir hilang dan label praktis hanya soal arah, yang selama ini tidak terbaca (Adendum 13 pada data
2010 berakhir setara B0). Dugaannya model A dan A+F ≈ B0, dan blok F tidak membantu.

**Data uji:** label uji 1/1/12 tidak dihitung pada tahap ini. Membukanya keputusan peneliti
sesudah model dibekukan.

## 8. Adendum: uji data 1/1/12 (30 November 2026, sebelum data uji 1/1/12 dibuka)

Peneliti meminta data uji label 1/1/12 dibuka untuk menjawab: apakah tebakan arah model lebih baik
daripada "selalu continuation"? Pada OOF 2019–2023 (pasca-hoc), aturan keputusan δ = 0,1 memberi
+0,069R per transaksi (657 transaksi), sedangkan "selalu continuation" memberi +0,054R per event.

| Hal | Isi |
|---|---|
| Model | Model akhir A dan A+F (`d2_n100_m20`), dilatih sekali pada dev 2016–2023, τ pada 2024 (A 1,0931; A+F 1,0770), m dari Netral dev. Gladi 2024 cocok persis |
| Perbandingan utama | Aturan keputusan **model A** (δ = 0,1) vs **S2 "selalu continuation"**, R bersih per event pada setiap spread di grid. **Model A mengalahkan S2 bila batas bawah IK 95% ΔR̄ > 0 pada setiap spread** (bootstrap klaster mingguan, seed tetap) |
| Pendukung | Ketepatan transaksi aturan keputusan (IK Wilson 95%) vs porsi Continuation; RQ1/RQ2 seperti evaluasi tesis dengan B0/B1 dari dev 1/1/12; semua angka yang sama untuk A+F (deskriptif) |
| Data | 330 event uji valid, 2025-01-02 – 2026-07-31. Hash berkas uji dicek terhadap manifest dan acuan sebelum diurai; prediksi dicatat sebelum label dibaca |

**Dugaan:** dengan 330 event, selisih sekecil +0,015R per transaksi hampir pasti tidak dapat
disimpulkan. Hasilnya eksploratif: periode 2025–2026 sudah diketahui peneliti dari evaluasi
sebelumnya.

## 9. Adendum: fitur FVG versi ya/tidak (30 November 2026, PASCA-HOC)

Peneliti menjelaskan bahwa F1–F3 dimaksudkan sebagai informasi **ada/tidak**, bukan jarak atau
kedalaman, dan F4 tidak diperlukan. Data uji kedua label sudah dibuka, jadi adendum ini hanya
dievaluasi pada **data pengembangan** (walk-forward 2019–2023). Data uji tidak dibuka lagi untuk
versi ini.

| Kode | Definisi baru |
|---|---|
| F1b | 1 bila ada FVG H1 fresh yang bibir terdekatnya berada di antara entry dan **level seberang** (PDH → sampai PDL), dicek s.d. bar keputusan |
| F2b | 1 bila ada FVG H1 fresh ke arah tembus di luar stop, dalam (1; 5,57] ATR (= F2 terisi) |
| F3b | 1 bila candle sentuhan masuk ke FVG H1 fresh di luar level (= F3 terisi) |
| F4 | dibuang |
| F5, F6 | tetap |

Himpunan: A (sama) dan A+Fb (A + F1b, F2b, F3b, F5, F6). Aturan bacaan sama: blok Fb membantu bila
log loss OOF A+Fb < A pada ≥ 3 dari 5 lipatan. Dijalankan untuk label 2/1/8 dan 1/1/12.

**Dugaan:** F2b dan F3b hanya membuang informasi dari F2/F3 (ada/tidak sudah tersirat dari nilai
kosong), dan F1b sama dengan "F1 terisi" pada 92,9% event dev. Hasilnya diperkirakan tidak berubah.

## 10. Adendum: model A dengan label 2/1/12 (1 Desember 2026, sebelum label 2/1/12 dibaca)

Permintaan peneliti: model A dikembangkan ulang dengan label 2/1/12, mengikuti tahap pengembangan
tesis: pelabelan → walk-forward pemilihan konfigurasi GB → model akhir → kalibrasi → aturan keputusan
→ metrik klasifikasi lengkap. **Berhenti di validasi 2024**; data uji tidak dibuka.

| Hal | Isi |
|---|---|
| Run data | `runs/fvg_2_1_12/` dari `configs/fvg_2_1_12.json` (pipeline yang sama). Bar dan sesi harus identik dengan run tesis |
| Label | a = 2, b = 1, T = 12, k = 0. Target reversal 2 ATR, stop 1 ATR, horizon 12 candle H1 |
| Fitur | Blok A dan F sama persis dengan Bagian 3–4 (K = 5,57 ATR H1, batas stop 1 ATR). Laporan hanya membahas **model A**; A+F ikut dihitung oleh pipeline |
| Model | GB tiga kelas, grid, seed, dan aturan pemilihan walk-forward 2019–2023 sama dengan tesis. Parameter Kunci-1 selain T tetap (a/b = 2/1 seperti tesis) |
| Pembanding | B0/B1 dihitung ulang dengan label 2/1/12 (walk-forward yang sama) |
| Kalibrasi dan keputusan | τ pada 2024 (temperature scaling), m_rev/m_cont dari rata-rata R event Netral dev 2/1/12, δ ∈ {0; 0,1; 0,2; 0,3}, δ = 0,1 utama. Titik impas tetap 33,3% (Reversal) dan 66,7% (Continuation) |
| Evaluasi | OOF 2019–2023 dan validasi 2024: RQ1-gaya (log loss, Brier, ECE vs B0/B1), aturan keputusan, dan metrik klasifikasi lengkap (seperti laporan 2/1/8 dan 1/1/12) |

**Dugaan sebelum dihitung:** horizon 12 candle membuat Netral lebih jarang daripada 2/1/8 (sekitar 20%).
Keunggulan model A atas B0 tetap datang dari Netral, sehingga mengecil bersama porsinya. AUC arah
(Reversal vs Continuation) tetap sekitar 0,5.

**Data uji:** label uji 2/1/12 tidak dihitung. Membukanya keputusan peneliti sesudah hasil dev dan 2024
dilaporkan, lewat adendum tersendiri.

## 11. Adendum: kaskade Netral → arah untuk label 2/1/12 (2 Desember 2026, PASCA-HOC, sebelum dijalankan)

Permintaan peneliti: mencoba model dua tahap. Alasannya: Netral terbaca (AUC 0,70–0,75), arah lemah
(AUC 0,557), sehingga memisahkan kedua tugas mungkin memberi peluang yang lebih baik. Hanya data dev dan
kalibrasi 2024; data uji tidak dibuka.

| Hal | Isi |
|---|---|
| Data | `runs/fvg_2_1_12/`, fitur blok A (17 kolom, encoding sama dengan model A), label 2/1/12 |
| Tahap N | LightGBM biner Netral vs bukan-Netral, semua event |
| Tahap D | LightGBM biner Reversal vs Continuation, dilatih **hanya pada event bukan-Netral** |
| Grid dan pemilihan | Per tahap: grid Kunci-1 (8 konfigurasi), learning rate, seed, purging, dan aturan pemilihan (log loss OOF terkecil, toleransi seri, lalu paling sederhana) sama dengan GB tesis. Log loss biner tahap D dihitung pada event validasi bukan-Netral |
| Gabungan | p_net = p_N; p_rev = (1 − p_N)·p_D; p_cont = (1 − p_N)·(1 − p_D) |
| Pembanding | Model A tiga kelas 2/1/12 (d2_n100_m50) pada lipatan yang sama |
| Aturan bacaan (utama) | Kaskade **lebih baik** bila log loss tiga kelas OOF lebih kecil daripada model A pada ≥ 3 dari 5 lipatan |
| Pendukung | AUC arah (p_D vs skor arah model A) dan AUC Netral dengan IK bootstrap klaster mingguan dan selisih berpasangan; aturan keputusan δ = 0,1 (m dari Netral dev, sama dengan model A) |
| 2024 | Kedua tahap dilatih ulang pada seluruh dev dengan konfigurasi terpilih, tanpa τ. Dibandingkan dengan model A tanpa τ. Hanya pelaporan |

**Dugaan sebelum dijalankan:** model tiga kelas sudah memisahkan Netral secara implisit, jadi kaskade
memberi log loss setara (selisih < 0,005) dan AUC arah setara. Tahap D dilatih pada data yang lebih
sedikit (tanpa Netral), sehingga keuntungannya, kalau ada, kecil.
