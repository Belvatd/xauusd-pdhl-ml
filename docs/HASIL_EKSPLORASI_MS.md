# Hasil Eksplorasi: Fitur Market Structure (BOS/CHoCH), GB, label 2/1/8 (EKSPLORATIF)

**Spesifikasi:** [RENCANA_EKSPLORASI_MS.md](RENCANA_EKSPLORASI_MS.md), dikunci di commit `ad06254`
sebelum fitur dihitung. **Tanggal:** 30 November 2026. **Kode:** `src/model/eksplorasi_ms/`.
**Keluaran:** `runs/tesis/model/eksplorasi_ms/`. Hanya data dev 2016–2023; data uji tidak dibuka.

## 1. Ringkasan

1. **Blok MS tidak membantu.** A+MS lebih baik pada **1 dari 5** lipatan (syarat ≥ 3). Log loss OOF
   gabungan malah naik: 0,9189 → 0,9213 (+0,0024).
2. **Arah tetap tidak terbaca.** AUC arah 0,528 tanpa MS dan 0,528 dengan MS. AUC Netral turun
   sedikit, 0,746 → 0,738.
3. **Fitur inti BOS/CHoCH hampir tidak dipakai model.** Porsi gain MS2, MS4, MS7, dan MS8 sekitar 0%.
   Dari total 15,6% porsi blok MS, sebagian besar datang dari jarak ke swing (MS5 + MS6 = 11,6%),
   yang lebih dekat ke ukuran volatilitas daripada ke arah.
4. Dugaan sebelum dihitung (tidak membantu, AUC arah sekitar 0,5) **sesuai**.

## 2. Pelaksanaan

- Fitur dihitung untuk 1.841 event dev dan 227 event kalibrasi. Frekuensi sama persis dengan
  rencana Bagian 5.
- Uji pemotongan di 4 titik (sampai bar terakhir, 2.068 event): **0 beda**.
- 13 tes unit lulus. Tes mencakup:
  - swing ketat dan konfirmasi 3 bar;
  - break dengan close, termasuk wick yang bukan break;
  - urutan BOS/CHoCH;
  - bar H4/D1 dan kapan dianggap selesai;
  - cermin PDH/PDL;
  - pemotongan dan encoding.
- Model A di run ini mereproduksi log loss model A eksplorasi FVG persis (0,9189).

## 3. Ablation walk-forward (validasi 2019–2023)

| Tahun | A | A+MS | A+MS − A |
|---|---|---|---|
| 2019 | 0,8933 | 0,9051 | +0,0118 |
| 2020 | 0,9657 | 0,9666 | +0,0009 |
| 2021 | 0,9051 | 0,9066 | +0,0015 |
| 2022 | 0,9122 | 0,9135 | +0,0013 |
| 2023 | 0,9188 | 0,9155 | −0,0033 |
| **Gabungan** | **0,9189** | **0,9213** | **+0,0024** |

Kedua himpunan memilih konfigurasi `d2_n100_m50`. Pembanding: B0 0,9698, B1 0,9678.

| Himpunan | AUC arah | AUC Netral |
|---|---|---|
| A | 0,528 | 0,746 |
| A+MS | 0,528 | 0,738 |

Porsi gain kolom MS pada model A+MS:

| Kolom | Porsi gain |
|---|---|
| MS6 jarak swing sisi balik | 6,4% |
| MS5 jarak swing di luar level | 5,2% |
| MS3 umur break | 1,9% |
| MS1_D1 | 1,6% |
| MS1_H4 | 0,4% |
| MS7 = CHoCH | 0,2% |
| MS2, MS4, MS7 = BOS/tidak, MS8 | 0,0% |

## 4. Bacaan per fitur (deskriptif, label dev)

Bagian ini tidak termasuk aturan yang dikunci. Isinya untuk menjelaskan hasil ablation.

| Kolom | AUC arah | AUC Netral |
|---|---|---|
| MS1_H4 | 0,512 | 0,509 |
| MS1_D1 | 0,525 | 0,463 |
| MS2 | 0,487 | 0,503 |
| MS3 | 0,478 | 0,533 |
| MS4 | 0,508 | 0,490 |
| MS5 (906 event terisi) | 0,552 | 0,468 |
| MS6 | 0,495 | 0,588 |
| MS8 | 0,490 | 0,519 |

Porsi Reversal di antara Reversal + Continuation:

| Kondisi | n | Rev / (Rev + Cont) |
|---|---|---|
| MS7 = BOS (tembus swing saat sentuhan) | 509 | 29,7% |
| MS7 = CHoCH | 304 | 31,9% |
| MS7 = tidak ada break | 1.028 | 26,7% |
| MS8 = sweep swing | 476 | 26,8% |
| MS8 = tidak sweep | 1.365 | 29,0% |
| MS1_D1 = +1 (struktur D1 searah tembus) | 946 | 30,4% |
| MS1_D1 = −1 | 895 | 26,3% |

Yang terlihat:

- **Polanya berlawanan dengan intuisi market structure, tetapi selisihnya kecil.**
  - Sweep swing saat sentuhan tidak diikuti lebih banyak reversal (26,8% lawan 29,0%).
  - Break swing (BOS/CHoCH) saat sentuhan malah sedikit lebih sering berbalik daripada yang tidak
    break.
  - Selisih 2–5 poin persen ini masih dalam derau untuk ratusan event.
- **MS5 punya AUC arah tertinggi (0,552), tetapi tidak menolong model.** Makin jauh swing berikutnya
  di arah tembus, makin sering reversal. Ini kemungkinan mengukur ruang gerak (volatilitas), bukan
  struktur. Model sudah punya informasi serupa dari f06/f02.
- **Pada harga acak, semua porsi di atas akan berada di sekitar 1/3.** Nilai yang teramati 26–32%.

## 5. Temuan

Market structure H1/H4/D1 (swing fraktal N = 3, break dengan close) **tidak menambah informasi
arah** sesudah sentuhan PDH/PDL di data pengembangan. Hasil ini sejalan dengan FVG, fitur arah a1–a7,
dan fitur tesis. Data uji tidak dibuka. Dengan hasil dev seperti ini, membukanya hanya akan memberi
angka pasca-hoc tanpa pertanyaan baru.
