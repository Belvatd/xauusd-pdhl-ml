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

## 7. Yang belum dikerjakan

- Label lain (mis. 1/1/12) dengan fitur yang sama.
