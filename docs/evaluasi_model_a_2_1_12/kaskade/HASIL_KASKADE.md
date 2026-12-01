# Hasil Kaskade Netral → Arah (label 2/1/12, EKSPLORATIF)

Rencana: RENCANA_EKSPLORASI_FVG Bagian 11 (dikunci di commit `9c3f4ff` sebelum dijalankan). Data dev
2016–2023 dan kalibrasi 2024. Data uji tidak dibuka.

## Desain

| Tahap | Tugas | Data latih | Konfigurasi terpilih | Log loss biner OOF |
|---|---|---|---|---|
| N | Netral vs bukan-Netral | Semua event | d2_n100_m50 | 0,3023 |
| D | Reversal vs Continuation | Hanya event bukan-Netral | d2_n100_m50 | 0,6112 |

Gabungan: p_net = p_N; p_rev = (1 − p_N)·p_D; p_cont = (1 − p_N)·(1 − p_D). Pembandingnya model A tiga
kelas 2/1/12 pada lipatan yang sama.

## Hasil

| | Kaskade | Model A | Selisih (kaskade − A) [IK 95%] |
|---|---|---|---|
| **Log loss OOF 2019–2023** | 0,8529 | **0,8514** | +0,0015 [−0,0042; +0,0068] |
| Lipatan dengan kaskade lebih baik | 2 dari 5 (2021, 2022) | | syarat ≥ 3: **tidak lebih baik** |
| AUC arah OOF | 0,552 [0,510; 0,595] | **0,557** | −0,005 [−0,024; +0,013] |
| AUC Netral OOF | 0,691 | **0,696** | |
| SM δ = 0,1, OOF: Rev / Cont / tidak | 367 / 173 / 560 | 360 / 196 / 544 | |
| SM δ = 0,1, OOF: R per event [IK] | +0,010 [−0,039; +0,059] | **+0,039** [−0,009; +0,092] | |
| Log loss 2024 (tanpa τ) | 0,8576 | **0,8540** | +0,0036 [−0,0066; +0,0135] |
| AUC arah 2024 | 0,537 [0,444; 0,639] | **0,565** | −0,028 [−0,073; +0,022] |
| AUC Netral 2024 | **0,765** | 0,754 | |
| SM δ = 0,1, 2024: R per event [IK] | +0,055 [−0,060; +0,181] | **+0,080** [−0,033; +0,205] | |

Per lipatan (log loss OOF):

| Tahun | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|
| Kaskade | 0,8585 | 0,9021 | **0,8640** | **0,8264** | 0,8136 |
| Model A | **0,8545** | **0,8963** | 0,8675 | 0,8277 | **0,8106** |

## Bacaan

1. **Menurut aturan yang dikunci, kaskade tidak lebih baik.** Kaskade unggul di 2 dari 5 lipatan
   (syarat 3), dan log loss gabungannya sedikit lebih buruk. Semua selisih berada dalam IK yang memuat
   nol. Dugaan sebelum dijalankan ("setara, selisih < 0,005") sesuai.
2. **Memisahkan tugas tidak menambah informasi arah.** AUC arah tahap D (0,552) tidak lebih tinggi
   daripada skor arah model tiga kelas (0,557). Model tiga kelas sudah memisahkan Netral secara
   implisit, dan tahap D kehilangan 192 event Netral dari data latihnya.
3. **Aturan keputusan justru lebih lemah** (+0,010R vs +0,039R per event OOF), walau kedua IK memuat
   nol.
4. Satu-satunya keunggulan kecil ada di AUC Netral 2024 (0,765 vs 0,754), dan itu hanya pada 20 event
   Netral.

**Kesimpulan:** kaskade Netral → arah tidak memperbaiki model A 2/1/12. Batasnya tetap pada informasi
arah di fitur, bukan pada cara model menyusun tugas.

## Pemeriksaan

- Log loss model A 2024 tanpa τ yang dihitung ulang (0,853985) sama dengan catatan model akhir
  ("sebelum").
- Aturan keputusan model A OOF yang dihitung ulang (360 / 196 / 544, +0,039R) sama dengan laporan
  utama.
- Skrip: `skrip/kaskade.py`. Angka: `kaskade.json`. Peluang OOF kaskade: `kaskade_oof.csv`.
