# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/eksplorasi_ms/data/fitur_ms_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation |
|---|---|---|---|---|---|---|---|---|---|---|
| f13_wick_penolakan | 100% | 0.519 [0.487; 0.551] | 5% | 6/8 | c1_body_sentuhan -0.57 | 0.554 | tidak | ya | tidak | **tidak** |
| f10_penetrasi | 100% | 0.533 [0.501; 0.566] | 10% | 8/8 | f09_posisi_close +0.74 | 0.445 | tidak | ya | tidak | **tidak** |
| f09_posisi_close | 100% | 0.509 [0.478; 0.542] | 8% | 3/8 | c1_body_sentuhan +0.80 | 0.450 | tidak | tidak | tidak | **tidak** |
| c1_body_sentuhan | 100% | 0.494 [0.464; 0.525] | 3% | 6/8 | f09_posisi_close +0.80 | 0.418 | tidak | ya | tidak | **tidak** |
| c2_rentang_sentuhan | 100% | 0.509 [0.477; 0.542] | 3% | 5/8 | f10_penetrasi +0.73 | 0.421 | tidak | tidak | tidak | **tidak** |
| f07_momentum_pendekatan | 100% | 0.458 [0.425; 0.489] | 9% | 6/8 | c1_body_sentuhan +0.64 | 0.463 | tidak | ya | tidak | **tidak** |
| a1_tren_harian_5 | 100% | 0.515 [0.480; 0.549] | 7% | 4/8 | d1_body_d1 +0.34 | 0.497 | tidak | tidak | ya | **tidak** |
| f06_rezim_volatilitas | 100% | 0.468 [0.436; 0.500] | 8% | 6/8 | f02_rentang_hari_sebelumnya +0.47 | 0.613 | tidak | ya | ya | **tidak** |
| f02_rentang_hari_sebelumnya | 100% | 0.460 [0.429; 0.492] | 7% | 6/8 | f06_rezim_volatilitas +0.47 | 0.593 | tidak | ya | ya | **tidak** |
| f08_waktu_sejak_open_sesi | 100% | 0.478 [0.446; 0.510] | 5% | 7/8 | f03_jarak_level_open_sesi +0.55 | 0.435 | tidak | ya | tidak | **tidak** |
| f03_jarak_level_open_sesi | 100% | 0.473 [0.439; 0.505] | 10% | 6/8 | d1_body_d1 -0.67 | 0.421 | tidak | ya | tidak | **tidak** |
| d1_body_d1 | 100% | 0.504 [0.470; 0.538] | 6% | 3/8 | f03_jarak_level_open_sesi -0.67 | 0.540 | tidak | tidak | tidak | **tidak** |
| d2_wick_d1 | 100% | 0.510 [0.476; 0.544] | 7% | 5/8 | f03_jarak_level_open_sesi +0.53 | 0.412 | tidak | tidak | tidak | **tidak** |
| a6_seberang_tersentuh | 100% | 0.496 [0.481; 0.513] | 0% | 6/8 | f08_waktu_sejak_open_sesi +0.40 | 0.522 | tidak | ya | ya | **tidak** |
| MS1_H4_arah_struktur | 100% | 0.512 [0.484; 0.540] | 2% | 5/8 | a1_tren_harian_5 +0.57 | 0.509 | tidak | tidak | tidak | **tidak** |
| MS1_D1_arah_struktur | 100% | 0.525 [0.499; 0.551] | 4% | 4/8 | a1_tren_harian_5 +0.28 | 0.463 | tidak | tidak | ya | **tidak** |
| MS3_umur_break | 100% | 0.478 [0.447; 0.506] | 2% | 6/8 | f13_wick_penolakan +0.42 | 0.533 | tidak | ya | ya | **tidak** |
| MS4_bos_beruntun | 100% | 0.508 [0.474; 0.543] | 3% | 5/8 | d1_body_d1 +0.37 | 0.490 | tidak | tidak | ya | **tidak** |
| MS5_jarak_swing_terus | 62% | 0.552 [0.511; 0.595] | 18% | 6/8 | a1_tren_harian_5 -0.25 | 0.468 | ya | ya | ya | **ya** |
| MS6_jarak_swing_balik | 99% | 0.495 [0.465; 0.523] | 2% | 4/8 | f09_posisi_close +0.36 | 0.588 | tidak | tidak | ya | **tidak** |
| MS8_sweep_saat_sentuh | 100% | 0.490 [0.463; 0.515] | 2% | 4/8 | f13_wick_penolakan +0.48 | 0.519 | tidak | tidak | ya | **tidak** |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
