# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/ab_dev.csv`, `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/lk_dev.csv`, `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/vo_dev.csv`, `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/ap_dev.csv`, `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/mt_dev.csv`, `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/wf_dev.csv`. Label 2/1/12, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AB1_jarak_b50_terus | 100% | 0.529 [0.498; 0.559] | 9% | 6/8 | f06_rezim_volatilitas -0.16 | 0.454 | tidak | ya | ya | **tidak** | 0.817 |
| AB2_jarak_b50_balik | 100% | 0.472 [0.439; 0.507] | 8% | 6/8 | f06_rezim_volatilitas -0.18 | 0.487 | tidak | ya | ya | **tidak** | 0.870 |
| AB3_jarak_b100_terus | 100% | 0.529 [0.500; 0.559] | 8% | 6/8 | f06_rezim_volatilitas -0.16 | 0.490 | tidak | ya | ya | **tidak** | 0.787 |
| AB4_jarak_b10_terus | 100% | 0.522 [0.492; 0.553] | 9% | 6/8 | f02_rentang_hari_sebelumnya -0.12 | 0.478 | tidak | ya | ya | **tidak** | 0.980 |
| AB5_lewat_bulat_sentuh | 100% | 0.495 [0.473; 0.518] | 1% | 4/8 | c1_body_sentuhan +0.53 | 0.491 | tidak | tidak | tidak | **tidak** | 1.000 |
| AB6_posisi_kisi10 | 100% | 0.476 [0.445; 0.507] | 6% | 6/8 | f06_rezim_volatilitas -0.07 | 0.481 | tidak | ya | ya | **tidak** | 0.967 |
| LK1_jarak_pw_terus | 61% | 0.502 [0.464; 0.542] | 7% | 4/8 | a1_tren_harian_5 -0.66 | 0.476 | tidak | tidak | tidak | **tidak** | 1.000 |
| LK2_jarak_pd_lama_terus | 74% | 0.544 [0.507; 0.578] | 12% | 6/8 | a1_tren_harian_5 -0.21 | 0.476 | ya | ya | ya | **ya** | 0.203 |
| LK3_equal_level | 100% | 0.511 [0.495; 0.529] | 5% | 6/8 | d1_body_d1 -0.07 | 0.510 | tidak | ya | ya | **tidak** | 1.000 |
| LK4_klaster_terus | 100% | 0.463 [0.445; 0.479] | 13% | 8/8 | f13_wick_penolakan -0.18 | 0.508 | ya | ya | ya | **ya** | 0.427 |
| LK5_jarak_likuiditas_balik | 100% | 0.476 [0.448; 0.504] | 7% | 4/8 | f09_posisi_close +0.37 | 0.497 | tidak | tidak | ya | **tidak** | 0.967 |
| LK6_asia_diambil | 50% | 0.484 [0.445; 0.520] | 3% | 5/8 | f03_jarak_level_open_sesi +0.36 | 0.610 | tidak | tidak | ya | **tidak** | 1.000 |
| VO1_vol_relatif_sentuh | 100% | 0.508 [0.477; 0.536] | 5% | 3/8 | f06_rezim_volatilitas +0.14 | 0.534 | tidak | tidak | ya | **tidak** | 1.000 |
| VO2_tren_vol_pendekatan | 100% | 0.476 [0.446; 0.506] | 8% | 6/8 | c2_rentang_sentuhan +0.05 | 0.496 | tidak | ya | ya | **tidak** | 0.957 |
| VO3_vol_searah | 100% | 0.508 [0.477; 0.539] | 5% | 5/8 | f10_penetrasi +0.07 | 0.494 | tidak | tidak | ya | **tidak** | 1.000 |
| VO4_vol_hari_relatif | 100% | 0.532 [0.502; 0.561] | 6% | 5/8 | f06_rezim_volatilitas +0.08 | 0.526 | tidak | tidak | ya | **tidak** | 0.667 |
| AP1_perak_tembus | 100% | 0.483 [0.458; 0.510] | 3% | 7/8 | f10_penetrasi +0.21 | 0.508 | tidak | ya | ya | **tidak** | 1.000 |
| AP2_perak_jarak | 100% | 0.475 [0.446; 0.506] | 7% | 7/8 | f09_posisi_close +0.35 | 0.514 | tidak | ya | ya | **tidak** | 0.957 |
| AP4_ret_relatif_perak | 100% | 0.507 [0.476; 0.537] | 7% | 4/8 | f10_penetrasi +0.21 | 0.505 | tidak | tidak | ya | **tidak** | 1.000 |
| MT1_menit_di_luar | 97% | 0.516 [0.485; 0.545] | 7% | 5/8 | f10_penetrasi +0.60 | 0.498 | tidak | tidak | tidak | **tidak** | 1.000 |
| MT2_kecepatan_datang | 97% | 0.490 [0.459; 0.523] | 7% | 4/8 | c2_rentang_sentuhan +0.26 | 0.486 | tidak | tidak | ya | **tidak** | 1.000 |
| MT3_sweep_reclaim_m5 | 97% | 0.503 [0.475; 0.530] | 1% | 4/8 | f13_wick_penolakan +0.32 | 0.485 | tidak | tidak | ya | **tidak** | 1.000 |
| MT4_close_m5_akhir | 97% | 0.499 [0.469; 0.527] | 6% | 4/8 | f09_posisi_close +0.99 | 0.467 | tidak | tidak | tidak | **tidak** | 1.000 |
| MT5_posisi_menit_sentuh | 97% | 0.490 [0.459; 0.521] | 2% | 4/8 | f13_wick_penolakan -0.34 | 0.460 | tidak | tidak | ya | **tidak** | 1.000 |
| WF1_jam_fix | 100% | 0.488 [0.476; 0.501] | 9% | 7/8 | f08_waktu_sejak_open_sesi +0.28 | 0.530 | tidak | ya | ya | **tidak** | 1.000 |
| WF2_jam_ke_fix | 43% | 0.492 [0.447; 0.538] | 7% | 5/8 | f08_waktu_sejak_open_sesi -0.70 | 0.433 | tidak | tidak | tidak | **tidak** | 1.000 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.055 untuk 26 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
