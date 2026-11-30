# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/lk_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LK1_jarak_pw_terus | 61% | 0.506 [0.469; 0.545] | 6% | 5/8 | a1_tren_harian_5 -0.64 | 0.473 | tidak | tidak | tidak | **tidak** | 1.000 |
| LK2_jarak_pd_lama_terus | 74% | 0.551 [0.516; 0.586] | 14% | 6/8 | a1_tren_harian_5 -0.21 | 0.468 | ya | ya | ya | **ya** | 0.043 |
| LK3_equal_level | 100% | 0.513 [0.494; 0.532] | 0% | 5/8 | d1_body_d1 -0.08 | 0.504 | tidak | tidak | ya | **tidak** | 0.930 |
| LK4_klaster_terus | 100% | 0.458 [0.440; 0.477] | 0% | 8/8 | f13_wick_penolakan -0.18 | 0.512 | tidak | ya | ya | **tidak** | 0.140 |
| LK5_jarak_likuiditas_balik | 100% | 0.483 [0.451; 0.513] | 7% | 4/8 | f09_posisi_close +0.37 | 0.518 | tidak | tidak | ya | **tidak** | 0.850 |
| LK6_asia_diambil | 53% | 0.498 [0.461; 0.535] | 0% | 4/8 | f03_jarak_level_open_sesi +0.36 | 0.604 | tidak | tidak | ya | **tidak** | 1.000 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.048 untuk 6 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
