# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/mt_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MT1_menit_di_luar | 97% | 0.535 [0.501; 0.565] | 9% | 8/8 | f10_penetrasi +0.58 | 0.476 | tidak | ya | tidak | **tidak** | 0.140 |
| MT2_kecepatan_datang | 97% | 0.489 [0.455; 0.525] | 7% | 5/8 | c1_body_sentuhan +0.25 | 0.471 | tidak | tidak | ya | **tidak** | 0.930 |
| MT3_sweep_reclaim_m5 | 97% | 0.512 [0.484; 0.542] | 2% | 6/8 | f13_wick_penolakan +0.32 | 0.498 | tidak | ya | ya | **tidak** | 0.913 |
| MT4_close_m5_akhir | 97% | 0.507 [0.475; 0.541] | 7% | 3/8 | f09_posisi_close +0.99 | 0.446 | tidak | tidak | tidak | **tidak** | 0.980 |
| MT5_posisi_menit_sentuh | 97% | 0.481 [0.449; 0.514] | 4% | 5/8 | f13_wick_penolakan -0.33 | 0.446 | tidak | tidak | ya | **tidak** | 0.637 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.042 untuk 5 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
