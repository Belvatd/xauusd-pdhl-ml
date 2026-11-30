# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/ap_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AP1_perak_tembus | 100% | 0.475 [0.449; 0.502] | 4% | 6/8 | f10_penetrasi +0.22 | 0.517 | tidak | ya | ya | **tidak** | 0.290 |
| AP2_perak_jarak | 100% | 0.464 [0.432; 0.495] | 6% | 7/8 | f09_posisi_close +0.36 | 0.527 | tidak | ya | ya | **tidak** | 0.043 |
| AP4_ret_relatif_perak | 100% | 0.511 [0.482; 0.544] | 5% | 4/8 | f06_rezim_volatilitas +0.21 | 0.491 | tidak | tidak | ya | **tidak** | 0.830 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.035 untuk 3 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
