# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/vo_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VO1_vol_relatif_sentuh | 100% | 0.517 [0.486; 0.547] | 7% | 5/8 | f06_rezim_volatilitas +0.14 | 0.520 | tidak | tidak | ya | **tidak** | 0.700 |
| VO2_tren_vol_pendekatan | 100% | 0.490 [0.456; 0.523] | 7% | 6/8 | c2_rentang_sentuhan +0.05 | 0.504 | tidak | ya | ya | **tidak** | 0.943 |
| VO3_vol_searah | 100% | 0.508 [0.476; 0.540] | 7% | 4/8 | c1_body_sentuhan +0.06 | 0.493 | tidak | tidak | ya | **tidak** | 0.973 |
| VO4_vol_hari_relatif | 100% | 0.543 [0.511; 0.575] | 11% | 7/8 | f06_rezim_volatilitas +0.08 | 0.522 | ya | ya | ya | **ya** | 0.043 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.040 untuk 4 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
