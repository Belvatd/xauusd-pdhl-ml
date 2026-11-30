# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/wf_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WF1_jam_fix | 100% | 0.489 [0.476; 0.503] | 8% | 7/8 | f08_waktu_sejak_open_sesi +0.26 | 0.508 | tidak | ya | ya | **tidak** | 0.613 |
| WF2_jam_ke_fix | 46% | 0.483 [0.441; 0.526] | 9% | 6/8 | f08_waktu_sejak_open_sesi -0.68 | 0.428 | tidak | ya | tidak | **tidak** | 0.423 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.043 untuk 2 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
