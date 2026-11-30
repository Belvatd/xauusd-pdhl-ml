# Hasil penyaringan calon fitur arah (data dev 2016–2023)

Berkas kandidat: `/Users/user/Documents/SEMESTER 7/xauusd-pdhl-ml/runs/tesis/model/fitur_arah_baru/ab_dev.csv`. Label 2/1/8, Reversal vs Continuation (Netral dikeluarkan untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation | p banyak-uji |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AB1_jarak_b50_terus | 100% | 0.525 [0.492; 0.554] | 7% | 6/8 | f06_rezim_volatilitas -0.17 | 0.471 | tidak | ya | ya | **tidak** | 0.483 |
| AB2_jarak_b50_balik | 100% | 0.475 [0.440; 0.512] | 8% | 6/8 | f06_rezim_volatilitas -0.18 | 0.478 | tidak | ya | ya | **tidak** | 0.503 |
| AB3_jarak_b100_terus | 100% | 0.528 [0.498; 0.558] | 8% | 6/8 | f06_rezim_volatilitas -0.16 | 0.479 | tidak | ya | ya | **tidak** | 0.363 |
| AB4_jarak_b10_terus | 100% | 0.519 [0.486; 0.554] | 7% | 7/8 | f02_rentang_hari_sebelumnya -0.12 | 0.478 | tidak | ya | ya | **tidak** | 0.747 |
| AB5_lewat_bulat_sentuh | 100% | 0.495 [0.470; 0.521] | 1% | 4/8 | c1_body_sentuhan +0.54 | 0.470 | tidak | tidak | tidak | **tidak** | 1.000 |
| AB6_posisi_kisi10 | 100% | 0.481 [0.448; 0.512] | 5% | 5/8 | f06_rezim_volatilitas -0.07 | 0.494 | tidak | tidak | ya | **tidak** | 0.760 |

Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ 10%; searah pada ≥ 6 tahun; |korelasi| < 0.5.

Cek banyak-uji: 300 pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = 0.042 untuk 6 kolom. Kolom di atas derau bila p < 0,05.

Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.
