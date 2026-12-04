# Penyaringan Fitur Model A (EKSPLORATIF)

Rencana dan aturan bacaan: `docs/RENCANA_SARING_FITUR_MODEL_A.md`. Semua selisih berbentuk **tanpa fitur − dengan fitur**. Untuk log loss, nilai positif berarti fitur itu memperbaiki model; untuk AUC dan R, nilai negatif berarti fitur itu memperbaiki model.

Konfigurasi d2_n100_m50; bootstrap klaster mingguan 1000 ulangan; permutasi 20 ulangan; patokan acak 30 kolom.

## 1. Model dasar (semua fitur), OOF

n = 1100, log loss 0.8514, AUC arah 0.5569, AUC Netral 0.6957, transaksi aturan keputusan 564, R/event +0.0386.

## 2. Buang satu fitur (penentu putusan)

Ringkasan putusan: 2 berdampak, 0 merugikan (noise), 15 tidak terdeteksi.

| Fitur | Δ log loss [IK 95%] | Lipatan + / − | Δ AUC arah [IK] | Δ AUC Netral [IK] | Keputusan berubah | ΔR/event [IK] | Dalam rentang acak | Putusan |
|---|---|---|---|---|---|---|---|---|
| f06_rezim_volatilitas | +0.0106 [+0.0045; +0.0164] | 5 / 0 | -0.0167 [-0.0314; -0.0009] | -0.0231 [-0.0462; -0.0013] | 19.7% | -0.025 [-0.055; +0.007] | tidak | **berdampak** |
| f08_waktu_sejak_open_sesi | +0.0056 [+0.0004; +0.0109] | 4 / 1 | -0.0096 [-0.0170; -0.0022] | -0.0129 [-0.0384; +0.0105] | 10.1% | -0.018 [-0.037; +0.001] | tidak | **berdampak** |
| f03_jarak_level_open_sesi | +0.0021 [-0.0027; +0.0072] | 3 / 2 | -0.0053 [-0.0224; +0.0119] | +0.0015 [-0.0081; +0.0118] | 19.6% | -0.019 [-0.048; +0.012] | ya | **tidak terdeteksi** |
| a1_tren_harian_5 | +0.0016 [-0.0025; +0.0058] | 4 / 1 | -0.0043 [-0.0167; +0.0084] | +0.0011 [-0.0121; +0.0143] | 15.0% | -0.011 [-0.034; +0.012] | ya | **tidak terdeteksi** |
| c2_rentang_sentuhan | +0.0012 [-0.0027; +0.0050] | 4 / 1 | -0.0034 [-0.0133; +0.0062] | +0.0004 [-0.0158; +0.0171] | 11.4% | -0.006 [-0.028; +0.016] | ya | **tidak terdeteksi** |
| d1_body_d1 | +0.0011 [-0.0040; +0.0059] | 3 / 2 | +0.0000 [-0.0120; +0.0121] | +0.0011 [-0.0166; +0.0191] | 15.0% | +0.012 [-0.010; +0.033] | ya | **tidak terdeteksi** |
| f05_hari | +0.0010 [-0.0028; +0.0046] | 3 / 2 | +0.0013 [-0.0087; +0.0119] | +0.0019 [-0.0088; +0.0117] | 10.3% | +0.005 [-0.016; +0.025] | ya | **tidak terdeteksi** |
| f07_momentum_pendekatan | +0.0010 [-0.0050; +0.0066] | 3 / 2 | -0.0155 [-0.0375; +0.0080] | +0.0037 [-0.0045; +0.0111] | 27.4% | -0.027 [-0.061; +0.012] | ya | **tidak terdeteksi** |
| f09_posisi_close | +0.0009 [-0.0017; +0.0037] | 4 / 1 | -0.0075 [-0.0162; +0.0022] | +0.0055 [-0.0026; +0.0130] | 12.2% | -0.018 [-0.040; +0.003] | ya | **tidak terdeteksi** |
| f02_rentang_hari_sebelumnya | +0.0003 [-0.0029; +0.0036] | 3 / 2 | -0.0010 [-0.0092; +0.0072] | +0.0047 [-0.0075; +0.0183] | 8.9% | +0.005 [-0.015; +0.026] | ya | **tidak terdeteksi** |
| f04_sesi | +0.0000 [-0.0008; +0.0009] | 2 / 1 | -0.0009 [-0.0034; +0.0017] | +0.0012 [-0.0025; +0.0051] | 2.0% | +0.012 [+0.003; +0.022] | ya | **tidak terdeteksi** |
| a6_seberang_tersentuh | -0.0002 [-0.0007; +0.0003] | 0 / 2 | -0.0002 [-0.0019; +0.0015] | +0.0002 [-0.0010; +0.0015] | 1.6% | +0.002 [-0.005; +0.011] | ya | **tidak terdeteksi** |
| f01_jenis_level | -0.0002 [-0.0014; +0.0009] | 2 / 2 | -0.0014 [-0.0055; +0.0025] | +0.0028 [-0.0001; +0.0057] | 4.4% | +0.005 [-0.006; +0.018] | ya | **tidak terdeteksi** |
| f13_wick_penolakan | -0.0012 [-0.0052; +0.0029] | 2 / 3 | +0.0045 [-0.0062; +0.0145] | +0.0076 [-0.0046; +0.0204] | 13.3% | -0.006 [-0.033; +0.020] | ya | **tidak terdeteksi** |
| d2_wick_d1 | -0.0014 [-0.0036; +0.0007] | 1 / 4 | +0.0014 [-0.0036; +0.0065] | +0.0027 [-0.0048; +0.0103] | 6.5% | +0.010 [-0.005; +0.025] | ya | **tidak terdeteksi** |
| f10_penetrasi | -0.0016 [-0.0055; +0.0024] | 2 / 3 | +0.0044 [-0.0085; +0.0168] | +0.0008 [-0.0064; +0.0080] | 14.8% | +0.009 [-0.016; +0.033] | ya | **tidak terdeteksi** |
| c1_body_sentuhan | -0.0018 [-0.0045; +0.0008] | 1 / 4 | +0.0041 [-0.0034; +0.0121] | +0.0045 [-0.0028; +0.0124] | 8.5% | +0.013 [-0.007; +0.034] | ya | **tidak terdeteksi** |

## 3. Permutasi (model yang sekarang, fitur diacak)

| Fitur | Δ log loss [IK 95%] | Δ AUC arah | Δ AUC Netral | Keputusan berubah | ΔR/event [IK] |
|---|---|---|---|---|---|
| f06_rezim_volatilitas | +0.0151 [+0.0083; +0.0212] | -0.0101 | -0.0534 | 21.1% | -0.012 [-0.033; +0.011] |
| f08_waktu_sejak_open_sesi | +0.0112 [+0.0054; +0.0171] | -0.0033 | -0.0462 | 6.5% | +0.002 [-0.006; +0.012] |
| f07_momentum_pendekatan | +0.0071 [+0.0005; +0.0138] | -0.0285 | +0.0001 | 34.0% | -0.028 [-0.057; +0.002] |
| f03_jarak_level_open_sesi | +0.0051 [-0.0001; +0.0106] | -0.0104 | -0.0069 | 27.5% | -0.016 [-0.044; +0.010] |
| c2_rentang_sentuhan | +0.0032 [-0.0007; +0.0069] | -0.0084 | +0.0006 | 15.5% | -0.005 [-0.023; +0.011] |
| d1_body_d1 | +0.0022 [-0.0029; +0.0070] | -0.0015 | -0.0005 | 15.5% | -0.000 [-0.016; +0.017] |
| a1_tren_harian_5 | +0.0021 [-0.0018; +0.0060] | -0.0006 | -0.0017 | 15.7% | +0.003 [-0.015; +0.022] |
| f02_rentang_hari_sebelumnya | +0.0016 [-0.0012; +0.0044] | -0.0030 | -0.0054 | 8.4% | -0.003 [-0.015; +0.010] |
| f10_penetrasi | +0.0015 [-0.0021; +0.0054] | -0.0057 | +0.0017 | 19.0% | -0.010 [-0.031; +0.010] |
| c1_body_sentuhan | +0.0014 [-0.0013; +0.0040] | -0.0003 | -0.0002 | 8.8% | -0.002 [-0.015; +0.013] |
| f13_wick_penolakan | +0.0006 [-0.0034; +0.0040] | -0.0002 | +0.0058 | 16.9% | +0.001 [-0.018; +0.019] |
| f05_hari | +0.0004 [-0.0029; +0.0035] | +0.0032 | +0.0006 | 9.2% | -0.002 [-0.016; +0.014] |
| f01_jenis_level | +0.0004 [-0.0003; +0.0011] | -0.0013 | -0.0005 | 1.4% | -0.001 [-0.006; +0.003] |
| f09_posisi_close | +0.0003 [-0.0023; +0.0028] | -0.0025 | +0.0048 | 12.9% | -0.005 [-0.018; +0.011] |
| f04_sesi | +0.0003 [-0.0003; +0.0008] | -0.0001 | -0.0018 | 0.3% | +0.001 [-0.001; +0.003] |
| a6_seberang_tersentuh | -0.0000 [-0.0001; -0.0000] | +0.0000 | +0.0001 | 0.0% | +0.000 [+0.000; +0.000] |
| d2_wick_d1 | -0.0005 [-0.0023; +0.0015] | +0.0002 | -0.0004 | 5.1% | +0.005 [-0.004; +0.016] |

## 4. Patokan fitur acak

Menambahkan satu kolom N(0,1) (30 seed): kontribusi log loss rata-rata -0.0012, rentang persentil 2,5–97,5 [-0.0055; +0.0025]; Δ AUC arah [-0.0100; +0.0129].
Fitur yang kontribusinya di dalam rentang ini tidak bisa dibedakan dari noise murni.

## Cek kepekaan: konfigurasi dipilih ulang per himpunan

| Fitur dibuang | Konfigurasi terpilih | Log loss OOF | Δ log loss | Lipatan + / − |
|---|---|---|---|---|
| f06_rezim_volatilitas | d2_n100_m20 | 0.8611 | +0.0097 | 4 / 1 |
| f08_waktu_sejak_open_sesi | d2_n100_m20 | 0.8567 | +0.0053 | 5 / 0 |
| f03_jarak_level_open_sesi | d2_n100_m50 | 0.8535 | +0.0021 | 3 / 2 |
| a1_tren_harian_5 | d2_n100_m50 | 0.8530 | +0.0016 | 4 / 1 |
| c2_rentang_sentuhan | d2_n100_m50 | 0.8525 | +0.0012 | 4 / 1 |
| d1_body_d1 | d2_n100_m50 | 0.8525 | +0.0011 | 3 / 2 |
| f05_hari | d2_n100_m50 | 0.8524 | +0.0010 | 3 / 2 |
| f07_momentum_pendekatan | d2_n100_m50 | 0.8524 | +0.0010 | 3 / 2 |
| f09_posisi_close | d2_n100_m50 | 0.8523 | +0.0009 | 4 / 1 |
| f02_rentang_hari_sebelumnya | d2_n100_m50 | 0.8517 | +0.0003 | 3 / 2 |
| f04_sesi | d2_n100_m50 | 0.8514 | +0.0000 | 2 / 1 |
| a6_seberang_tersentuh | d2_n100_m50 | 0.8512 | -0.0002 | 0 / 2 |
| f01_jenis_level | d2_n100_m50 | 0.8511 | -0.0002 | 2 / 2 |
| d2_wick_d1 | d2_n100_m50 | 0.8500 | -0.0014 | 1 / 4 |
| f10_penetrasi | d2_n100_m50 | 0.8498 | -0.0016 | 2 / 3 |
| f13_wick_penolakan | d2_n100_m20 | 0.8496 | -0.0017 | 2 / 3 |
| c1_body_sentuhan | d2_n100_m20 | 0.8491 | -0.0023 | 1 / 4 |

## Cek deskriptif: validasi 2024 (tidak menentukan putusan)

Model dasar 2024: n = 216, log loss 0.8540, AUC arah 0.5653.

| Fitur | Δ log loss [IK 95%] | Δ AUC arah | Δ AUC Netral | Keputusan berubah |
|---|---|---|---|---|
| f08_waktu_sejak_open_sesi | +0.0127 [+0.0021; +0.0243] | -0.0126 | -0.0459 | 9.7% |
| c2_rentang_sentuhan | +0.0052 [-0.0006; +0.0103] | -0.0161 | +0.0038 | 8.8% |
| f02_rentang_hari_sebelumnya | +0.0038 [-0.0015; +0.0093] | -0.0086 | -0.0125 | 8.3% |
| f07_momentum_pendekatan | +0.0033 [-0.0063; +0.0133] | -0.0249 | +0.0041 | 22.7% |
| f06_rezim_volatilitas | +0.0030 [-0.0161; +0.0179] | +0.0019 | +0.0151 | 14.4% |
| f10_penetrasi | +0.0023 [-0.0032; +0.0085] | -0.0125 | -0.0089 | 7.9% |
| c1_body_sentuhan | +0.0012 [-0.0035; +0.0055] | -0.0036 | -0.0079 | 6.9% |
| f04_sesi | +0.0005 [-0.0030; +0.0034] | -0.0026 | -0.0018 | 3.7% |
| f01_jenis_level | +0.0005 [-0.0009; +0.0020] | -0.0026 | -0.0008 | 4.2% |
| f09_posisi_close | +0.0005 [-0.0047; +0.0050] | +0.0014 | +0.0046 | 7.9% |
| a6_seberang_tersentuh | -0.0001 [-0.0020; +0.0017] | -0.0043 | -0.0020 | 1.9% |
| f13_wick_penolakan | -0.0004 [-0.0059; +0.0060] | +0.0010 | -0.0013 | 11.6% |
| d2_wick_d1 | -0.0013 [-0.0064; +0.0041] | +0.0077 | +0.0026 | 6.5% |
| d1_body_d1 | -0.0019 [-0.0104; +0.0060] | -0.0066 | +0.0028 | 13.4% |
| a1_tren_harian_5 | -0.0024 [-0.0093; +0.0040] | -0.0066 | +0.0033 | 9.7% |
| f03_jarak_level_open_sesi | -0.0031 [-0.0111; +0.0052] | +0.0230 | -0.0120 | 14.8% |
| f05_hari | -0.0037 [-0.0089; +0.0009] | +0.0026 | +0.0054 | 12.5% |

## Pasangan fitur berkorelasi tinggi (dev)

| Fitur | Fitur | Korelasi |
|---|---|---|
| c1_body_sentuhan | f09_posisi_close | +0.80 |
| f10_penetrasi | f09_posisi_close | +0.74 |
| c2_rentang_sentuhan | f10_penetrasi | +0.72 |
| f03_jarak_level_open_sesi | d1_body_d1 | -0.67 |
| c1_body_sentuhan | c2_rentang_sentuhan | +0.65 |
| c1_body_sentuhan | f10_penetrasi | +0.65 |
| c1_body_sentuhan | f07_momentum_pendekatan | +0.62 |
| f09_posisi_close | f07_momentum_pendekatan | +0.62 |
| c1_body_sentuhan | f13_wick_penolakan | -0.57 |
| f13_wick_penolakan | f09_posisi_close | -0.56 |
| f03_jarak_level_open_sesi | f08_waktu_sejak_open_sesi | +0.55 |
| f03_jarak_level_open_sesi | d2_wick_d1 | +0.53 |

## Catatan

- Daya uji rendah: "tidak terdeteksi" bukan bukti fitur itu noise.
- Banyak fitur dinilai sekaligus tanpa koreksi; satu atau dua putusan bisa terjadi karena kebetulan.
- Fitur berkorelasi bisa saling menggantikan saat salah satunya dibuang.
- τ dan m aturan keputusan berasal dari model akhir tersegel dan dipakai juga untuk model varian.
