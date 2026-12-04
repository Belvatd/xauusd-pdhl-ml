# Tabel 17 Fitur Model A: Nilai per Analisis dan Implikasi Bila Dibuang

**Sifat:** EKSPLORATIF, pasca-hoc. Model A = Gradient Boosting, label 2/1/12, 17 fitur.
**Sumber angka:** `saring_fitur.json` (run 4 Desember 2026), OOF walk-forward 2019–2023, 1.100 event.
**Aturan bacaan:** `docs/RENCANA_SARING_FITUR_MODEL_A.md`. **Ringkasan hasil:** [HASIL_SARING_FITUR_MODEL_A.md](HASIL_SARING_FITUR_MODEL_A.md).

## Cara membaca

- Semua selisih berbentuk **tanpa fitur − dengan fitur**.
- **Δ log loss positif** = model memburuk tanpa fitur itu, jadi fitur itu membantu.
- **Δ AUC negatif** = kemampuan membedakan turun tanpa fitur itu, jadi fitur itu membantu.
- Angka dalam kurung siku adalah selang kepercayaan 95%. Bila selang memuat nol, efeknya tidak bisa dibedakan dari nol.
- Model dasar (17 fitur): log loss 0,8514, AUC arah 0,557, AUC Netral 0,696, 564 transaksi, R +0,039 per event.

## 1. Nilai per analisis (log loss)

Empat analisis: **buang** (model dilatih ulang tanpa fitur itu; penentu putusan), **permutasi** (model tetap, nilai fitur diacak), **2024** (buang, pada validasi 2024; cek saja), dan **pilih ulang** (buang, dengan konfigurasi dipilih ulang; cek kepekaan). Rentang fitur acak: −0,0055 sampai +0,0025.

| Fitur | Putusan | Buang: Δ log loss | Lipatan memburuk / membaik | Permutasi: Δ log loss | Di dalam rentang acak | 2024: Δ log loss | Pilih ulang: Δ log loss |
|---|---|---|---|---|---|---|---|
| f06 rezim volatilitas | **berdampak** | +0,0106 [+0,0045; +0,0164] | 5 / 0 | +0,0151 [+0,0083; +0,0212] | tidak | +0,0030 [−0,0161; +0,0179] | +0,0097 |
| f08 waktu sejak open sesi | **berdampak** | +0,0056 [+0,0004; +0,0109] | 4 / 1 | +0,0112 [+0,0054; +0,0171] | tidak | +0,0127 [+0,0021; +0,0243] | +0,0053 |
| f03 jarak level ke open sesi | **tidak terdeteksi** | +0,0021 [−0,0027; +0,0072] | 3 / 2 | +0,0051 [−0,0001; +0,0106] | ya | −0,0031 [−0,0111; +0,0052] | +0,0021 |
| a1 tren harian 5 | **tidak terdeteksi** | +0,0016 [−0,0025; +0,0058] | 4 / 1 | +0,0021 [−0,0018; +0,0060] | ya | −0,0024 [−0,0093; +0,0040] | +0,0016 |
| c2 rentang sentuhan | **tidak terdeteksi** | +0,0012 [−0,0027; +0,0050] | 4 / 1 | +0,0032 [−0,0007; +0,0069] | ya | +0,0052 [−0,0006; +0,0103] | +0,0012 |
| d1 body D1 | **tidak terdeteksi** | +0,0011 [−0,0040; +0,0059] | 3 / 2 | +0,0022 [−0,0029; +0,0070] | ya | −0,0019 [−0,0104; +0,0060] | +0,0011 |
| f05 hari | **tidak terdeteksi** | +0,0010 [−0,0028; +0,0046] | 3 / 2 | +0,0004 [−0,0029; +0,0035] | ya | −0,0037 [−0,0089; +0,0009] | +0,0010 |
| f07 momentum pendekatan | **tidak terdeteksi** | +0,0010 [−0,0050; +0,0066] | 3 / 2 | +0,0071 [+0,0005; +0,0138] | ya | +0,0033 [−0,0063; +0,0133] | +0,0010 |
| f09 posisi close | **tidak terdeteksi** | +0,0009 [−0,0017; +0,0037] | 4 / 1 | +0,0003 [−0,0023; +0,0028] | ya | +0,0005 [−0,0047; +0,0050] | +0,0009 |
| f02 rentang hari sebelumnya | **tidak terdeteksi** | +0,0003 [−0,0029; +0,0036] | 3 / 2 | +0,0016 [−0,0012; +0,0044] | ya | +0,0038 [−0,0015; +0,0093] | +0,0003 |
| f04 sesi | **tidak terdeteksi** | 0,0000 [−0,0008; +0,0009] | 2 / 1 | +0,0003 [−0,0003; +0,0008] | ya | +0,0005 [−0,0030; +0,0034] | 0,0000 |
| a6 seberang tersentuh | **tidak terdeteksi** | −0,0002 [−0,0007; +0,0003] | 0 / 2 | 0,0000 [−0,0001; 0,0000] | ya | −0,0001 [−0,0020; +0,0017] | −0,0002 |
| f01 jenis level | **tidak terdeteksi** | −0,0002 [−0,0014; +0,0009] | 2 / 2 | +0,0004 [−0,0003; +0,0011] | ya | +0,0005 [−0,0009; +0,0020] | −0,0002 |
| f13 wick penolakan | **tidak terdeteksi** | −0,0012 [−0,0052; +0,0029] | 2 / 3 | +0,0006 [−0,0034; +0,0040] | ya | −0,0004 [−0,0059; +0,0060] | −0,0017 |
| d2 wick D1 | **tidak terdeteksi** | −0,0014 [−0,0036; +0,0007] | 1 / 4 | −0,0005 [−0,0023; +0,0015] | ya | −0,0013 [−0,0064; +0,0041] | −0,0014 |
| f10 penetrasi | **tidak terdeteksi** | −0,0016 [−0,0055; +0,0024] | 2 / 3 | +0,0015 [−0,0021; +0,0054] | ya | +0,0023 [−0,0032; +0,0085] | −0,0016 |
| c1 body sentuhan | **tidak terdeteksi** | −0,0018 [−0,0045; +0,0008] | 1 / 4 | +0,0014 [−0,0013; +0,0040] | ya | +0,0012 [−0,0035; +0,0055] | −0,0023 |

Jumlah lipatan bisa kurang dari 5 bila selisih di suatu tahun tepat nol.

## 2. Nilai per analisis (arah, Netral, dan keputusan)

Semua dari analisis **buang**. Keputusan memakai aturan nilai harapan δ = 0,1.

| Fitur | Δ AUC arah | Δ AUC Netral | Keputusan berubah | Transaksi (dari 564) | ΔR per event |
|---|---|---|---|---|---|
| f06 rezim volatilitas | −0,0167 [−0,0314; −0,0009] | −0,0231 [−0,0462; −0,0013] | 19,7% | 559 | −0,025 [−0,055; +0,007] |
| f08 waktu sejak open sesi | −0,0096 [−0,0170; −0,0022] | −0,0129 [−0,0384; +0,0105] | 10,1% | 567 | −0,018 [−0,037; +0,001] |
| f03 jarak level ke open sesi | −0,0053 [−0,0224; +0,0119] | +0,0015 [−0,0081; +0,0118] | 19,6% | 566 | −0,019 [−0,048; +0,012] |
| a1 tren harian 5 | −0,0043 [−0,0167; +0,0084] | +0,0011 [−0,0121; +0,0143] | 15,0% | 579 | −0,011 [−0,034; +0,012] |
| c2 rentang sentuhan | −0,0034 [−0,0133; +0,0062] | +0,0004 [−0,0158; +0,0171] | 11,4% | 563 | −0,006 [−0,028; +0,016] |
| d1 body D1 | 0,0000 [−0,0120; +0,0121] | +0,0011 [−0,0166; +0,0191] | 15,0% | 599 | +0,012 [−0,010; +0,033] |
| f05 hari | +0,0013 [−0,0087; +0,0119] | +0,0019 [−0,0088; +0,0117] | 10,3% | 573 | +0,005 [−0,016; +0,025] |
| f07 momentum pendekatan | −0,0155 [−0,0375; +0,0080] | +0,0037 [−0,0045; +0,0111] | 27,4% | 512 | −0,027 [−0,061; +0,012] |
| f09 posisi close | −0,0075 [−0,0162; +0,0022] | +0,0055 [−0,0026; +0,0130] | 12,2% | 578 | −0,018 [−0,040; +0,003] |
| f02 rentang hari sebelumnya | −0,0010 [−0,0092; +0,0072] | +0,0047 [−0,0075; +0,0183] | 8,9% | 572 | +0,005 [−0,015; +0,026] |
| f04 sesi | −0,0009 [−0,0034; +0,0017] | +0,0012 [−0,0025; +0,0051] | 2,0% | 564 | +0,012 [+0,003; +0,022] |
| a6 seberang tersentuh | −0,0002 [−0,0019; +0,0015] | +0,0002 [−0,0010; +0,0015] | 1,6% | 558 | +0,002 [−0,005; +0,011] |
| f01 jenis level | −0,0014 [−0,0055; +0,0025] | +0,0028 [−0,0001; +0,0057] | 4,4% | 562 | +0,005 [−0,006; +0,018] |
| f13 wick penolakan | +0,0045 [−0,0062; +0,0145] | +0,0076 [−0,0046; +0,0204] | 13,3% | 570 | −0,006 [−0,033; +0,020] |
| d2 wick D1 | +0,0014 [−0,0036; +0,0065] | +0,0027 [−0,0048; +0,0103] | 6,5% | 569 | +0,010 [−0,005; +0,025] |
| f10 penetrasi | +0,0044 [−0,0085; +0,0168] | +0,0008 [−0,0064; +0,0080] | 14,8% | 574 | +0,009 [−0,016; +0,033] |
| c1 body sentuhan | +0,0041 [−0,0034; +0,0121] | +0,0045 [−0,0028; +0,0124] | 8,5% | 573 | +0,013 [−0,007; +0,034] |

## 3. Implikasi bila fitur dibuang

Kolom **Kelompok** dan **Implikasi** adalah tafsiran atas angka di Bagian 1 dan 2, bukan keluaran penyaring. Fitur kembar = fitur lain dengan |korelasi| ≥ 0,5.

| Fitur | Arti | Kelompok | Fitur kembar | Implikasi bila dibuang |
|---|---|---|---|---|
| f06 rezim volatilitas | ATR saat sentuhan dibanding 120 candle terakhir | Jangan dibuang | – | Model memburuk di semua lipatan. Kemampuan mengenali Netral dan arah sama-sama turun, dan sekitar seperlima keputusan berubah. Ini fitur terpenting model. Catatan: di 2024 efeknya tidak terulang jelas. |
| f08 waktu sejak open sesi | Urutan candle sentuhan di dalam sesi | Jangan dibuang | f03 (+0,55) | Model memburuk di 4 dari 5 lipatan dan juga di 2024. Terutama melemahkan pengenalan Netral. Batas bawah selangnya hampir nol, jadi buktinya lebih tipis daripada f06. |
| f03 jarak level ke open sesi | Seberapa jauh level dari harga pembukaan sesi | Skor tetap, perilaku berubah | d1 (−0,67), f08 (+0,55), d2 (+0,53) | Skor hampir sama, tetapi hampir seperlima keputusan berubah. Saat diacak, model nyaris memburuk secara nyata, artinya model cukup bergantung padanya. Tidak ada bukti R membaik. |
| a1 tren harian 5 | Arah harga penutupan 5 sesi terakhir | Skor tetap, perilaku berubah | – | Skor hampir sama, 15% keputusan berubah. Tidak punya fitur kembar, jadi informasi tren beberapa hari hilang sepenuhnya dari model. |
| d1 body D1 | Arah dan besar body candle harian kemarin | Skor tetap, perilaku berubah | f03 (−0,67) | Skor hampir sama, tetapi model jadi lebih sering bertransaksi dan 15% keputusan berubah. Tidak ada bukti R berubah. |
| f07 momentum pendekatan | Arah dan besar gerak 6 candle sebelum sentuhan | Skor tetap, perilaku berubah | c1 (+0,62), f09 (+0,62) | Skor log loss hampir sama karena c1 dan f09 menggantikannya, tetapi lebih dari seperempat keputusan berubah dan jumlah transaksi turun. Model memakai fitur ini untuk arah. Membuangnya menghasilkan model yang berperilaku lain, bukan model yang sama tapi lebih ringkas. |
| c2 rentang sentuhan | Tinggi candle sentuhan (high − low) | Tumpang tindih | f10 (+0,72), c1 (+0,65) | Skor hampir sama; f10 dan c1 membawa informasi serupa. Di 2024 ada sedikit tanda membantu, tetapi selangnya memuat nol. |
| f09 posisi close | Posisi close candle sentuhan terhadap level | Tumpang tindih | c1 (+0,80), f10 (+0,74), f07 (+0,62), f13 (−0,56) | Skor hampir sama karena c1 dan f10 membawa informasi serupa. 12% keputusan berubah. |
| f13 wick penolakan | Porsi sumbu candle sentuhan yang menolak level | Tumpang tindih | c1 (−0,57), f09 (−0,56) | Model tidak memburuk. Perlu diingat f13 tetap harus dihitung walau dibuang dari model, karena pembanding B1 memakainya. |
| f10 penetrasi | Seberapa jauh candle sentuhan menembus level | Tumpang tindih | f09 (+0,74), c2 (+0,72), c1 (+0,65) | Model tidak memburuk, titik perkiraannya malah sedikit membaik. Tumpang tindih dengan f09 dan c2. 15% keputusan berubah tanpa arah R yang jelas. |
| c1 body sentuhan | Arah dan besar body candle yang menyentuh level | Tumpang tindih | f09 (+0,80), c2 (+0,65), f10 (+0,65), f07 (+0,62), f13 (−0,57) | Paling dekat ke merugikan: model sedikit membaik tanpanya di 4 dari 5 lipatan, tetapi selangnya memuat nol. Informasinya hampir sama dengan f09 (korelasi 0,80). Calon pertama bila ingin menyederhanakan, namun belum terbukti. |
| f04 sesi | Sesi saat sentuhan (Asia, London, New York) | Hampir tidak dipakai | – | Hampir tidak dipakai: 2% keputusan berubah. R tampak sedikit naik, tetapi ini 1 dari 17 uji tanpa koreksi, jadi kemungkinan kebetulan. |
| a6 seberang tersentuh | Apakah level seberang sudah tersentuh di sesi yang sama | Hampir tidak dipakai | – | Praktis tidak ada yang berubah: hanya 1,6% keputusan berbeda, dan mengacaknya tidak mengubah satu keputusan pun. Paling aman dibuang. |
| f01 jenis level | PDH atau PDL | Hampir tidak dipakai | – | Hampir tidak dipakai: 4% keputusan berubah. Wajar, karena fitur lain sudah dinyatakan relatif terhadap arah sentuhan. |
| f05 hari | Hari dalam minggu | Tidak ada pengaruh jelas | – | Tidak ada perubahan yang terbaca. 10% keputusan berubah tanpa arah R yang jelas. |
| f02 rentang hari sebelumnya | Jarak PDH ke PDL dibanding ATR harian | Tidak ada pengaruh jelas | – | Tidak ada perubahan yang terbaca di skor maupun R. 9% keputusan berubah. |
| d2 wick D1 | Sumbu candle harian kemarin di sisi level | Tidak ada pengaruh jelas | f03 (+0,53) | Model sedikit membaik tanpanya di 4 dari 5 lipatan, tetapi selangnya memuat nol. Hanya 6,5% keputusan berubah. |

## 4. Ringkasan per kelompok

| Kelompok | Fitur | Arti kelompok |
|---|---|---|
| Jangan dibuang | f06, f08 | Terbukti berdampak. Membuangnya membuat model lebih buruk |
| Skor tetap, perilaku berubah | f03, a1, d1, f07 | Skor tidak berubah nyata, tetapi 15% sampai 27% keputusan berubah. Membuangnya menghasilkan model yang berbeda |
| Tumpang tindih | c2, f09, f13, f10, c1 | Lima fitur candle sentuhan yang saling berkorelasi. Satu bisa dibuang tanpa terasa karena yang lain menggantikan |
| Hampir tidak dipakai | f04, a6, f01 | Kurang dari 5% keputusan berubah. Paling aman dibuang |
| Tidak ada pengaruh jelas | f05, f02, d2 | Tidak ada pengaruh yang terbaca ke arah mana pun |

## 5. Batas kesimpulan

1. **Implikasi di atas berlaku untuk membuang satu fitur saja.** Membuang beberapa fitur sekaligus belum diuji. Pada kelompok tumpang tindih, membuang dua atau tiga fitur bersamaan bisa berakibat lain karena penggantinya ikut hilang.
2. **"Tidak terdeteksi" bukan berarti noise.** Dengan 1.100 event, hanya efek sebesar f08 ke atas yang bisa terbaca.
3. **Membuang fitur berarti membuat model baru.** Segel model A terikat pada daftar 17 fitur. Pemangkasan perlu adendum, dan angka OOF sesudah pemangkasan sudah ikut terpilih sehingga terlalu optimistis.
4. **Tidak ada fitur yang terbukti merugikan.** Jadi belum ada alasan kinerja untuk memangkas; alasan yang tersisa hanya penyederhanaan.
