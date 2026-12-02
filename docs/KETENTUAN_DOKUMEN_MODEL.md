# Ketentuan Dokumen Model

Ditetapkan peneliti pada 2 Desember 2026. Berlaku untuk **setiap dokumen yang menjelaskan sebuah model**:
model baru, varian label, tahap kaskade, dan seterusnya. Tujuannya supaya semua model didokumentasikan
dengan cara yang sama dan bisa dibandingkan berdampingan.

## 1. Struktur wajib (urutan tetap)

| No | Bagian | Isi minimum | Visualisasi minimum |
|---|---|---|---|
| 1 | **Data** | Sumber run, rentang dev/kalibrasi, definisi label dan kelas, jumlah event per kelas (dev, kalibrasi, per tahun), event yang dikeluarkan dan alasannya | Sebaran kelas per bagian data dan per tahun |
| 2 | **Walk-Forward Pemilihan Konfigurasi** | Grid konfigurasi, skema lipatan (tahun validasi, data latih, purging), aturan pemilihan, skor setiap konfigurasi, konfigurasi terpilih, perbandingan per lipatan dengan pembanding (B0/B1 atau prior) | Skor grid; log loss per lipatan model vs pembanding |
| 3 | **Model Akhir** | Konfigurasi, data latih akhir, jumlah pohon, berkas dan hash model, log loss dalam-sampel vs OOF, kepentingan fitur | Kepentingan fitur (gain) |
| 4 | **Sebaran Fitur** | Sebaran setiap fitur per kelas, kekuatan pemisah satu fitur (AUC satu fitur per tugas) | Sebaran fitur per kelas; AUC satu fitur |
| 5 | **Kalibrasi** | Metode (misalnya temperature scaling τ) dan data yang dipakai, log loss/Brier/ECE sebelum dan sesudah vs pembanding, intercept/slope kalibrasi. Kalau model tidak dikalibrasi, tulis itu dan tampilkan diagnosisnya | Diagram reliabilitas |
| 6 | **Metrik Klasifikasi: distribusi kelas aktual dan kelas tebakan** | Porsi kelas aktual vs porsi kelas yang ditebak (argmax dan ambang prior) | Batang bertumpuk aktual vs tebakan |
| 7 | **Metrik Klasifikasi: matriks konfusi** | Tiga cara memutuskan: **argmax**, **ambang prior** (argmax setelah peluang dibagi prior dev), dan **aturan keputusan** (aturan nilai harapan, δ utama) | Matriks konfusi untuk ketiganya |
| 8 | **Metrik Klasifikasi: akurasi, balanced accuracy, macro-F1, weighted-F1** | Nilai dengan IK 95%, dibanding tebakan mayoritas | Batang metrik dengan IK |
| 9 | **Metrik per kelas: presisi, recall, spesifisitas, F1** | Untuk setiap kelas, argmax dan ambang prior | Batang per kelas |
| 10 | **ROC-AUC dan PR-AUC per kelas** | ROC-AUC dan PR-AUC setiap kelas dengan IK, dasar PR-AUC = porsi kelas | Kurva ROC dan presisi–recall per kelas |

Bagian tambahan, seperti hasil aturan keputusan dalam R, perbandingan antar-model, atau kesimpulan,
boleh ditaruh **sesudah** bagian 10.

## 2. Aturan isi

1. **Setiap bagian menjelaskan model secara lengkap**: apa yang dihitung, dari data apa, dan apa
   artinya bagi model.
2. **Sebisa mungkin setiap informasi ditampilkan sebagai visualisasi Python.** Setiap gambar langsung
   diikuti **penjelasan isi gambar dan cara membacanya**.
3. **Himpunan data yang dinilai:** OOF walk-forward dan validasi/kalibrasi 2024. Data uji hanya
   dimasukkan bila sudah dibuka atas keputusan peneliti.
4. **IK 95%:** bootstrap klaster mingguan, 1.000 ulangan, seed 20261117.
5. **Label sifat hasil:** hasil pasca-hoc ditandai **EKSPLORATIF**.
6. **Keluaran:** berkas Markdown dan PDF (ukuran Letter) dalam satu folder, beserta skrip pembuat angka
   dan gambar di subfolder `skrip/`.

## 3. Penyesuaian untuk model biner

Untuk model dua kelas, misalnya tahap N dan tahap D kaskade:

| Istilah | Arti pada model biner |
|---|---|
| Argmax | Ambang 0,5 |
| Ambang prior | Tebak positif bila p ≥ π, dengan π = porsi kelas positif di dev. Ini identik dengan argmax setelah peluang dibagi prior, karena p/π > (1 − p)/(1 − π) ⇔ p > π |
| Aturan keputusan | Aturan nilai harapan sistem tempat model itu dipakai, misalnya kaskade: E_rev, E_cont, δ = 0,1. Matriks konfusinya menampilkan kelas aktual model itu terhadap aksi (Reversal / Continuation / tidak transaksi). Bila model tidak punya aturan keputusan, tulis itu |
| Metrik per kelas | Dihitung untuk kedua kelas (positif dan negatif) |
| Pembanding log loss | Peluang konstan = porsi kelas positif di data latih |

## 4. Contoh yang mengikuti ketentuan ini

- `docs/evaluasi_model_a_2_1_12/PENGEMBANGAN_MODEL_A_2_1_12.md` (model tiga kelas)
- `docs/evaluasi_model_a_2_1_12/kaskade/KLASIFIKASI_TAHAP_N.md` (model biner)
- `docs/evaluasi_model_a_2_1_12/kaskade/KLASIFIKASI_TAHAP_D.md` (model biner)
