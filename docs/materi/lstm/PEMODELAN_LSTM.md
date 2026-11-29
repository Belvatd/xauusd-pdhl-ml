# Pemodelan LSTM untuk Reaksi Harga XAUUSD di PDH/PDL

Ringkasan proses, hasil, dan temuan. Status 27 November 2026: tahap pengembangan selesai dan model sudah dibekukan, data uji belum dibuka.

## 1. Ringkasan

Ketika harga emas (XAUUSD) menyentuh harga tertinggi atau terendah hari sebelumnya (PDH/PDL), apakah harga akan berbalik atau menembus? Jawabannya mungkin tidak hanya bergantung pada keadaan saat sentuhan, tetapi juga pada jalan yang ditempuh harga untuk sampai ke sana. Model yang membaca urutan seperti itu adalah LSTM (*long short-term memory*), jaringan saraf untuk data berurutan.

Dokumen ini merangkum model kedua, LSTM. Model pertama, *gradient boosting*, dirangkum di dokumen pasangannya; keduanya memakai event, label, cara validasi, dan pembanding yang sama. Hasil utamanya:

- **Model lebih baik daripada kedua pembanding.** *Log loss* di luar sampel 2019–2023 sebesar 0,9185, dibandingkan dengan peluang dasar 0,9698 dan heuristik *wick* 0,9678. Model unggul di kelima tahun validasi.
- **Hasilnya tidak peka terhadap konfigurasi.** Sepuluh konfigurasi yang diuji berada dalam rentang log loss 0,005. Yang terpilih membaca 46 candle terakhir dengan 32 unit.
- **Peluang mentahnya terlalu yakin.** Kalibrasi memberi τ = 1,24 dan menurunkan log loss 2024 dari 0,9655 menjadi 0,9597.
- **Pada 2024 keunggulannya belum pasti.** Selisih terhadap peluang dasar masih memuat nol dalam interval 95%, dan Gradient Boosting lebih baik pada tahun itu.
- **Hasil ekonominya tidak konsisten.** Hasil per rekomendasi +0,06R pada 2019–2023 dan +0,02R pada 2024, sebelum biaya, dan sebagian besar berasal dari satu tahun.
- **Belum ada angka dari data uji.** Sebanyak 341 event (Januari 2025 – Juli 2026) disimpan untuk satu kali pengujian akhir.

## 2. Data dan label

Satu **event** adalah sentuhan pertama harga pada PDH atau PDL dalam satu sesi, diamati pada candle 1 jam. Keputusan diambil saat candle sentuhan ditutup.

Setiap event diberi label dengan metode *triple barrier*. Dari harga penutupan candle keputusan dipasang tiga batas: target 2 × ATR ke arah berbalik, *stop* 1 × ATR ke arah menembus, dan batas waktu 8 candle. ATR adalah ukuran rata-rata rentang gerak harga. Label ditentukan oleh batas yang tersentuh lebih dulu.

**Tabel 1.** Tiga label dan hasilnya dalam R (kelipatan risiko, sebelum biaya).

| Label | Yang terjadi dalam 8 candle | Proporsi | Hasil posisi *reversal* | Hasil posisi *continuation* |
|---|---|---|---|---|
| Reversal | Harga berbalik 2 ATR lebih dulu | 22,5% | +2R | −1R |
| Continuation | Harga menembus 1 ATR lebih dulu | 56,6% | −1R | +0,5R |
| Netral | Tidak ada batas yang tersentuh | 20,9% | +0,56R (rata-rata) | −0,28R (rata-rata) |

Kelasnya tidak seimbang: selalu menebak Continuation sudah benar pada sekitar 57% event. Karena itu ukuran utama penelitian ini bukan akurasi, melainkan **log loss**, yang menilai mutu peluang. Makin kecil makin baik; menebak sama rata untuk tiga kelas memberi 1,099.

Data dibagi tiga menurut waktu, dan model selalu dilatih pada masa lalu lalu dinilai pada masa sesudahnya.

![Pembagian data menurut waktu](gambar/alur_pembagian_data.svg)
*Gambar 1. Pemakaian data per tahun. Pengembangan 2016–2023 (1.841 event) dipakai untuk lima lipatan validasi dan model akhir; 2024 (227 event) hanya untuk kalibrasi; data uji tidak disentuh.*

Untuk jaringan saraf, 1.841 event adalah data yang sangat sedikit. Hal ini menentukan hampir semua pilihan rancangan: model dibuat kecil, pelatihan dihentikan dini, dan lima model dirata-rata.

## 3. Alur pemodelan

![Alur pemodelan LSTM](gambar/alur_gambaran_besar.svg)
*Gambar 2. Tujuh proses pemodelan. Kotak bergaris putus-putus belum dijalankan.*

Tiap proses menjawab satu pertanyaan:

1. **Fitur sekuensial.** Informasi apa yang tersedia sampai saat keputusan?
2. **Pembanding.** Seberapa baik peluang yang bisa diperoleh tanpa model?
3. **Walk-forward.** Konfigurasi model mana yang paling baik pada data yang belum dilihatnya?
4. **Model akhir.** Konfigurasi terpilih dilatih satu kali pada seluruh data pengembangan.
5. **Kalibrasi.** Apakah peluang model sesuai dengan frekuensi kejadian sebenarnya?
6. **Aturan keputusan.** Kapan sebuah peluang cukup kuat untuk menjadi rekomendasi?
7. **Pembekuan.** Seluruh komponen model dikunci sebelum data uji dibuka, sehingga tidak dapat diubah sesudah hasil uji terlihat.

Semua ketetapan yang dapat memengaruhi hasil, yaitu label, fitur, pembanding, pilihan konfigurasi, dan ambang keputusan, ditetapkan sebelum hasilnya terlihat dan tidak diubah sesudahnya.

## 4. Masukan model: urutan candle

Gradient Boosting melihat tiap event sebagai satu baris berisi 15 angka. LSTM melihat tiap event sebagai urutan: 46 candle terakhir sampai candle keputusan, masing-masing digambarkan dengan 13 angka.

![Dari event sentuhan ke peluang](gambar/alur_event_ke_peluang.svg)
*Gambar 3. Perjalanan satu event dari candle keputusan sampai peluang tiga kelas.*

**Tabel 2.** Tiga belas fitur per candle menurut kelompok.

| Kelompok | Fitur | Yang diukur |
|---|---|---|
| Posisi terhadap level | Jarak harga tutup ke level | Seberapa dekat harga dengan PDH/PDL pada tiap candle |
| Bentuk candle | Badan; rentang; wick arah reversal; wick arah continuation | Cara harga bergerak di dalam tiap candle |
| Tren dan volatilitas | Jarak ke EMA50; ATR dibandingkan dengan rata-rata 120 candle | Arah gerak dan tingkat gejolak pasar |
| Volume | Volume dibandingkan dengan jam yang sama pada 20 sesi sebelumnya | Ramai atau sepinya transaksi |
| Waktu | Jam dan hari (masing-masing sebagai sinus dan kosinus); jeda dari candle sebelumnya | Kapan candle terjadi, termasuk lompatan akhir pekan |

Seperti pada Gambar 3, LSTM membaca candle satu per satu dari yang paling lama dan memperbarui ringkasan internalnya pada tiap candle. Ringkasan sesudah candle terakhir diubah menjadi peluang tiga kelas.

![Contoh satu masukan LSTM](gambar/l1_1_contoh_sekuens.png)
*Gambar 4. Masukan untuk satu event: sentuhan PDH pada 4 Januari 2023. Tiap kolom adalah satu candle, dari 45 candle sebelum keputusan (kiri) sampai candle keputusan (paling kanan). Biru berarti di atas rata-rata, merah di bawah.*

Gambar 4 memperlihatkan apa yang dibaca model. Baris teratas, jarak ke level, berubah dari merah ke biru: harga mula-mula jauh di bawah PDH lalu mendekat dan menyentuhnya. Gradient Boosting tidak melihat jalur ini; ia hanya melihat keadaan di kolom paling kanan.

Dua hal dijaga agar **tidak ada kebocoran informasi masa depan**. Pertama, setiap fitur hanya memakai candle yang sudah selesai saat keputusan; ini diuji dengan memotong data tepat pada candle keputusan dan menghitung ulang, dan dari 2.068 event tidak ada satu pun nilai yang berbeda. Kedua, penskalaan fitur memakai rata-rata dan simpangan baku dari data latih saja.

## 5. Pembanding

Pembandingnya sama persis dengan Gradient Boosting, tanpa *machine learning*:

- **B0, peluang dasar:** setiap event diberi peluang yang sama, yaitu frekuensi kelas pada data latih. Log loss di luar sampel 0,9698.
- **B1, heuristik wick:** frekuensi kelas dihitung terpisah untuk event dengan ekor candle panjang (rasio wick ≥ 2/3) dan pendek. Log loss di luar sampel 0,9678.

## 6. Pelatihan dan pemilihan model

Modelnya sengaja kecil: LSTM satu lapis dengan sekitar 6.000 parameter. Tiga hal dipakai untuk melawan *overfitting*, yaitu model yang menghafal data latih:

- ***Dropout* 30%**, yang mematikan sebagian unit secara acak saat pelatihan.
- ***Early stopping*.** Sesudah tiap putaran pelatihan (*epoch*), log loss dihitung pada 15% data latih paling akhir yang tidak dipakai memperbarui bobot. Pelatihan berhenti bila 12 epoch berturut-turut tidak ada perbaikan. Tahun validasi tidak pernah dipakai untuk memutuskan kapan berhenti.
- **Rata-rata lima model.** Hasil jaringan saraf bergantung pada bobot awal yang acak. Tiap konfigurasi dilatih lima kali dengan bobot awal berbeda, dan keluarannya dirata-rata.

Sepuluh konfigurasi diuji: panjang jendela 23, 40, 46, 60, atau 96 candle (satu sesi = 23 candle) dengan 16 atau 32 unit. Pengujian memakai ***walk-forward***: lima kali, model dilatih pada semua tahun sebelum tahun validasi lalu dinilai pada tahun validasi itu (Gambar 1).

![Log loss per konfigurasi LSTM dan tahun validasi](gambar/l3_1_heatmap_konfigurasi.png)
*Gambar 5. Log loss di luar sampel tiap konfigurasi per tahun dan gabungan. Warna lebih gelap berarti lebih baik; bingkai menandai konfigurasi terpilih. Pada nama konfigurasi, L = panjang jendela, h = jumlah unit.*

Konfigurasi terpilih adalah jendela 46 candle dengan 32 unit (log loss 0,9185). Namun yang lebih penting dari Gambar 5 adalah betapa miripnya semua konfigurasi: kesepuluhnya berada dalam rentang 0,0046, dan peringkat pertama hanya 0,0001 di depan peringkat kedua. Model 32 unit selalu sedikit lebih baik daripada 16 unit, sedangkan panjang jendela hampir tidak berpengaruh.

![LSTM terpilih dan pembanding per tahun](gambar/l3_2_model_vs_pembanding.png)
*Gambar 6. Log loss di luar sampel LSTM terpilih, B0, dan B1 per tahun validasi.*

LSTM lebih baik daripada kedua pembanding di kelima tahun, dengan selisih 0,03 sampai 0,07 per tahun. Secara gabungan selisihnya −0,0513 terhadap B0 (interval kepercayaan 95%: −0,0656 sampai −0,0363) dan −0,0493 terhadap B1 (−0,0635 sampai −0,0339). Kedua interval tidak memuat nol.

![Kurva belajar log loss LSTM](gambar/l3_4_kurva_logloss.png)
*Gambar 7. Kurva belajar konfigurasi terpilih: log loss per epoch pada data latih (oranye), data early stopping (hijau), dan tahun validasi (biru), rata-rata dari 25 pelatihan. Garis tipis adalah tiap pelatihan; garis tegak menandai rata-rata epoch terbaik.*

Kurva belajar menunjukkan early stopping bekerja sebagaimana mestinya. Log loss data latih terus turun, sedangkan log loss data early stopping dan tahun validasi sama-sama mendatar sesudah sekitar epoch ke-10. Pelatihan rata-rata dihentikan di epoch ke-15, tepat saat perbaikan di luar data latih berhenti. Garis-garis tipis yang menyebar lebar memperlihatkan besarnya perbedaan antarpelatihan, alasan lima model dirata-rata.

## 7. Model akhir dan kalibrasi

Konfigurasi terpilih dilatih satu kali pada seluruh 1.841 event pengembangan, menghasilkan lima model yang keluarannya dirata-rata. Model tidak dilatih ulang dengan data 2024.

Peluang disebut **terkalibrasi** bila sesuai dengan kenyataan: dari semua event yang diberi peluang Reversal 30%, sekitar 30% memang berakhir Reversal. Kalibrasi dilakukan dengan satu parameter τ yang melunakkan (τ > 1) atau mempertajam (τ < 1) peluang, diestimasi dari data 2024.

![Diagram reliabilitas data 2024](gambar/l5_2_reliabilitas.png)
*Gambar 8. Diagram reliabilitas per kelas pada data 2024, sebelum dan sesudah kalibrasi. Garis diagonal adalah kalibrasi sempurna; titik lebih besar berarti lebih banyak event.*

Hasilnya τ = 1,2375: peluang mentah LSTM terlalu yakin dan perlu dilunakkan. Ini paling jelas pada panel Continuation di Gambar 8. Sebelum kalibrasi, model memberi peluang di atas 0,7 yang tidak terbukti; sesudah kalibrasi titik-titiknya bergeser ke kiri dan mendekati diagonal.

**Tabel 3.** Mutu peluang pada data 2024 (227 event; makin kecil makin baik).

| Prediktor | Log loss | Brier | Galat kalibrasi (ECE) |
|---|---|---|---|
| **LSTM sesudah kalibrasi** | **0,9597** | **0,5812** | 0,0676 |
| LSTM sebelum kalibrasi | 0,9655 | 0,5849 | 0,1013 |
| B0 | 0,9967 | 0,5948 | 0,0153 |
| B1 | 1,0013 | 0,5985 | 0,0496 |

Kalibrasi menurunkan galat kalibrasi sepertiga. Galat kalibrasi B0 tampak paling kecil, tetapi B0 memberi peluang yang sama untuk semua event, sehingga mudah terkalibrasi tanpa mampu membedakan event satu dari lainnya.

Satu hal perlu disebut terang: pada 2024 LSTM lebih baik daripada B0 sebesar 0,0370, tetapi interval 95%-nya −0,0769 sampai +0,0065 dan memuat nol. Dengan 227 event, keunggulan LSTM atas B0 pada 2024 belum dapat dipastikan.

## 8. Aturan keputusan

Peluang belum merupakan rekomendasi. Posisi reversal membayar 2R saat benar dan hanya rugi 1R saat salah, sehingga peluang Reversal yang kecil pun dapat layak. Aturan keputusan, yang sama untuk kedua model, menggabungkan peluang dengan besar hasil menjadi nilai harapan dalam R.

![Dari peluang ke rekomendasi](gambar/alur_keputusan.svg)
*Gambar 9. Alur aturan keputusan. Nilai m_rev = +0,56R adalah rata-rata hasil posisi reversal pada event Netral.*

Model hanya memberi rekomendasi bila nilai harapannya minimal δ = 0,1R; bila tidak, model **abstain**. Ambang ini ditetapkan sebelum model dilatih. Sebagai pembanding dipakai dua strategi tanpa model: **S0** selalu mengambil reversal, dan **S1** mengambil reversal hanya bila wick panjang.

**Tabel 4.** Pratinjau aturan keputusan (R kotor, sebelum biaya).

| Data | Strategi | Event yang diberi rekomendasi | R per event | R per rekomendasi |
|---|---|---|---|---|
| 2024 | **Model** | 45,4% | +0,0084 | +0,0186 |
| 2024 | S0 | 100,0% | +0,0819 | +0,0819 |
| 2024 | S1 | 10,1% | −0,0237 | −0,2343 |
| 2019–2023 | **Model** | 36,1% | +0,0202 | +0,0560 |
| 2019–2023 | S0 | 100,0% | −0,0266 | −0,0266 |
| 2019–2023 | S1 | 9,5% | +0,0130 | +0,1363 |

![R kotor kumulatif](gambar/l6_3_r_kumulatif.png)
*Gambar 10. R kotor kumulatif model (SM), S0, dan S1 pada 2024 (kiri) dan pada 1.152 event di luar sampel 2019–2023 (kanan), urut waktu.*

Gambarannya tidak seragam. Pada 2019–2023 model mengakhiri periode dengan +23,3R, di atas S0 (−30,6R) dan S1 (+15,0R), tetapi sekitar +19R di antaranya berasal dari 2023 saja. Pada 2024 model hanya +1,9R, jauh di bawah S0 (+18,6R).

Kalibrasi juga mengubah perilaku model. Sebelum kalibrasi, model memberi 18 rekomendasi Continuation pada 2024; sesudahnya tidak ada satu pun. Melunakkan peluang membuat nilai harapan Continuation tidak lagi mencapai ambang, sehingga model praktis hanya memilih antara Reversal dan abstain.

## 9. Dibandingkan dengan Gradient Boosting

Karena event, lipatan, dan pembandingnya sama, kedua model dapat dibandingkan event demi event.

![Selisih log loss dengan interval kepercayaan 95 persen](gambar/c2_selisih_ik95.png)
*Gambar 11. Selisih log loss di luar sampel dengan interval kepercayaan 95%. Interval yang memuat nol berarti perbedaannya tidak jelas pada data ini.*

**Tabel 5.** Ringkasan kedua model.

| Ukuran | Gradient Boosting | LSTM |
|---|---|---|
| Masukan per event | 15 angka | 46 candle × 13 angka |
| Log loss di luar sampel 2019–2023 | 0,9282 | 0,9185 |
| Log loss 2024 sesudah kalibrasi | 0,9351 | 0,9597 |
| τ | 1,0100 | 1,2375 |

Kedua model jelas mengungguli pembanding (empat baris terbawah Gambar 11), tetapi tidak jelas mengungguli satu sama lain. Pada 2019–2023 LSTM lebih rendah 0,0097 dengan interval −0,0220 sampai +0,0034; pada 2024 Gradient Boosting lebih rendah 0,0246 dengan interval −0,0015 sampai +0,0537. Keduanya memuat nol.

Peluang kedua model juga tidak identik: korelasinya 0,39 untuk Reversal, 0,63 untuk Continuation, dan 0,80 untuk Netral. Keduanya menangkap sebagian informasi yang berbeda.

## 10. Temuan utama

1. **LSTM mengungguli pembanding secara konsisten pada 2019–2023.** Log loss turun sekitar 0,05 dari 0,97 di kelima tahun validasi. Sinyalnya ada, tetapi lemah.
2. **Membaca jalur harga yang lebih panjang tidak menambah banyak.** Jendela 23 sampai 96 candle memberi hasil yang hampir sama, dan LSTM yang membaca 46 candle tidak jelas lebih baik daripada Gradient Boosting yang hanya melihat keadaan saat sentuhan.
3. **LSTM terlalu yakin dan perlu dikalibrasi.** Berbeda dari Gradient Boosting (τ = 1,01), LSTM memerlukan τ = 1,24.
4. **Keunggulan pada 2024 belum pasti.** Selisih terhadap B0 memuat nol, dan pada tahun itu LSTM kalah dari Gradient Boosting.
5. **Kalibrasi mengubah rekomendasi, bukan hanya angka.** Sesudah kalibrasi model tidak pernah merekomendasikan Continuation pada 2024.
6. **Hasil ekonomi tidak konsisten.** Hasil 2019–2023 bertumpu pada satu tahun, dan pada 2024 seleksi oleh model tidak lebih baik daripada selalu mengambil reversal.

## 11. Keterbatasan dan langkah berikutnya

Hasil di atas perlu dibaca dengan empat catatan:

- **Belum ada pengujian akhir.** Semua angka berasal dari data pengembangan dan kalibrasi. Konfigurasi dipilih pada data yang sama, sehingga angkanya sedikit optimistis.
- **Akurasi hampir sama dengan B0** (59,0% dibandingkan dengan 58,4%). Ini akibat kelas yang tidak seimbang: hampir semua prediktor menebak Continuation. Keunggulan model ada pada besar peluangnya.
- **Semua hasil R masih kotor.** Biaya *spread* belum dikurangi.
- **Model tidak menjelaskan dirinya.** Berbeda dari pohon keputusan, sumbangan tiap fitur pada LSTM tidak dapat dibaca langsung.

Model beserta seluruh parameternya sudah dibekukan. Langkah berikutnya adalah menjalankannya satu kali pada 341 event data uji tanpa pelatihan ulang. Dua pertanyaan dijawab di sana: apakah log loss model tetap lebih rendah daripada B0 dan B1, dan apakah seleksi oleh model memberi R bersih yang lebih baik daripada S0 dan S1 sesudah biaya.
