# Pemodelan Gradient Boosting untuk Reaksi Harga XAUUSD di PDH/PDL

Ringkasan proses, hasil, dan temuan. Status 27 November 2026: tahap pengembangan selesai, data uji belum dibuka.

## 1. Ringkasan

Ketika harga emas (XAUUSD) menyentuh harga tertinggi atau terendah hari sebelumnya (PDH/PDL), apakah harga akan berbalik atau menembus? *Trader* biasanya menjawabnya dengan heuristik, misalnya "ekor *candle* yang panjang berarti harga ditolak". Penelitian ini menguji apakah model *machine learning* dapat mengestimasi peluang kedua hasil itu lebih baik daripada peluang dasar dan heuristik tersebut.

Dokumen ini merangkum model pertama, *gradient boosting* (LightGBM). Hasil utamanya:

- **Model lebih baik daripada kedua pembanding.** *Log loss* di luar sampel 2019–2023 sebesar 0,9282, dibandingkan dengan peluang dasar 0,9698 dan heuristik *wick* 0,9678. Model unggul di kelima tahun validasi.
- **Model paling sederhana yang terpilih.** Dari delapan konfigurasi, yang terbaik adalah pohon berkedalaman 2 dengan 100 iterasi. Model yang lebih rumit selalu lebih buruk.
- **Peluangnya sudah hampir terkalibrasi.** Koreksi kalibrasi τ = 1,01 hampir tidak mengubah apa pun.
- **Hasil ekonominya masih tipis.** Dengan aturan keputusan yang ditetapkan lebih dulu, hasil per rekomendasi +0,19R pada 2024 tetapi hanya +0,01R pada 2019–2023, sebelum biaya.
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

## 3. Alur pemodelan

![Alur pemodelan Gradient Boosting](gambar/alur_gambaran_besar.svg)
*Gambar 2. Enam proses pemodelan. Kotak bergaris putus-putus belum dijalankan.*

Tiap proses menjawab satu pertanyaan:

1. **Fitur.** Informasi apa yang tersedia pada saat keputusan?
2. **Pembanding.** Seberapa baik peluang yang bisa diperoleh tanpa model?
3. **Walk-forward.** Konfigurasi model mana yang paling baik pada data yang belum dilihatnya?
4. **Model akhir.** Konfigurasi terpilih dilatih satu kali pada seluruh data pengembangan.
5. **Kalibrasi.** Apakah peluang model sesuai dengan frekuensi kejadian sebenarnya?
6. **Aturan keputusan.** Kapan sebuah peluang cukup kuat untuk menjadi rekomendasi?

Semua ketetapan yang dapat memengaruhi hasil, yaitu label, fitur, pembanding, pilihan konfigurasi, dan ambang keputusan, ditetapkan sebelum hasilnya terlihat dan tidak diubah sesudahnya.

## 4. Fitur

Model menerima 15 fitur per event. Fitur berarah dikalikan +1 untuk PDH dan −1 untuk PDL, sehingga nilai positif selalu berarti "menuju atau melewati level" dan satu model dapat melayani keduanya. Jarak harga dibagi ATR supaya sebanding antara masa tenang dan masa bergejolak.

**Tabel 2.** Lima belas fitur menurut kelompok.

| Kelompok | Fitur | Yang diukur |
|---|---|---|
| Konteks level | Jenis level; rentang hari sebelumnya; jarak level ke harga buka sesi | Level mana yang disentuh dan seberapa jauh harga sudah berjalan |
| Waktu | Sesi (Asia, London, New York); hari; urutan candle sejak sesi dibuka | Kapan sentuhan terjadi |
| Candle sentuhan | Posisi tutup terhadap level; penetrasi; rasio wick penolakan | Bentuk candle saat menyentuh level |
| Tren | Momentum 6 candle; jarak ke EMA50; *return* minggu berjalan | Arah dan kekuatan gerak sebelum sentuhan |
| Volatilitas | ATR dibandingkan dengan rata-rata 120 candle | Pasar sedang tenang atau bergejolak |
| Aliran dan keteraturan | Chaikin Money Flow 21 candle; *permutation entropy* 48 candle | Tekanan beli/jual, dan seberapa teratur jalur harga |

Hal terpenting pada tahap ini adalah **tidak ada kebocoran informasi masa depan**. Setiap fitur hanya boleh memakai candle yang sudah selesai saat keputusan. Ini diuji dengan memotong data tepat pada candle keputusan, menghitung ulang semua fitur, lalu membandingkannya dengan perhitungan pada data penuh. Dari 2.068 event yang diperiksa di empat titik potong, tidak ada satu pun nilai yang berbeda.

## 5. Pembanding

Model dibandingkan dengan dua pembanding tanpa *machine learning*:

- **B0, peluang dasar:** setiap event diberi peluang yang sama, yaitu frekuensi kelas pada data latih.
- **B1, heuristik wick:** frekuensi kelas dihitung terpisah untuk event dengan ekor candle panjang (rasio wick ≥ 2/3) dan pendek.

![Peluang pembanding](gambar/p2_1_peluang_pembanding.png)
*Gambar 3. Peluang tiga kelas menurut B0 dan B1 pada data pengembangan.*

Gambar 3 memberi temuan awal. Wick panjang memang membawa informasi, tetapi tidak seperti yang biasa diyakini: peluang Reversal hanya naik dari 22,3% menjadi 24,3%. Yang berubah nyata adalah Continuation (57,5% menjadi 48,0%) dan Netral (20,2% menjadi 27,7%). Syarat wick panjang juga hanya terpenuhi pada 9,4% event, sehingga log loss B1 (0,9678) hampir sama dengan B0 (0,9698).

## 6. Validasi dan pemilihan model

Gradient boosting menyusun banyak pohon keputusan kecil secara berurutan; tiap pohon baru memperbaiki sisa kesalahan pohon sebelumnya. Tiga hal mengatur kerumitannya: kedalaman pohon (2 atau 3), jumlah iterasi (100 atau 300), dan jumlah minimal event per daun (20 atau 50). Kedelapan kombinasinya diuji.

Pengujian memakai ***walk-forward***: lima kali, model dilatih pada semua tahun sebelum tahun validasi lalu dinilai pada tahun validasi itu (Gambar 1). Konfigurasi dipilih dari rata-rata log loss atas 1.152 event validasi 2019–2023.

![Log loss per konfigurasi dan tahun validasi](gambar/p3_1_heatmap_konfigurasi.png)
*Gambar 4. Log loss di luar sampel tiap konfigurasi per tahun dan gabungan. Warna lebih gelap berarti lebih baik; bingkai menandai konfigurasi terpilih. Pada nama konfigurasi, d = kedalaman, n = iterasi, m = minimal event per daun.*

Konfigurasi terpilih adalah yang paling sederhana: kedalaman 2, 100 iterasi, minimal 50 event per daun, dengan log loss 0,9282. Polanya konsisten: setiap tambahan kerumitan memperburuk hasil, dan konfigurasi paling rumit (1,0025) bahkan kalah dari B0.

![Model terpilih dan pembanding per tahun](gambar/p3_2_model_vs_pembanding.png)
*Gambar 5. Log loss di luar sampel model terpilih, B0, dan B1 per tahun validasi.*

Model lebih baik daripada kedua pembanding di kelima tahun, dengan selisih 0,03 sampai 0,06 per tahun. Secara gabungan selisihnya −0,0416 terhadap B0 (interval kepercayaan 95%: −0,0567 sampai −0,0259) dan −0,0396 terhadap B1 (−0,0550 sampai −0,0243). Kedua interval tidak memuat nol.

![Kurva belajar log loss](gambar/p3_4_kurva_logloss.png)
*Gambar 6. Kurva belajar konfigurasi terpilih: log loss pada data latih (oranye) dan data validasi (biru) sepanjang iterasi, rata-rata lima lipatan. Garis titik-titik adalah B0.*

Kurva belajar menjelaskan mengapa model sederhana menang. Log loss data latih terus turun, tetapi log loss validasi mencapai titik terendah 0,9257 pada iterasi ke-58 lalu naik lagi: sesudah titik itu model mulai menghafal data latih (*overfitting*). Konfigurasi terpilih, 100 iterasi, berada dekat titik terendah. Jumlah iterasi tidak disetel ulang ke 58, karena pilihan konfigurasi sudah ditetapkan sebelum kurva ini dibuat.

## 7. Model akhir dan kalibrasi

Konfigurasi terpilih dilatih satu kali pada seluruh 1.841 event pengembangan. Model tidak dilatih ulang dengan data 2024.

![Fitur yang paling banyak dipakai model akhir](gambar/p4_2_gain_fitur.png)
*Gambar 7. Sumbangan tiap fitur pada model akhir, diukur dari penurunan kesalahan saat fitur itu dipakai memisah data.*

Fitur yang paling banyak dipakai adalah waktu sejak sesi dibuka (28,0%), disusul rezim volatilitas (10,4%) dan rentang hari sebelumnya (10,3%). Wick penolakan, dasar heuristik B1, hanya menyumbang 3,6%. Gambar ini menunjukkan fitur yang sering dipakai, bukan arah pengaruhnya.

Peluang disebut **terkalibrasi** bila sesuai dengan kenyataan: dari semua event yang diberi peluang Reversal 30%, sekitar 30% memang berakhir Reversal. Kalibrasi dilakukan dengan satu parameter τ yang melunakkan (τ > 1) atau mempertajam (τ < 1) peluang, diestimasi dari data 2024.

![Diagram reliabilitas data 2024](gambar/p5_2_reliabilitas.png)
*Gambar 8. Diagram reliabilitas per kelas pada data 2024, sebelum dan sesudah kalibrasi. Garis diagonal adalah kalibrasi sempurna; titik lebih besar berarti lebih banyak event.*

Hasilnya τ = 1,0100, hampir tepat 1. Titik-titik besar pada Gambar 8 sudah dekat dengan diagonal sebelum kalibrasi, dan kalibrasi hampir tidak menggesernya.

**Tabel 3.** Mutu peluang pada data 2024 (227 event; makin kecil makin baik).

| Prediktor | Log loss | Brier |
|---|---|---|
| **Model sesudah kalibrasi** | **0,9351** | **0,5680** |
| Model sebelum kalibrasi | 0,9351 | 0,5682 |
| B0 | 0,9967 | 0,5948 |
| B1 | 1,0013 | 0,5985 |

Pada 2024, data yang tidak pernah dipakai melatih, model tetap lebih baik daripada B0 sebesar 0,0616 (interval 95%: −0,0997 sampai −0,0269).

## 8. Aturan keputusan

Peluang belum merupakan rekomendasi. Peluang Reversal 30% terdengar kecil, tetapi posisi reversal membayar 2R saat benar dan hanya rugi 1R saat salah. Aturan keputusan menggabungkan peluang dengan besar hasil menjadi nilai harapan dalam R.

![Dari peluang ke rekomendasi](gambar/alur_keputusan.svg)
*Gambar 9. Alur aturan keputusan. Nilai m_rev = +0,56R adalah rata-rata hasil posisi reversal pada event Netral.*

Model hanya memberi rekomendasi bila nilai harapannya minimal δ = 0,1R; bila tidak, model **abstain**. Ambang ini ditetapkan sebelum model dilatih sebagai margin untuk biaya dan ketidakpastian. Sebagai pembanding dipakai dua strategi tanpa model: **S0** selalu mengambil reversal, dan **S1** mengambil reversal hanya bila wick panjang.

**Tabel 4.** Pratinjau aturan keputusan (R kotor, sebelum biaya).

| Data | Strategi | Event yang diberi rekomendasi | R per event | R per rekomendasi |
|---|---|---|---|---|
| 2024 | **Model** | 37,9% | +0,0711 | +0,1877 |
| 2024 | S0 | 100,0% | +0,0819 | +0,0819 |
| 2024 | S1 | 10,1% | −0,0237 | −0,2343 |
| 2019–2023 | **Model** | 48,0% | +0,0031 | +0,0065 |
| 2019–2023 | S0 | 100,0% | −0,0266 | −0,0266 |
| 2019–2023 | S1 | 9,5% | +0,0130 | +0,1363 |

![R kotor kumulatif 2019–2023](gambar/p6_3_r_kumulatif.png)
*Gambar 10. R kotor kumulatif model (SM), S0, dan S1 pada 1.152 event di luar sampel 2019–2023, urut waktu.*

Gambarannya tidak seragam. Pada 2019–2023 model mengakhiri periode dengan +3,6R, jauh di atas S0 (−30,6R) tetapi di bawah S1 (+15,0R). Pada 2024 hasil per rekomendasi model tinggi, tetapi per event masih sedikit di bawah S0, karena 2024 menguntungkan posisi reversal secara umum. Peluang yang lebih baik belum otomatis menjadi hasil transaksi yang lebih baik.

## 9. Dibandingkan dengan LSTM

Model kedua, LSTM, dibangun pada event, lipatan, dan pembanding yang sama, sehingga keduanya dapat dibandingkan event demi event. Rinciannya ada di dokumen LSTM.

![Selisih log loss dengan interval kepercayaan 95 persen](gambar/c2_selisih_ik95.png)
*Gambar 11. Selisih log loss di luar sampel dengan interval kepercayaan 95%. Interval yang memuat nol berarti perbedaannya tidak jelas pada data ini.*

**Tabel 5.** Ringkasan kedua model.

| Ukuran | Gradient Boosting | LSTM |
|---|---|---|
| Log loss di luar sampel 2019–2023 | 0,9282 | 0,9185 |
| Log loss 2024 sesudah kalibrasi | 0,9351 | 0,9597 |
| τ | 1,0100 | 1,2375 |

Kedua model jelas mengungguli pembanding (empat baris terbawah Gambar 11), tetapi tidak jelas mengungguli satu sama lain. LSTM sedikit lebih baik pada 2019–2023 dan Gradient Boosting lebih baik pada 2024; pada keduanya interval selisihnya memuat nol.

## 10. Temuan utama

1. **Ada sinyal, tetapi lemah dan stabil.** Model menurunkan log loss sekitar 0,04 dari 0,97, konsisten di lima tahun validasi dan pada 2024. Ini cukup untuk mengungguli pembanding, tetapi jauh dari kemampuan meramal arah harga.
2. **Kesederhanaan menang.** Setiap tambahan kerumitan memperburuk hasil di luar sampel. Dengan sinyal selemah ini, model yang leluasa lebih banyak menghafal derau.
3. **Heuristik wick hampir tidak menambah informasi.** B1 hanya 0,002 lebih baik daripada B0; wick panjang lebih banyak menandai harga yang tertahan (Netral) daripada harga yang berbalik; dan di dalam model, wick hanya menyumbang 3,6%. Yang paling berpengaruh justru waktu sentuhan dalam sesi dan kondisi volatilitas.
4. **Peluang model dapat dipakai apa adanya.** Kalibrasi hampir tidak diperlukan (τ = 1,01).
5. **Peluang yang lebih baik belum terbukti menjadi hasil ekonomi.** Hasil per rekomendasi tipis, berganti tanda antartahun, dan pada 2019–2023 masih di bawah strategi wick sederhana.
6. **Gradient Boosting dan LSTM setara.** Tidak ada yang jelas lebih unggul pada data pengembangan.

## 11. Keterbatasan dan langkah berikutnya

Hasil di atas perlu dibaca dengan empat catatan:

- **Belum ada pengujian akhir.** Semua angka berasal dari data pengembangan dan kalibrasi. Konfigurasi dipilih pada data yang sama, sehingga angkanya sedikit optimistis.
- **Akurasi model tidak lebih tinggi daripada B0** (57,4% dibandingkan dengan 58,4%). Ini akibat kelas yang tidak seimbang: hampir semua prediktor menebak Continuation. Keunggulan model ada pada besar peluangnya.
- **Semua hasil R masih kotor.** Biaya *spread* belum dikurangi dan dapat menghapus hasil yang setipis ini.
- **Kekhususan PDH/PDL tidak diuji.** Hasil ini tidak menunjukkan bahwa PDH/PDL lebih istimewa daripada level harga lain.

Langkah berikutnya adalah membekukan model beserta seluruh parameternya, lalu menjalankannya satu kali pada 341 event data uji tanpa pelatihan ulang. Dua pertanyaan dijawab di sana: apakah log loss model tetap lebih rendah daripada B0 dan B1, dan apakah seleksi oleh model memberi R bersih yang lebih baik daripada S0 dan S1 sesudah biaya.
