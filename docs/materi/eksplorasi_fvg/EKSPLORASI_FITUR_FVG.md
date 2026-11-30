# Eksplorasi Fitur Baru untuk Model Gradient Boosting: FVG dan Bentuk Candle Sentuhan

Ringkasan proses, hasil, dan temuan. Status 30 November 2026: pengembangan selesai, data uji sudah dibuka satu kali, dan eksplorasi diulang dengan label 1/1/12. Seluruh isi dokumen ini bersifat **eksploratif**.

<!-- daftar-isi -->

## 1. Ringkasan

Model *gradient boosting* penelitian ini sudah lebih baik daripada pembanding, tetapi keunggulannya hampir seluruhnya datang dari menebak kapan harga **tidak bergerak jauh** (kelas Netral). **Arah** gerakan, yaitu berbalik atau menembus, tetap hampir tidak bisa dibedakan. Eksplorasi ini menguji apakah fitur yang dipakai *trader*, terutama *Fair Value Gap* (FVG) dan bentuk *candle* sentuhan, dapat menambah informasi arah.

- **Fitur baru dirancang bersama peneliti** dari 11 usulan, lalu definisinya ditetapkan sebelum label dibaca.
- **Rancangannya perbandingan dua model.** Model A memakai fitur dasar. Model A+F memakai fitur dasar ditambah enam fitur FVG. Keduanya dilatih dan dinilai dengan cara yang sama.
- **Menurut aturan yang ditetapkan lebih dulu, fitur FVG tidak membantu.** Model A+F hanya lebih baik pada 2 dari 5 tahun validasi, sedangkan syaratnya minimal 3. *Log loss* gabungan hanya turun 0,0011.
- **Arah tetap hampir lempar koin.** Kemampuan membedakan Reversal dari Continuation hanya naik dari 0,528 ke 0,535 (0,5 = acak).
- **Fitur "candle sentuhan mengisi FVG" tidak dipakai model sama sekali**, karena kasusnya hanya 84 dalam delapan tahun.
- **Data uji 2025–2026 menguatkan kesimpulan itu.** Fitur FVG sedikit memperburuk *log loss* (+0,0034), arah tetap tidak terprediksi, dan kedua model tidak lebih baik daripada pembanding secara meyakinkan (Bagian 8).
- **Dengan label 1/1/12 hasilnya lebih buruk.** Begitu kelas Netral hampir hilang, kedua model kalah dari pembanding, dan FVG tetap tidak membantu (Bagian 9).

## 2. Latar belakang

Satu **event** adalah sentuhan pertama harga pada harga tertinggi atau terendah hari sebelumnya (PDH/PDL), diamati pada *candle* 1 jam. Model memberi peluang tiga hasil: **Reversal** (harga berbalik), **Continuation** (harga menembus), dan **Netral** (tidak ada yang tercapai dalam 8 *candle*).

Semua eksplorasi sebelumnya berakhir pada pola yang sama: model cukup baik mengenali Netral, tetapi hampir tidak bisa membedakan Reversal dari Continuation. Peneliti lalu mengusulkan fitur dari sudut pandang *trader*, yaitu alasan pasar untuk berbalik atau menembus ketika menyentuh level.

**Tabel 1.** Sebelas usulan fitur peneliti dan bentuknya di model.

| No | Usulan | Bentuk di model |
|---|---|---|
| 1 | Bentuk *candle* sentuhan | *body*, rentang, dan *wick* penolakan *candle* sentuhan |
| 2 | Alasan pasar: FVG *fresh* sebagai target dan FVG di luar batas *stop* | F1 dan F2 (jarak ke FVG) |
| 3 | *Candle* sentuhan masuk ke FVG *fresh* | F3 dan F4 (kedalaman isi, posisi *close*) |
| 4 | Level PDH/PDL berada di dalam FVG H1/Daily | F5 dan F6 |
| 5 | Bentuk *candle* harian sebelumnya (tren, penolakan, *ranging*) | *body* D-1, *wick* D-1, rentang D-1, tren 5 hari |
| 6 | *Wick* penolakan | digabung dengan nomor 1 |
| 7 | Jarak *close* ke level | dibuang, sama dengan nomor 10 |
| 8 | Jarak *open* sesi ke level | jarak level ke *open* sesi 18.00 NY |
| 9 | Level seberang sudah tersentuh | ya/tidak, sebelum *candle* sentuhan |
| 10 | Jarak level ke *close* (titik *entry*) | posisi *close* terhadap level |
| 11 | Waktu: sesi, hari, urutan *candle* | sesi, hari, urutan *candle* sejak 18.00 NY |

Dari diskusi ditambahkan tiga fitur: **penetrasi** (seberapa jauh *wick* menembus level), **momentum pendekatan** (seberapa cepat harga datang ke level), dan **rezim volatilitas** (apakah pasar sedang lebih liar dari biasanya).

## 3. Rancangan

Label tetap sama dengan model penelitian: target 2 × ATR ke arah berbalik, *stop* 1 × ATR ke arah menembus, dan batas waktu 8 *candle*. ATR adalah ukuran rata-rata rentang gerak harga. Data juga dibagi dengan cara yang sama.

![Pembagian data menurut waktu](gambar/alur_pembagian_data.svg)
*Gambar 1. Pemakaian data per tahun. Bagian 6 memakai lima tahun validasi 2019–2023; Bagian 8 memakai data uji.*

Eksplorasi ini hanya memakai *gradient boosting*. Itu keputusan cakupan, bukan karena model LSTM lebih buruk, dan hasilnya tidak dibaca sebagai perbandingan kedua model.

Untuk mengukur sumbangan FVG secara langsung, dua model dibandingkan:

- **Model A**: 17 fitur dasar (bentuk *candle* sentuhan, konteks harian, waktu).
- **Model A+F**: 17 fitur dasar ditambah 6 fitur FVG.

Keduanya memakai delapan konfigurasi dan lima lipatan *walk-forward* yang sama dengan model penelitian. Pada setiap lipatan, model dilatih pada tahun-tahun sebelumnya lalu dinilai pada tahun berikutnya.

**Aturan bacaan ditetapkan sebelum label dibaca:** fitur FVG dinilai membantu bila *log loss* model A+F lebih kecil daripada model A pada sedikitnya 3 dari 5 tahun validasi.

![Alur pengembangan](gambar/alur_proses.svg)
*Gambar 2. Alur pengembangan, dari usulan fitur sampai data uji.*

## 4. Fitur

### 4.1 Fair Value Gap

FVG adalah celah harga yang ditinggalkan gerakan cepat tiga *candle*:

- **BISI** (FVG *bullish*): *low candle* ketiga lebih tinggi daripada *high candle* pertama. Celahnya ada di bawah harga.
- **SIBI** (FVG *bearish*): *high candle* ketiga lebih rendah daripada *low candle* pertama. Celahnya ada di atas harga.

Aturan yang ditetapkan:

- Celah minimal 0,2 × ATR *timeframe*-nya sendiri, supaya celah receh tidak ikut dihitung.
- **Fresh** berarti belum ada *candle* sesudahnya yang masuk ke zona.
- **Belum tertutup** berarti belum ada *candle* yang menembus sisi terjauh zona. Aturan ini khusus untuk F5/F6, karena level yang berada di dalam zona pasti sudah menyentuh zona itu.
- Riwayat yang diperiksa: 120 *candle* untuk H1 (sekitar 5 sesi) dan 20 hari untuk Daily.
- FVG lebih jauh dari 5,57 ATR H1 tidak dihitung. Angka ini adalah median rasio ATR harian terhadap ATR H1, yaitu kira-kira pergerakan satu hari biasa.

**Tabel 2.** Enam fitur FVG (blok F). Semua dicerminkan untuk PDL, sehingga "di atas PDH" setara dengan "di bawah PDL".

| Kode | Yang diukur | Kosong bila |
|---|---|---|
| F1 | Jarak *entry* ke FVG H1 *fresh* terdekat ke arah berbalik | tidak ada FVG dalam 5,57 ATR |
| F2 | Jarak *entry* ke FVG H1 *fresh* terdekat ke arah menembus, **di luar** batas *stop* | tidak ada FVG antara 1 dan 5,57 ATR |
| F3 | Seberapa dalam *candle* sentuhan masuk ke FVG H1 *fresh* di luar level (0 = baru menyentuh tepi, ≥ 1 = tembus) | *candle* tidak mencapai FVG |
| F4 | Posisi *close candle* sentuhan terhadap zona F3 (< 0 ditolak, 0–1 di dalam, > 1 tembus) | sama dengan F3 |
| F5 | Level berada di dalam SIBI (PDH) atau BISI (PDL) H1 yang belum tertutup | – (ya/tidak) |
| F6 | Sama dengan F5 untuk FVG Daily | – (ya/tidak) |

![Contoh F5 dan F6](gambar/ilustrasi_F5_F6.png)
*Gambar 3. Contoh F5 dan F6 dari data pengembangan. Level PDH berada di dalam SIBI, dan level PDL berada di dalam BISI, yang belum tertutup.*

![Contoh F3 dan F4](gambar/ilustrasi_F3_F4_h1.png)
*Gambar 4. Contoh F3 dan F4: candle sentuhan masuk ke SIBI H1 fresh di atas PDH, lalu ditolak, tertahan di dalam, atau tembus.*

### 4.2 Fitur dasar

**Tabel 3.** Tujuh belas fitur dasar (blok A). Jarak harga dibagi ATR, dan fitur berarah dicerminkan untuk PDL.

| Kelompok | Fitur |
|---|---|
| *Candle* sentuhan | jenis level, *body*, rentang, *wick* penolakan, penetrasi, posisi *close* terhadap level |
| Pendekatan dan volatilitas | jarak level ke *open* sesi, momentum 6 *candle*, rezim volatilitas |
| Hari sebelumnya | *body* D-1, *wick* D-1 di sisi level, rentang D-1, tren 5 hari, level seberang sudah tersentuh |
| Waktu | sesi (Asia, London, New York), hari, urutan *candle* sejak 18.00 NY |

![Ilustrasi momentum, volatilitas, dan penetrasi](gambar/ilustrasi_f06_f07_f10.png)
*Gambar 5. Momentum pendekatan, rezim volatilitas, dan penetrasi pada dua sentuhan PDH: yang didekati cepat saat pasar liar, dan yang didekati pelan saat pasar sepi.*

### 4.3 Keputusan selama diskusi

1. **Usulan nomor 7 dibuang**, karena jarak *close* ke level sendiri sama dengan nomor 10.
2. **Usulan nomor 3 dipindah dari Daily ke H1.** Pada versi Daily, 140 dari 174 kasus adalah SIBI yang terbentuk dari tiga hari terakhir. Tepi bawahnya sama persis dengan PDH, sehingga setiap sentuhan otomatis terhitung "mengisi". Versi H1 tidak punya kasus seperti itu.
3. **F5 dan F6 cukup ya/tidak.** Kasus level di dalam zona yang searah hampir tidak ada (1 event untuk H1, 15 untuk Daily).
4. **FVG di antara *entry* dan *stop* tidak dijadikan fitur**, karena hanya muncul pada 4,2% event.

## 5. Pemeriksaan fitur

Fitur dihitung untuk 1.841 event pengembangan dan 227 event kalibrasi. Pemeriksaan ini dilakukan tanpa melihat label.

**Tabel 4.** Banyaknya event yang punya nilai pada fitur FVG.

| Fitur | Pengembangan 2016–2023 | Kalibrasi 2024 |
|---|---|---|
| F1 (FVG ke arah berbalik) | 1.080 (58,7%) | 136 (59,9%) |
| F1 dalam jangkauan target 2 ATR | 573 (31,1%) | 72 (31,7%) |
| F2 (FVG di luar *stop*) | 327 (17,8%) | 39 (17,2%) |
| F3/F4 (*candle* masuk ke FVG) | 84 (4,6%) | 15 (6,6%) |
| F5 (level di FVG H1) | 272 (14,8%) | 41 (18,1%) |
| F6 (level di FVG Daily) | 200 (10,9%) | 34 (15,0%) |

Ada dua pemeriksaan lain:

- **Tidak ada fitur yang mengintip masa depan.** Fitur dihitung ulang dari data yang dipotong pada empat titik waktu, dan hasilnya identik.
- **Fitur yang sama dengan model penelitian bernilai identik** untuk setiap event.

## 6. Hasil

**Tabel 5.** *Log loss* di luar sampel per tahun validasi (makin kecil makin baik). Kedua model memilih konfigurasi yang sama: pohon berkedalaman 2, 100 iterasi.

| Tahun | Model A | Model A+F | A+F − A | Peluang dasar (B0) |
|---|---|---|---|---|
| 2019 | 0,8933 | 0,8887 | −0,0046 | 0,9563 |
| 2020 | 0,9657 | 0,9687 | +0,0030 | 1,0035 |
| 2021 | 0,9051 | 0,9004 | −0,0047 | 0,9764 |
| 2022 | 0,9122 | 0,9127 | +0,0005 | 0,9452 |
| 2023 | 0,9188 | 0,9191 | +0,0003 | 0,9683 |
| **Gabungan** | **0,9189** | **0,9177** | **−0,0011** | 0,9698 |

![Log loss per tahun validasi](gambar/g1_logloss_per_lipatan.png)
*Gambar 6. Log loss model A, model A+F, dan peluang dasar per tahun validasi. Angka di titik adalah selisih A+F − A.*

**Bacaan aturan:** model A+F lebih baik pada 2 dari 5 tahun (2019 dan 2021). Syaratnya minimal 3, jadi **fitur FVG tidak membantu**.

**Tabel 6.** Perbandingan dengan pembanding dan model penelitian (gabungan 2019–2023). B1 adalah heuristik *wick* panjang.

| Model | *Log loss* | Selisih terhadap B0 | Selisih terhadap B1 |
|---|---|---|---|
| Model penelitian (15 fitur) | 0,9282 | −0,0416 | −0,0396 |
| Model A | 0,9189 | −0,0509 | −0,0489 |
| Model A+F | 0,9177 | −0,0521 | −0,0500 |

Dari mana perbaikan *log loss* itu datang? Tabel 7 memisahkan kemampuan model mengenali Netral dari kemampuannya membedakan arah. Ukurannya AUC: 0,5 berarti acak, 1 berarti sempurna.

**Tabel 7.** AUC di luar sampel 2019–2023 (1.152 event).

| Model | Reversal vs lainnya | Netral vs lainnya | Arah (Reversal vs Continuation) |
|---|---|---|---|
| Model penelitian | 0,560 | 0,730 | 0,514 |
| Model A | 0,574 | 0,746 | 0,528 |
| Model A+F | 0,581 | 0,748 | 0,535 |

![Porsi gain per fitur](gambar/g2_porsi_gain.png)
*Gambar 7. Porsi sumbangan tiap fitur pada model A+F yang dilatih pada seluruh data pengembangan. Fitur FVG (oranye) menyumbang 4,2% secara total.*

## 7. Temuan

1. **FVG tidak menambah informasi arah yang berarti.** Kemampuan membedakan arah hanya naik dari 0,528 ke 0,535, dan *log loss* gabungan hanya turun 0,0011. Pada tiga dari lima tahun, model dengan FVG malah sedikit lebih buruk.
2. **Kasus "candle sentuhan masuk ke FVG" terlalu jarang untuk dipelajari.** F3 dan F4 menyumbang 0%. Dengan hanya sekitar 10 kasus per tahun, model tidak bisa membangun aturan darinya. Hasil ini tidak membuktikan bahwa kasus tersebut tidak penting; datanya saja yang terlalu sedikit.
3. **Yang dipakai model tetap informasi "kapan".** Urutan *candle* sejak sesi dibuka dan rezim volatilitas adalah dua fitur terkuat (24% dan 12%). Hasil ini sama dengan diagnosis sebelumnya: model tahu kapan harga cenderung diam, tetapi tidak tahu ke mana harga akan bergerak.
4. **Model A lebih baik daripada model penelitian**, tetapi perbaikannya ada pada pengenalan Netral (AUC 0,730 → 0,746), bukan pada arah. Perbandingan ini tidak ditetapkan sebelum dihitung, jadi angkanya hanya deskriptif. Model penelitian tetap model utama penelitian.
5. **Batasan.** Hasil ini eksploratif. Data uji 2025–2026 sudah pernah dilihat untuk model penelitian, sehingga hasil ujinya (Bagian 8) juga tidak bisa dibaca sebagai konfirmasi. Konfirmasi yang sah memerlukan data sesudah Juli 2026.

## 8. Hasil data uji

Sebelum data uji dibuka, rancangannya ditetapkan lebih dulu:

- **Kedua model dievaluasi**, tanpa memilih model sesudah hasilnya terlihat.
- Kedua model dilatih sekali pada seluruh data pengembangan, lalu dikalibrasi pada 2024 (Tabel 8).
- Prediksi dibekukan sebelum label data uji dibaca.
- Kriterianya sama dengan evaluasi model penelitian: mutu peluang terhadap B0 dan B1, dan hasil strategi dengan ambang keputusan 0,1R.

Hasilnya tetap **eksploratif**.

**Tabel 8.** Kalibrasi pada 2024 (227 event). τ adalah faktor pelunak peluang; τ mendekati 1 berarti peluang hampir tidak perlu dikoreksi.

| Model | τ | *Log loss* 2024 sebelum → sesudah kalibrasi | B0 | B1 |
|---|---|---|---|---|
| Model A | 1,0510 | 0,9390 → 0,9386 | 0,9967 | 1,0013 |
| Model A+F | 1,0538 | 0,9406 → 0,9402 | 0,9967 | 1,0013 |

Data uji berisi 341 event (2 Januari 2025 – 30 Juli 2026, 83 minggu): Reversal 62, Continuation 218, Netral 61.

### 8.1 Mutu peluang

**Tabel 9.** *Log loss* data uji dan selisihnya terhadap pembanding, dengan selang kepercayaan 95% dari *bootstrap* per minggu. Selisih negatif berarti model lebih baik.

| Model | *Log loss* | Selisih terhadap B0 [IK 95%] | Selisih terhadap B1 [IK 95%] |
|---|---|---|---|
| Model A | 0,8955 | −0,0196 [−0,0524; +0,0125] | −0,0161 [−0,0478; +0,0146] |
| Model A+F | 0,8989 | −0,0162 [−0,0482; +0,0157] | −0,0127 [−0,0440; +0,0183] |

- Pembanding: B0 = 0,9151 dan B1 = 0,9116. Model penelitian pada data uji yang sama = 0,9034.
- Untuk kedua model, selang kepercayaannya masih memuat nol. Jadi **keunggulan atas pembanding tidak terbukti**.

**Tabel 10.** AUC pada data uji (0,5 = acak).

| Model | Arah (Reversal vs Continuation) | Netral vs lainnya |
|---|---|---|
| Model A | 0,482 | 0,712 |
| Model A+F | 0,469 | 0,711 |

Kedua model tidak pernah menempatkan Reversal sebagai kelas dengan peluang tertinggi.

### 8.2 Hasil strategi

Rekomendasi model (ambang 0,1R) dibandingkan dengan dua strategi acuan: **S0** selalu mengambil *reversal*, dan **S1** mengambil *reversal* hanya bila *wick* penolakan panjang.

**Tabel 11.** Hasil strategi pada data uji, sebelum biaya *spread*.

| Strategi | Jumlah transaksi | Total R | R per event |
|---|---|---|---|
| Model A | 150 (129 *reversal*, 21 *continuation*; 44% event) | −25,2 | −0,074 |
| Model A+F | 143 (126 *reversal*, 17 *continuation*; 42% event) | −27,2 | −0,080 |
| S0 (selalu *reversal*) | – | −67,5 | −0,198 |
| S1 (*wick* panjang) | – | −2,2 | −0,007 |

Kedua model lebih baik daripada S0 (selang kepercayaan positif), tetapi tidak lebih baik daripada S1: rata-ratanya lebih rendah, dan pada sebagian biaya *spread* selisihnya sudah jelas negatif. Kriteria strategi tidak terpenuhi pada biaya *spread* mana pun.

### 8.3 Model A+F dibandingkan dengan model A

Selisih *log loss* A+F − A pada data uji = +0,0034 [IK 95% −0,0009; +0,0076]. Pada 93% ulangan *bootstrap*, model dengan FVG lebih buruk. Arahnya sama dengan hasil pengembangan: fitur FVG tidak membantu, bahkan sedikit memperburuk.

### 8.4 Temuan data uji

1. **Model A memberi *log loss* uji terbaik sejauh ini** (0,8955, dibandingkan 0,9034 untuk model penelitian), tetapi belum lebih baik daripada B0/B1 secara meyakinkan. Perbaikannya berasal dari pengenalan Netral, bukan dari arah.
2. **FVG tidak membantu di data uji**, dan arahnya malah sedikit memperburuk.
3. **Arah tetap tidak terprediksi.** AUC arah pada 2025–2026 bahkan di bawah 0,5.
4. **Pilihan *reversal* tetap merugi.** Pola ini sama dengan model penelitian: sebagian besar pilihan *reversal* datang dari "harga tidak akan bergerak jauh", bukan dari "harga akan berbalik".

## 9. Pengulangan dengan label 1/1/12

Peneliti meminta eksplorasi yang sama diulang dengan label lain: target 1 × ATR, *stop* 1 × ATR, dan batas waktu 12 *candle*. Data tetap mulai 2016, pembagian tahunnya sama, dan fitur, definisi FVG, serta aturan bacaannya tidak diubah. Rencana dan dugaan hasilnya ditulis sebelum label dibaca.

Dengan label ini, hampir semua event langsung mencapai salah satu batas. Pada data pengembangan (1.751 event) hanya 30 event yang Netral; sisanya Reversal 819 dan Continuation 902. Jadi soalnya praktis hanya soal arah.

**Dugaan sebelum dihitung:** keunggulan model di label sebelumnya datang dari Netral, sehingga di label 1/1/12 model akan setara dengan pembanding, dan FVG tidak akan membantu.

**Tabel 12.** *Log loss* di luar sampel per tahun validasi, label 1/1/12.

| Tahun | Model A | Model A+F | A+F − A |
|---|---|---|---|
| 2019 | 0,7797 | 0,7719 | −0,0077 |
| 2020 | 0,8034 | 0,8096 | +0,0062 |
| 2021 | 0,7923 | 0,7906 | −0,0016 |
| 2022 | 0,7607 | 0,7623 | +0,0016 |
| 2023 | 0,7336 | 0,7372 | +0,0036 |
| **Gabungan** | **0,7741** | **0,7745** | **+0,0004** |

**Tabel 13.** Perbandingan dengan pembanding (B0 = 0,7706, B1 = 0,7705) dan AUC, label 1/1/12.

| Model | *Log loss* | Selisih terhadap B0 | Selisih terhadap B1 | AUC arah | AUC Netral |
|---|---|---|---|---|---|
| Model A | 0,7741 | +0,0035 | +0,0036 | 0,538 | 0,663 |
| Model A+F | 0,7745 | +0,0039 | +0,0040 | 0,532 | 0,670 |

Temuan label 1/1/12:

1. **Dugaan terpenuhi, bahkan lebih buruk.** Kedua model kalah dari pembanding (selisih positif). Hasil ini sama dengan eksplorasi sebelumnya pada data mulai 2010 dengan label yang sama.
2. **FVG tetap tidak membantu.** Model A+F hanya lebih baik pada 2 dari 5 tahun, dan selisih gabungannya +0,0004.
3. **Arah sedikit di atas acak (AUC 0,53–0,54), tetapi tidak cukup.** Fitur terkuat sekarang tren lima hari, yang sebelumnya terbukti bergantung pada kondisi pasar per periode.
4. **Data uji belum dibuka untuk label ini.** Karena model sudah kalah dari pembanding di data pengembangan, kriteria mutu peluang di data uji praktis tidak mungkin terpenuhi.
