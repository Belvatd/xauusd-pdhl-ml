# Proses Data Engineering: dari Data Mentah XAUUSD ke Event Berlabel

Ringkasan proses, hasil, dan temuan. Status 27 November 2026: seluruh tahap selesai; data uji sudah dipisahkan dan belum dibuka.

## 1. Ringkasan

Penelitian ini bertanya: ketika harga emas (XAUUSD) menyentuh harga tertinggi atau terendah hari sebelumnya (PDH/PDL), apakah harga akan berbalik atau menembus? Sebelum pertanyaan itu dapat dijawab model, data harga mentah harus diubah menjadi daftar kejadian yang jelas: kapan tepatnya harga menyentuh level, dan apa yang terjadi sesudahnya.

Dokumen ini merangkum tahap tersebut, yang disebut *data engineering*. Hasilnya menjadi masukan bagi dua model yang dirangkum di dokumen terpisah (Gradient Boosting dan LSTM). Hasil utamanya:

- **Dari 100.000 candle menjadi 2.409 event.** Data mentah 1 jam selama hampir 17 tahun diolah menjadi 2.409 sentuhan PDH/PDL yang valid pada 2016 sampai Juli 2026.
- **Data dibagi tiga menurut waktu.** Pengembangan 1.841 event (2016–2023), kalibrasi 227 event (2024), dan uji 341 event (2025 – Juli 2026). Data uji disimpan terpisah dan belum dibuka.
- **Harga lebih sering menembus daripada berbalik.** Pada data pengembangan, 56,6% event berakhir Continuation, 22,5% Reversal, dan 20,9% Netral.
- **Data mentah hampir bersih.** Tidak ada candle ganda atau harga yang tidak konsisten. Yang dibuang hanya 126 candle artefak, dan 8 event dikeluarkan karena ada candle yang hilang.
- **Tidak ada informasi masa depan yang terbawa.** Setiap angka pada sebuah event hanya dihitung dari candle yang sudah selesai saat keputusan diambil.

## 2. Data mentah

Sumber data adalah ekspor harga XAUUSD dari platform MetaTrader (Blue Capital Trading) dengan periode 1 jam. Tiap baris adalah satu *candle*: harga buka, tertinggi, terendah, dan tutup dalam satu jam, beserta *tick volume*, yaitu jumlah perubahan harga yang tercatat dalam jam itu.

Datanya berisi 100.000 candle, dari 16 November 2009 sampai 31 Juli 2026, dengan waktu dicatat dalam UTC. Periode penelitian dimulai 2016. Candle sebelum itu tidak menghasilkan event dan hanya dipakai untuk menghitung nilai awal indikator.

## 3. Alur pengolahan

![Alur data engineering](gambar/alur_data.svg)
*Gambar 1. Tujuh langkah dari data mentah sampai event berlabel, dengan jumlah data di tiap langkah.*

Tiap langkah menjawab satu pertanyaan:

1. **Pembersihan.** Candle mana yang layak dipakai, dan pukul berapa sebenarnya tiap candle terjadi di pasar?
2. **Sesi dan level.** Di mana batas satu hari perdagangan, dan berapa PDH serta PDL-nya?
3. **Deteksi event.** Kapan harga pertama kali menyentuh PDH atau PDL?
4. **Penyaringan.** Event mana yang hasilnya tidak dapat dipastikan sehingga harus dikeluarkan?
5. **Pembagian data.** Event mana untuk mengembangkan model, dan mana yang disimpan untuk pengujian akhir?
6. **Pelabelan.** Sesudah sentuhan, apakah harga berbalik, menembus, atau tidak ke mana-mana?

Semua aturan pada langkah-langkah ini ditetapkan sebelum label dihitung, sehingga tidak ada aturan yang dipilih karena hasilnya.

## 4. Pembersihan dan zona waktu

**Tabel 1.** Pemeriksaan dan pembersihan data mentah.

| Pemeriksaan | Hasil | Tindakan |
|---|---|---|
| Waktu candle ganda | 0 | – |
| Harga tidak konsisten (misalnya terendah di atas harga buka) | 0 | – |
| Candle di jam jeda harian 17.00 New York | 126, hampir semuanya hanya berisi 1 menit data, pada 2015–2017 | Dibuang |
| Candle hilang | Ada di 9 sesi | Tidak diisi; event yang terdampak dikeluarkan (Bagian 6) |
| Candle sebelum 2015 | 31.438 | Hanya untuk menghitung nilai awal indikator |

Sesudah pembersihan tersisa 68.436 candle dalam 2.988 sesi, dari 2015 sampai Juli 2026.

Dua keputusan di tahap ini penting bagi kebenaran seluruh hasil.

**Zona waktu.** Pasar emas berjeda setiap hari pukul 17.00–18.00 waktu New York, dan batas hari perdagangan mengikuti jeda itu. Karena data dicatat dalam UTC dan New York berganti waktu musim panas dua kali setahun, kesalahan satu jam akan menggeser batas hari dan mengubah nilai PDH/PDL. Konversi diperiksa pada minggu sebelum dan sesudah setiap pergantian waktu musim panas: 42 dari 42 minggu lulus, artinya jeda harian selalu jatuh tepat di pukul 17.00–18.00.

**Candle artefak dan candle hilang.** Candle di jam jeda dibuang karena bila dibiarkan akan dianggap candle pertama hari berikutnya. Candle yang hilang sengaja tidak diisi dengan perkiraan atau dengan data penyedia lain; lebih aman mengeluarkan beberapa event daripada membuat data.

## 5. Sesi dan level PDH/PDL

Satu **sesi** adalah satu hari perdagangan, dari pukul 17.00 New York sampai 17.00 keesokan harinya. Sesi normal berisi 23 candle (pukul 18.00 sampai 16.00), dan 88% sesi berbentuk demikian. Sisanya adalah hari libur Amerika Serikat yang ditutup lebih awal; sesi seperti ini hanya diberi tanda dan tetap dipakai.

**PDH** dan **PDL** adalah harga tertinggi dan terendah sesi sebelumnya. Bila sesi sebelumnya libur penuh, seperti Natal atau Tahun Baru, level diambil dari sesi terakhir yang ada.

Ukuran jarak yang dipakai di seluruh penelitian adalah **ATR** (*average true range*), rata-rata rentang gerak harga 14 candle terakhir. Riwayat 2009–2014 dipakai agar ATR sudah terisi sejak candle pertama 2015, dan tahun 2015 sendiri dijadikan masa pemanasan tanpa event. Periode penelitian, 2016 sampai Juli 2026, berisi 2.730 sesi.

## 6. Deteksi event

Satu **event** adalah candle pertama dalam sebuah sesi yang menyentuh PDH (harga tertingginya mencapai PDH) atau PDL (harga terendahnya mencapai PDL). Satu sesi menghasilkan paling banyak dua event, satu per level. Keputusan dianggap diambil saat candle sentuhan itu ditutup, dan harga tutupnya menjadi harga masuk.

![Contoh satu event](gambar/d1_contoh_event.png)
*Gambar 2. Contoh satu event. Daerah abu-abu adalah sesi sebelumnya, yang menentukan PDH dan PDL. Pada sesi berikutnya harga naik dan menyentuh PDH; dari candle itu dipasang target, stop, dan batas waktu yang dipakai untuk memberi label (Bagian 7).*

Tidak semua level menghasilkan event.

**Tabel 2.** Yang terjadi pada tiap level di 2.730 sesi periode penelitian.

| Level | Tersentuh (event) | Tidak tersentuh sepanjang sesi | Sesi dibuka sudah di luar level |
|---|---|---|---|
| PDH | 1.345 (49,3%) | 1.330 (48,7%) | 55 (2,0%) |
| PDL | 1.179 (43,2%) | 1.510 (55,3%) | 41 (1,5%) |

Bila sesi dibuka dengan harga yang sudah melewati level, tidak ada "sentuhan" yang dapat diamati, sehingga level itu tidak menghasilkan event.

Dari 2.524 event yang terdeteksi, sebagian dikeluarkan karena hasilnya tidak dapat dipastikan.

**Tabel 3.** Dari event terdeteksi ke event valid.

| Bagian data | Terdeteksi | Keluar: jendela 8 candle melewati akhir pekan | Keluar: ada candle hilang | Valid |
|---|---|---|---|---|
| Pengembangan (2016–2023) | 1.921 | 75 | 5 | **1.841** |
| Kalibrasi (2024) | 243 | 16 | 0 | **227** |
| Uji (2025 – Juli 2026) | 360 | 17 | 3 | **341** |
| **Total** | 2.524 | 108 | 8 | **2.409** |

Satu event uji terkena kedua alasan sekaligus, sehingga jumlah yang keluar 115, bukan 116. Event di akhir pekan dikeluarkan karena label memerlukan 8 candle berurutan sesudah keputusan, dan jeda akhir pekan memutus urutan itu. Hasil akhirnya rata-rata 0,88 event valid per sesi.

![Jam sentuhan pertama](gambar/d2_jam_sentuhan.png)
*Gambar 3. Jumlah event menurut jam buka candle sentuhan, urut dari awal sesi. Warna menandai sesi pasar Asia, London, dan New York.*

Sentuhan tidak tersebar merata. Dua puncaknya ada di awal sesi (213 event pada candle pukul 18.00) dan saat pasar New York dibuka (215 event pada pukul 08.00). Lebih dari separuh sentuhan (52,8%) terjadi pada jam pasar Asia.

## 7. Pelabelan

Setiap event diberi label dengan metode ***triple barrier***. Dari harga masuk dipasang tiga batas, seperti pada Gambar 2:

- **target** sejauh 2 × ATR ke arah berbalik dari level,
- **stop** sejauh 1 × ATR ke arah menembus level,
- **batas waktu** 8 candle.

Label ditentukan oleh batas yang tersentuh lebih dulu. Hasil transaksi dinyatakan dalam **R**, kelipatan risiko yang dipertaruhkan.

**Tabel 4.** Tiga label, proporsinya pada data pengembangan, dan hasilnya dalam R (sebelum biaya).

| Label | Yang terjadi dalam 8 candle | Proporsi | Hasil posisi *reversal* | Hasil posisi *continuation* |
|---|---|---|---|---|
| Reversal | Target tersentuh lebih dulu | 22,5% (414) | +2R | −1R |
| Continuation | Stop tersentuh lebih dulu | 56,6% (1.042) | −1R | +0,5R |
| Netral | Tidak ada batas yang tersentuh | 20,9% (385) | +0,56R (rata-rata) | −0,28R (rata-rata) |

Bila target dan stop tersentuh dalam candle yang sama, urutannya tidak dapat diketahui dari data 1 jam. Event seperti itu dilabeli Continuation, pilihan yang merugikan posisi reversal, dan terjadi pada 14 event (0,8%).

![Komposisi label per tahun](gambar/p0_1_label_per_tahun.png)
*Gambar 4. Komposisi label per tahun. Angka di atas batang adalah jumlah event; garis tegak memisahkan data pengembangan dan kalibrasi.*

Jumlah event per tahun stabil, 226 sampai 236, dan Continuation menjadi kelas terbanyak di setiap tahun (51% sampai 61%). Proporsi Reversal lebih berubah-ubah, dari 16% pada 2017 sampai 29% pada 2018.

![Waktu sampai batas pertama tersentuh](gambar/d3_waktu_barrier.png)
*Gambar 5. Candle ke berapa sesudah keputusan batas pertama tersentuh, pada data pengembangan.*

Hasil sebuah event cepat ditentukan. Hampir seperempat event (24,4%) sudah menyentuh batas pada candle pertama sesudah keputusan, dan 40% dalam dua candle. Pada candle-candle awal yang tersentuh sebagian besar stop (379 dari 450 event pada candle pertama); makin lama harga bertahan, makin seimbang peluang kedua batas.

Satu pemeriksaan sederhana menunjukkan label ini tidak menyimpan keuntungan bawaan. Bila posisi reversal selalu diambil pada setiap event, rata-rata hasilnya pada 2016–2023 adalah +0,001R per event, praktis nol. Pada 2024 angkanya +0,08R, tahun yang kebetulan menguntungkan posisi reversal.

## 8. Pembagian data

![Pembagian data menurut waktu](gambar/alur_pembagian_data.svg)
*Gambar 6. Pembagian data menurut tanggal sesi.*

Data dibagi menurut waktu, bukan secara acak, karena model nantinya dipakai untuk masa depan. Tiap bagian punya satu peran: data pengembangan untuk membangun dan memilih model, data kalibrasi hanya untuk menyesuaikan peluang model, dan data uji untuk satu kali pengujian akhir.

Data uji diperlakukan secara khusus. Sesudah dipisahkan, data ini disimpan di tempat tersendiri dalam keadaan hanya-baca, dan seluruh kode pemodelan menolak membacanya. Label untuk data uji juga belum dihitung. Dengan cara ini hasil pengujian akhir tidak dapat memengaruhi keputusan apa pun selama pengembangan.

Tidak ada event yang jendela labelnya melewati batas antarbagian atau pergantian tahun, sehingga tidak ada informasi yang bocor dari satu bagian ke bagian berikutnya.

## 9. Pemeriksaan kualitas

**Tabel 5.** Pemeriksaan pada data yang diserahkan ke pemodelan.

| Pemeriksaan | Hasil |
|---|---|
| Waktu candle ganda atau harga tidak konsisten | 0 |
| Nilai ATR kosong pada candle atau event | 0 |
| Event dengan candle hilang yang masih tersisa | 0 |
| Jendela label melewati batas bagian data atau pergantian tahun | 0 |
| Baris sesudah 31 Desember 2024 pada data untuk pemodelan | 0 |
| Proses diulang dari data mentah | Hasil identik dengan acuan pada 19 dari 19 pemeriksaan |

Seluruh proses bersifat deterministik: dijalankan ulang dari data mentah yang sama, hasilnya sama persis.

## 10. Temuan utama

1. **Sekitar separuh level tidak tersentuh sama sekali.** PDH tersentuh pada 49% sesi dan PDL pada 43% sesi. Sentuhan PDH/PDL bukan kejadian harian yang pasti.
2. **PDH lebih sering tersentuh daripada PDL** (1.345 dibandingkan dengan 1.179 event). Ini sejalan dengan harga emas yang naik sepanjang periode penelitian.
3. **Menembus jauh lebih sering daripada berbalik.** Continuation 56,6% dan Reversal 22,5%, dan urutan ini sama di setiap tahun. Keyakinan bahwa PDH/PDL adalah tempat harga berbalik tidak didukung oleh frekuensinya.
4. **Hasil ditentukan dengan cepat.** Sebanyak 40% event selesai dalam dua candle, sebagian besar dengan stop tersentuh.
5. **Waktu sentuhan mengelompok** di awal sesi dan saat pasar New York dibuka. Ini menjadi petunjuk bahwa waktu sentuhan layak dijadikan fitur model, dan memang menjadi fitur yang paling banyak dipakai model Gradient Boosting.
6. **Tanpa seleksi, hasilnya nol.** Selalu mengambil posisi reversal memberi rata-rata hampir 0R pada 2016–2023. Bila ada keuntungan, ia harus datang dari kemampuan memilih event, dan itulah yang diuji pada tahap pemodelan.

## 11. Keterbatasan

- **Jumlah event terbatas.** Dengan 1.841 event pengembangan, model yang dapat dilatih dengan andal adalah model sederhana.
- **Volume adalah tick volume** dari satu penyedia data, bukan volume transaksi pasar yang sebenarnya.
- **Urutan di dalam candle tidak diketahui.** Dengan data 1 jam, 14 event yang menyentuh target dan stop dalam candle yang sama harus diputuskan dengan aturan.
- **Tahun 2024 lebih bergejolak.** Harga dan rentang gerak emas naik tajam (ATR median 3,50 pada 2016–2023 menjadi 5,83 pada 2024). Karena semua jarak diukur dalam ATR, perbedaan skala ini tidak langsung terbawa ke label, tetapi perilaku pasar pada 2024 belum tentu sama dengan tahun-tahun sebelumnya.
- **Hasil dalam R belum memperhitungkan biaya transaksi.**
