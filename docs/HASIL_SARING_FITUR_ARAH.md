# Hasil Penyaringan Calon Fitur Arah (EKSPLORATIF)

Rencana: [RENCANA_SARING_FITUR_ARAH.md](RENCANA_SARING_FITUR_ARAH.md). Register lengkap ada di
rencana Bagian 7. Semua angka dari data dev 2016–2023, label 2/1/8, Reversal vs Continuation
(1.456 event). Data uji tidak dibaca.

## Grup AB — angka bulat (30 November 2026)

**Pelaksanaan:**
- Definisi dikunci di `70ad613`. Kode ada di `src/model/fitur_arah_baru/ab.py`, dengan 5 tes unit
  (kelipatan, contoh PDH, tembus angka bulat, cermin PDH/PDL, entry = close).
- Uji pemotongan di 4 titik (2.068 event): 0 beda.
- Penyaring dijalankan dengan cek banyak-uji, 300 pengacakan. Keluaran:
  [saring_fitur_arah/ab/laporan_saring.md](saring_fitur_arah/ab/laporan_saring.md).

| Kolom | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|
| AB1 jarak ke $50 di arah tembus | 0,525 [0,492; 0,554] | 7% | 6/8 | −0,17 | 0,483 | tidak |
| AB2 jarak ke $50 di arah balik | 0,475 [0,440; 0,512] | 8% | 6/8 | −0,18 | 0,503 | tidak |
| AB3 jarak ke $100 di arah tembus | 0,528 [0,498; 0,558] | 8% | 6/8 | −0,16 | 0,363 | tidak |
| AB4 jarak ke $10 di arah tembus | 0,519 [0,486; 0,554] | 7% | 7/8 | −0,12 | 0,747 | tidak |
| AB5 close sentuhan melewati $10 | 0,495 [0,470; 0,521] | 1% | 4/8 | +0,54 | 1,000 | tidak |
| AB6 posisi dalam kisi $10 | 0,481 [0,448; 0,512] | 5% | 5/8 | −0,07 | 0,760 | tidak |

p95 maksimum |AUC − 0,5| dari label acak untuk 6 kolom: 0,042. Penyimpangan terbesar yang teramati 0,028 (AB3).

**Bacaan:**

1. **Tidak ada calon AB yang lolos.** IK AUC semua kolom memuat 0,5. Selisih antar kuintil
   1–8% (syarat 10%). p banyak-uji 0,36–1,00.
2. **Arah efeknya berlawanan dengan dugaan Osler**, walaupun lemah:
   - AB1 dan AB3: makin **jauh** angka bulat di depan level, sedikit **lebih banyak** Reversal.
     Dugaannya justru angka bulat yang dekat di depan memicu reversal.
   - AB2: angka bulat yang baru dilewati tidak diikuti lebih banyak Continuation.

   Karena semuanya di dalam derau, ini dibaca sebagai "tidak ada efek", bukan "efek terbalik".
3. **AB5 hampir duplikat c1** (body candle sentuhan, korelasi +0,54). Candle yang menembus angka
   bulat biasanya candle dengan body besar.
4. Kemungkinan penyebab:
   - Penumpukan order di angka bulat yang dilaporkan Osler berasal dari FX antarbank 1999–2000.
     Pola itu mungkin tidak ada, atau sudah habis diperdagangkan, di XAUUSD 2016–2023.
   - Fitur ini mungkin terlalu kasar untuk H1. Kisi $10 hanya 1–3 ATR H1, jadi efek di sekitar angka
     bulat (beberapa dolar) mungkin terjadi di dalam satu candle.

**Status grup:** selesai, tidak ada calon untuk ablation. Lanjut ke grup LK (likuiditas di luar
level).

## Grup LK — likuiditas di luar level (30 November 2026)

**Pelaksanaan:**
- Definisi dikunci di `70ad613`, dan klarifikasi pelaksanaan (acuan jarak, arti "belum dilewati")
  di `2a2930f`, keduanya sebelum dihitung.
- Kode ada di `src/model/fitur_arah_baru/lk.py`. Semua perhitungan memakai harga yang dicerminkan
  dengan d, jadi logika PDH dan PDL sama.
- 4 tes unit (cermin PDH/PDL, pemotongan, nilai wajar, level lama yang sudah dilewati).
- Uji pemotongan di 4 titik (2.068 event): 0 beda.
- Keluaran penyaring: [saring_fitur_arah/lk/laporan_saring.md](saring_fitur_arah/lk/laporan_saring.md).

| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|---|
| LK1 jarak ke high/low minggu lalu | 61% | 0,506 [0,469; 0,545] | 6% | 5/8 | −0,64 | 1,000 | tidak |
| **LK2 jarak ke high/low harian D-2..D-10 yang belum diambil** | 74% | **0,551 [0,516; 0,586]** | **14%** | 6/8 | −0,21 | **0,043** | **ya** |
| LK3 equal highs/lows | 100% | 0,513 [0,494; 0,532] | 0%* | 5/8 | −0,08 | 0,930 | tidak |
| LK4 jumlah likuiditas ≤ 1 ATR di arah tembus | 100% | 0,458 [0,440; 0,477] | 0%* | 8/8 | −0,18 | 0,140 | tidak |
| LK5 jarak ke likuiditas di arah balik | 100% | 0,483 [0,451; 0,513] | 7% | 4/8 | +0,37 | 0,850 | tidak |
| LK6 high/low Asia sudah diambil | 53% | 0,498 [0,461; 0,535] | 0%* | 4/8 | +0,36 | 1,000 | tidak |

\* Kolom biner atau cacah: nilai yang sama menyatukan kuintil, jadi kriteria kuintil tidak bermakna
(lihat catatan register).

**Bacaan penyaring:**
- **LK2 lolos penyaring dan cek banyak-uji**, dan arahnya sesuai dugaan. Kalau ada high/low harian
  lama yang belum diambil dekat di depan level, porsi Reversal turun ke 20% di kuintil terdekat.
  Masalahnya, LK2 berkorelasi **+0,85 dengan MS5**, jadi pada dasarnya sinyal yang sama: likuiditas
  dekat di depan level membuat harga cenderung lanjut.
- **LK4** juga sesuai dugaan: makin banyak likuiditas dalam 1 ATR di depan level, makin sedikit
  Reversal. Arahnya konsisten 8/8 tahun, tetapi p banyak-uji 0,14, jadi belum di atas derau.

### Ablation A vs A+LK2 (adendum Bagian 8, dikunci di `c6e478e`)

| Tahun | A | A+LK2 | Selisih |
|---|---|---|---|
| 2019 | 0,8933 | 0,8954 | +0,0021 |
| 2020 | 0,9657 | 0,9678 | +0,0021 |
| 2021 | 0,9051 | 0,9073 | +0,0022 |
| 2022 | 0,9122 | 0,9097 | −0,0025 |
| 2023 | 0,9188 | 0,9183 | −0,0006 |
| **Gabungan** | **0,9189** | **0,9195** | **+0,0006** |

Kedua himpunan memilih `d2_n100_m50`. Model A mereproduksi 0,9189.

| | AUC arah OOF | AUC Netral OOF | Log loss 2024 | AUC arah 2024 | AUC Netral 2024 |
|---|---|---|---|---|---|
| A | 0,528 | 0,746 | 0,9390 | 0,592 | 0,735 |
| A+LK2 | 0,529 | 0,744 | 0,9433 | 0,579 | 0,739 |

Selisih log loss 2024 A+LK2 − A: +0,0043 [−0,0068; +0,0159].

**Putusan menurut aturan:** LK2 **tidak membantu** (lebih baik di 2 dari 5 lipatan), dan AUC arah
2024 turun. **Tidak ada sinyal arah.** Dugaan sebelum dijalankan sesuai.

**Kenapa lolos penyaring tetapi tidak membantu model?**
- AUC univariat 0,551 hanya dihitung pada 74% event yang terisi. Di model, efeknya sebagian sudah
  tertangkap fitur rentang dan volatilitas (f02, f06, c2). Likuiditas dekat di depan level lebih
  sering muncul di pasar yang rentangnya sempit.
- AUC arah OOF model hanya naik 0,001.
- Penyaring adalah syarat perlu, bukan syarat cukup. Contoh yang sama sudah terjadi pada MS5.

**Status grup:** selesai; tidak ada sinyal arah. Lanjut ke grup VO (volume pada sentuhan).

## Grup VO — volume pada sentuhan (30 November 2026)

**Pelaksanaan:**
- Definisi dikunci di `70ad613`, klarifikasi pelaksanaan di `dfc494e`.
- Sebelum VO dihitung, penyaring diubah: kolom diskret sekarang dibandingkan per nilai, bukan per
  kuintil. VO tidak punya kolom diskret, jadi perubahan ini tidak memengaruhi VO.
- Kode ada di `src/model/fitur_arah_baru/vo.py`, dengan 4 tes unit (volume konstan = 0, cermin
  PDH/PDL, pemotongan, acuan kurang = kosong).
- Uji pemotongan di 4 titik: 0 beda.
- Keluaran penyaring: [saring_fitur_arah/vo/laporan_saring.md](saring_fitur_arah/vo/laporan_saring.md).

**Catatan data penting:** tick volume dari broker ini hampir rata di semua jam. Median per jam
sekitar 280–370, baik di sesi Asia (03.00 NY) maupun New York (09.00 NY), dengan CV 0,07–0,24.
Volume transaksi emas yang sebenarnya jauh lebih besar di sesi London/New York. Artinya tick volume
di data ini lebih mencerminkan frekuensi kutipan broker, dan volume relatif hampir tidak
bervariasi: p10–p90 ln-rasio hanya −0,15 s.d. +0,15. Mekanisme volume (Campbell–Grossman–Wang)
tidak bisa diuji dengan benar memakai data ini.

| Kolom | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|
| VO1 volume relatif candle sentuhan | 0,517 [0,486; 0,547] | 7% | 5/8 | +0,14 | 0,700 | tidak |
| VO2 tren volume menjelang level | 0,490 [0,456; 0,523] | 7% | 6/8 | +0,05 | 0,943 | tidak |
| VO3 volume × arah candle | 0,508 [0,476; 0,540] | 7% | 4/8 | +0,06 | 0,973 | tidak |
| **VO4 volume kumulatif hari relatif** | **0,543 [0,511; 0,575]** | **11%** | 7/8 | +0,08 | **0,043** | **ya** |

### Ablation A vs A+VO4 (adendum Bagian 9, dikunci di `f90a81e`)

| Tahun | A | A+VO4 | Selisih |
|---|---|---|---|
| 2019 | 0,8933 | 0,9030 | +0,0096 |
| 2020 | 0,9657 | 0,9573 | −0,0084 |
| 2021 | 0,9051 | 0,9060 | +0,0009 |
| 2022 | 0,9122 | 0,9230 | +0,0108 |
| 2023 | 0,9188 | 0,9166 | −0,0022 |
| **Gabungan** | **0,9189** | **0,9211** | **+0,0022** |

| | AUC arah OOF | AUC Netral OOF | Log loss 2024 | AUC arah 2024 | AUC Netral 2024 |
|---|---|---|---|---|---|
| A | 0,528 | 0,746 | 0,9390 | 0,592 | 0,735 |
| A+VO4 | 0,531 | 0,742 | 0,9522 | 0,515 | 0,732 |

Selisih log loss 2024 A+VO4 − A: **+0,0133 [+0,0023; +0,0250]**. Ini memburuk secara nyata.

**Putusan menurut aturan:** VO4 **tidak membantu** (2 dari 5 lipatan). Di 2024 model malah lebih buruk
dengan IK di atas 0, dan AUC arah turun dari 0,592 ke 0,515. **Tidak ada sinyal arah.** Selisih per
lipatan berganti tanda besar-besaran (−0,008 s.d. +0,011), jadi pola VO4 tidak stabil antar tahun.

**Status grup:** selesai; tidak ada sinyal arah. Grup data-tersedia (AB, LK, VO) sudah semuanya
diuji. Grup berikutnya (AP antarpasar, MT M5) butuh ekspor data dari MetaTrader. WF (fixing London)
adalah grup data-tersedia berprioritas rendah.

## Grup AP — konfirmasi antarpasar dengan perak (30 November 2026)

**Data:** `XAGUSD_H1.csv` (2011–2026, SHA-256 `d6026ab2…`). Zona waktu diperiksa: UTC. Korelasi
return per jam dengan XAUUSD 0,75 di UTC+0 dan ≈ 0 di offset lain. Hanya 0–27 jam XAUUSD per tahun
tanpa pasangan perak. AP3 dan AP5 (EURUSD) ditunda.

**Pelaksanaan:**
- Klarifikasi `526df17` di-commit sebelum dihitung.
- Kode ada di `src/model/fitur_arah_baru/ap.py`, dengan 3 tes (cermin emas+perak, pemotongan, bar
  perak hilang = kosong).
- Uji pemotongan: 0 beda.
- Terisi di 1.840 dari 1.841 event.

| Kolom | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|
| AP1 perak sudah menembus level hariannya | 0,475 [0,449; 0,502] | 4% | 6/8 | +0,22 | 0,290 | tidak |
| AP2 jarak close perak ke level hariannya | 0,464 [0,432; 0,495] | 6% | 7/8 | +0,36 | 0,043 | tidak |
| AP4 kekuatan emas relatif terhadap perak | 0,511 [0,482; 0,544] | 5% | 4/8 | +0,21 | 0,830 | tidak |

**Bacaan:**
- **AP1 dan AP2 searah dengan dugaan SMT.** Kalau perak ikut menembus atau berada jauh di luar levelnya,
  reversal emas sedikit lebih jarang. AP2 konsisten di 7 dari 8 tahun, IK-nya tidak memuat 0,5, dan
  p banyak-uji 0,043.
- Tetapi efeknya kecil: porsi Reversal hanya bergeser 6 poin persen antar kuintil (syarat 10%).
  Jadi AP2 **tidak lolos** penyaring dan tidak diuji ablation.
- Ini satu-satunya grup yang arah efeknya cocok dengan mekanisme yang diduga, walaupun ukurannya
  terlalu kecil untuk keputusan transaksi.

## Grup MT — reaksi M5 di jam sentuhan (30 November 2026)

**Data:** `XAUUSD_M5_HISTDATA_2009_2026.csv` (SHA-256 `9f1962a9…`). Zona waktu diperiksa: UTC.
Diagregasi ke H1, close-nya identik dengan `XAUUSD_H1.csv` di 93–95% jam sejak 2019. Di 2016–2018
feed-nya sedikit berbeda (median selisih $0,03–0,05). 99,6–100% jam punya 12 bar M5.

**Pelaksanaan:**
- Kode ada di `src/model/fitur_arah_baru/mt.py`, dengan 4 tes (nilai contoh, tidak membaca bar M5
  sesudah jam sentuhan, tidak tersentuh = kosong, cermin).
- Uji pemotongan: 0 beda.
- Terisi di 1.779 dari 1.841 event. Sisanya tidak menyentuh level di feed M5, kebanyakan di 2016–2018.

| Kolom | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|
| MT1 menit close M5 di luar level | 0,535 [0,501; 0,565] | 9% | 8/8 | +0,58 | 0,140 | tidak |
| MT2 kecepatan datang (15 menit) | 0,489 [0,455; 0,525] | 7% | 5/8 | +0,25 | 0,930 | tidak |
| MT3 sweep lalu kembali ke dalam (M5) | 0,512 [0,484; 0,542] | 2% | 6/8 | +0,32 | 0,913 | tidak |
| MT4 close M5 terakhir (kontrol) | 0,507 [0,475; 0,541] | 7% | 3/8 | +0,99 | 0,980 | tidak |
| MT5 menit penembusan pertama | 0,481 [0,449; 0,514] | 4% | 5/8 | −0,33 | 0,637 | tidak |

**Bacaan:**
- Tidak ada yang lolos.
- **MT3 (sweep lalu kembali ke dalam dalam satu jam) tidak berhubungan dengan reversal.** Porsi
  Reversal hampir sama dengan atau tanpa pola itu.
- **MT1 malah berlawanan dengan dugaan:** makin lama di luar level, sedikit **lebih** sering berbalik.
  Efeknya lemah, dan MT1 berkorelasi +0,58 dengan fitur penolakan di blok A.
- **MT4 berkorelasi +0,99 dengan f09** (posisi close H1). Ini kontrol, dan menunjukkan pemasangan M5
  dengan H1 benar.

## Grup WF — waktu fixing London (30 November 2026)

**Pelaksanaan:**
- Klarifikasi `1de5146` (konversi zona waktu London ke New York, termasuk pekan DST yang tidak sama)
  di-commit sebelum dihitung.
- Kode ada di `src/model/fitur_arah_baru/wf.py`, dengan 2 tes (konversi DST, nilai WF1/WF2).
- Uji pemotongan: 0 beda.

| Kolom | Terisi | AUC arah [IK 95%] | Selisih per nilai/kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|---|
| WF1 candle sentuhan memuat waktu fixing | 100% (125 event bernilai 1) | 0,489 [0,476; 0,503] | 8% | 7/8 | +0,26 | 0,613 | tidak |
| WF2 jam ke fixing berikutnya | 46% | 0,483 [0,441; 0,526] | 9% | 6/8 | −0,68 (f08) | 0,423 | tidak |

**Bacaan:** tidak ada yang lolos. WF2 pada dasarnya mengukur waktu dalam sesi, yang sudah ada di f08
(korelasi −0,68). Sentuhan yang terjadi tepat di jam fixing hanya 125 event (7%).

## Rekap akhir seluruh grup

| Grup | Calon diuji | Lolos penyaring | Membantu di ablation |
|---|---|---|---|
| AB angka bulat | 6 | 0 | – |
| LK likuiditas di luar level | 6 | 1 (LK2) | 0 |
| VO volume (tick volume broker) | 4 | 1 (VO4) | 0 |
| AP konfirmasi perak | 3 | 0 | – |
| MT reaksi M5 | 5 | 0 | – |
| WF fixing London | 2 | 0 | – |
| **Total** | **26** | **2** | **0** |

AP3 dan AP5 (EURUSD) tidak dikerjakan atas keputusan peneliti.

**Kesimpulan:**
- Dari 26 calon fitur arah yang dikunci sebelum dihitung, hanya 2 yang lolos penyaring. Keduanya
  tidak membantu model di ablation walk-forward, dan AUC arah 2024 malah turun.
- Calon dengan arah efek yang paling cocok dengan mekanismenya ada dua, tetapi efeknya terlalu kecil
  (sekitar 6–8 poin persen antar kuintil):
  - konfirmasi perak (AP2);
  - likuiditas di depan level (LK2, LK4).
- Temuan ini memperkuat diagnosis sebelumnya. Dengan informasi yang tersedia (OHLC H1, tick volume
  broker, perak H1, emas M5), arah sesudah sentuhan pertama PDH/PDL tidak dapat diprediksi dengan
  kekuatan yang berguna.

## Model A + LK2 + VO4 (adendum Bagian 10, PASCA-HOC, dikunci di `17bd3a9`)

Kedua calon yang lolos penyaring dipakai bersama. Aturannya sama dengan ablation per calon. Ablation
LK2 sendiri diulang lebih dulu dan menghasilkan angka yang sama (0,9195; 2/5).

| Tahun | A | A+LK2+VO4 | Selisih |
|---|---|---|---|
| 2019 | 0,8933 | 0,9073 | +0,0140 |
| 2020 | 0,9657 | 0,9522 | −0,0135 |
| 2021 | 0,9051 | 0,9073 | +0,0022 |
| 2022 | 0,9122 | 0,9224 | +0,0102 |
| 2023 | 0,9188 | 0,9144 | −0,0044 |
| **Gabungan** | **0,9189** | **0,9206** | **+0,0017** |

Kedua himpunan memilih `d2_n100_m50`.

| | AUC arah OOF | AUC Netral OOF | Log loss 2024 | AUC arah 2024 | AUC Netral 2024 |
|---|---|---|---|---|---|
| A | 0,528 | 0,746 | 0,9390 | 0,592 | 0,735 |
| A+LK2+VO4 | 0,533 | 0,744 | 0,9509 | 0,525 | 0,741 |

Selisih log loss 2024: +0,0119 [−0,0018; +0,0273].

**Putusan menurut aturan:** **tidak membantu** (lebih baik di 2 dari 5 lipatan). Log loss 2024 lebih
buruk, dan AUC arah 2024 turun dari 0,592 ke 0,525. **Tidak ada sinyal arah.** Dugaan sesuai.

- Kedua calon tidak saling melengkapi.
- Pola per lipatan hampir sama dengan VO4 sendiri: tandanya berganti besar-besaran (2019 +0,014,
  2020 −0,014), jadi VO4 mendominasi dan tidak stabil antar tahun.
- AUC arah OOF yang naik tipis (0,528 → 0,533) tidak bertahan di 2024.

## Penyaringan ulang 26 calon dengan label 2/1/12 (adendum Bagian 11, PASCA-HOC, dikunci di `2b82c11`)

Nilai fitur sama persis dengan penyaringan 2/1/8 (hash berkas cocok dengan adendum). Yang berubah
hanya label: 2/1/12, dev 2016–2023, 1.751 event (1.559 Reversal/Continuation). Cek banyak-uji max-T
atas ke-26 kolom sekaligus: p95 maksimum |AUC − 0,5| dari label acak = 0,055. Laporan dan gambar:
`docs/saring_fitur_arah/ulang_2_1_12/`.

| Calon | AUC arah 2/1/8 | AUC arah 2/1/12 [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | 3 kriteria | p banyak-uji (26 kolom) | Layak ablation |
|---|---|---|---|---|---|---|---|---|
| AB1_jarak_b50_terus | 0,525 | 0,529 [0,498; 0,559] | 9% | 6/8 | -0,16 | tidak | 0,817 | tidak |
| AB2_jarak_b50_balik | 0,475 | 0,472 [0,439; 0,507] | 8% | 6/8 | -0,18 | tidak | 0,870 | tidak |
| AB3_jarak_b100_terus | 0,528 | 0,529 [0,500; 0,559] | 8% | 6/8 | -0,16 | tidak | 0,787 | tidak |
| AB4_jarak_b10_terus | 0,519 | 0,522 [0,492; 0,553] | 9% | 6/8 | -0,12 | tidak | 0,980 | tidak |
| AB5_lewat_bulat_sentuh | 0,495 | 0,495 [0,473; 0,518] | 1% | 4/8 | +0,53 | tidak | 1,000 | tidak |
| AB6_posisi_kisi10 | 0,481 | 0,476 [0,445; 0,507] | 6% | 6/8 | -0,07 | tidak | 0,967 | tidak |
| LK1_jarak_pw_terus | 0,506 | 0,502 [0,464; 0,542] | 7% | 4/8 | -0,66 | tidak | 1,000 | tidak |
| LK2_jarak_pd_lama_terus | 0,551 | 0,544 [0,507; 0,578] | 12% | 6/8 | -0,21 | **ya** | 0,203 | tidak |
| LK3_equal_level | 0,513 | 0,511 [0,495; 0,529] | 5% | 6/8 | -0,07 | tidak | 1,000 | tidak |
| LK4_klaster_terus | 0,458 | 0,463 [0,445; 0,479] | 13% | 8/8 | -0,18 | **ya** | 0,427 | tidak |
| LK5_jarak_likuiditas_balik | 0,483 | 0,476 [0,448; 0,504] | 7% | 4/8 | +0,37 | tidak | 0,967 | tidak |
| LK6_asia_diambil | 0,498 | 0,484 [0,445; 0,520] | 3% | 5/8 | +0,36 | tidak | 1,000 | tidak |
| VO1_vol_relatif_sentuh | 0,517 | 0,508 [0,477; 0,536] | 5% | 3/8 | +0,14 | tidak | 1,000 | tidak |
| VO2_tren_vol_pendekatan | 0,490 | 0,476 [0,446; 0,506] | 8% | 6/8 | +0,05 | tidak | 0,957 | tidak |
| VO3_vol_searah | 0,508 | 0,508 [0,477; 0,539] | 5% | 5/8 | +0,07 | tidak | 1,000 | tidak |
| VO4_vol_hari_relatif | 0,543 | 0,532 [0,502; 0,561] | 6% | 5/8 | +0,08 | tidak | 0,667 | tidak |
| AP1_perak_tembus | 0,475 | 0,483 [0,458; 0,510] | 3% | 7/8 | +0,21 | tidak | 1,000 | tidak |
| AP2_perak_jarak | 0,464 | 0,475 [0,446; 0,506] | 7% | 7/8 | +0,35 | tidak | 0,957 | tidak |
| AP4_ret_relatif_perak | 0,511 | 0,507 [0,476; 0,537] | 7% | 4/8 | +0,21 | tidak | 1,000 | tidak |
| MT1_menit_di_luar | 0,535 | 0,516 [0,485; 0,545] | 7% | 5/8 | +0,60 | tidak | 1,000 | tidak |
| MT2_kecepatan_datang | 0,489 | 0,490 [0,459; 0,523] | 7% | 4/8 | +0,26 | tidak | 1,000 | tidak |
| MT3_sweep_reclaim_m5 | 0,512 | 0,503 [0,475; 0,530] | 1% | 4/8 | +0,32 | tidak | 1,000 | tidak |
| MT4_close_m5_akhir | 0,507 | 0,499 [0,469; 0,527] | 6% | 4/8 | +0,99 | tidak | 1,000 | tidak |
| MT5_posisi_menit_sentuh | 0,481 | 0,490 [0,459; 0,521] | 2% | 4/8 | -0,34 | tidak | 1,000 | tidak |
| WF1_jam_fix | 0,489 | 0,488 [0,476; 0,501] | 9% | 7/8 | +0,28 | tidak | 1,000 | tidak |
| WF2_jam_ke_fix | 0,483 | 0,492 [0,447; 0,538] | 7% | 5/8 | -0,70 | tidak | 1,000 | tidak |

**Hasil menurut aturan:** **tidak ada calon yang layak ablation**, jadi ablation tidak dijalankan.

- Dua calon lolos ketiga kriteria penyaring: **LK2** (jarak ke PD lama, AUC 0,544) dan **LK4**
  (klaster likuiditas, AUC 0,463). Keduanya gugur di cek banyak-uji 26 kolom: p 0,203 dan 0,427.
  Besar efeknya (|AUC − 0,5| 0,044 dan 0,037) masih di bawah yang bisa muncul dari label acak
  saat 26 kolom dicoba sekaligus (0,055).
- **VO4**, yang lolos penyaring di 2/1/8, kini gugur: AUC turun ke 0,532, selisih kuintil 6%, dan
  searah hanya 5 dari 8 tahun.
- AUC arah setiap calon hampir sama di kedua label (beda terbesar 0,019, MT1). Mengganti label tidak
  memunculkan sinyal arah baru dari calon yang sama.

**Dugaan sesuai:** 0–2 calon lolos penyaring (2 lolos kriteria, 0 lolos max-T), tidak ada yang sampai
ablation, dan semua |AUC arah − 0,5| < 0,05.

**Kesimpulan:** temuan 2/1/8 berlaku juga di 2/1/12. Ke-26 calon dari OHLC H1, tick volume broker,
perak H1, emas M5, dan jam fixing London tidak membawa informasi arah yang cukup kuat.
