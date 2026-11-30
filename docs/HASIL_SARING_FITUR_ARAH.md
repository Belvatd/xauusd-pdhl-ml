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
