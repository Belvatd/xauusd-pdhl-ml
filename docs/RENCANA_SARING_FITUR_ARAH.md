# Rencana Eksplorasi: Penyaringan Calon Fitur Penentu Arah (Reversal vs Continuation)

**Status:** draf rencana, 30 November 2026. Definisi fitur di Bagian 4 dikunci per grup **sebelum**
grup itu dihitung. Hasil, termasuk calon yang gagal, dicatat di register (Bagian 7).

**Sifat:** eksploratif, pasca-hoc, hanya Gradient Boosting untuk tahap ablation. Rencana ini tidak
mengubah ketetapan penelitian maupun putusan RQ1/RQ2 yang disegel.

## 1. Latar dan tujuan

Diagnosis sebelumnya menunjukkan fitur yang sudah diuji tidak memuat informasi arah. Fitur itu
meliputi fitur tesis, a1–a7, FVG, market structure, transformasi pasangan fitur, dan riwayat hasil
event. Buktinya:

- AUC arah validasi 0,48–0,53 untuk model linier sampai sangat fleksibel, setara label acak
  ([diagnosis_kapasitas/README.md](diagnosis_kapasitas/README.md)).
- Netral terbaca (0,67–0,74), jadi masalahnya bukan pada cara pengujian.

Tujuan rencana ini adalah mencari calon fitur dari **jenis informasi yang belum diuji**, lalu menyaring
setiap calon dengan cepat. Tiap jenis informasi punya mekanisme yang ditulis lebih dulu:

- angka bulat;
- likuiditas di luar level;
- volume pada sentuhan;
- konfirmasi antarpasar;
- reaksi di timeframe kecil.

Calon yang lolos penyaring baru masuk ke rencana yang dikunci dan diuji dengan ablation.

## 2. Data, label, dan batas

| Hal | Isi |
|---|---|
| Event | Sentuhan pertama PDH/PDL per sesi, run `runs/tesis/` (dev 2016–2023, 1.841 event) |
| Label | 2/1/8; penyaring memakai Reversal vs Continuation (Netral dikeluarkan) |
| Data penyaring | **Dev saja** (`session_date` ≤ 2023-12-31). Kalibrasi 2024 hanya dipakai di tahap 5. Data uji tidak dibaca |
| Titik keputusan | Close candle sentuhan (k = 0). Semua fitur hanya boleh memakai data sampai titik itu |
| Arah | d = +1 (PDH) / −1 (PDL). Semua fitur dinyatakan relatif terhadap d: positif = searah tembusan |
| Satuan jarak | ATR14 H1 pada bar keputusan, kecuali disebut lain |

## 3. Alur kerja per grup

| Tahap | Isi | Keluaran |
|---|---|---|
| 1. Kunci definisi | Definisi dan mekanisme grup ditulis di Bagian 4, lalu di-commit sebelum dihitung | commit rencana |
| 2. Hitung fitur | Kode point-in-time di `src/model/fitur_arah_baru/`, dengan uji pemotongan wajib 0 beda | `runs/tesis/model/fitur_arah_baru/<grup>_dev.csv` (`event_id` + kolom) |
| 3. Saring | `python -m model.penyaring_fitur --kandidat <grup>_dev.csv --keluar ...` | `laporan_saring.md` + gambar per kolom |
| 4. Cek banyak-uji | \|AUC − 0,5\| terbesar dalam grup dibandingkan dengan distribusi maksimum dari label acak (300 pengacakan, jumlah kandidat sama). Calon dianggap di atas derau bila p < 0,05. Opsi ini belum ada di `penyaring_fitur.py` dan ditambahkan sebelum grup pertama disaring | baris di register |
| 5. Ablation | Calon yang lolos tahap 3 dan 4 dikunci di adendum, lalu A vs A+calon diuji walk-forward 2019–2023. Membantu bila log loss OOF lebih kecil di ≥ 3 dari 5 lipatan. Lalu cek di kalibrasi 2024 (dilatih di seluruh dev, tanpa τ) | hasil di `HASIL_SARING_FITUR_ARAH.md` |
| 6. Data uji | **Tidak** termasuk rencana ini. Hanya atas keputusan peneliti, lewat adendum tersendiri | – |

Kriteria penyaring (otomatis, dari `penyaring_fitur.py`):

- **Memisahkan:** IK 95% AUC arah tidak memuat 0,5, dan selisih porsi Reversal antar kuintil ujung
  ≥ 10 poin persen.
- **Konsisten:** AUC arah searah di ≥ 6 dari 8 tahun dev.
- **Bukan duplikat:** \|korelasi\| dengan kolom blok A < 0,5.

**Sinyal arah dianggap ditemukan** hanya bila sebuah calon lolos tahap 3, 4, dan 5, **dan** AUC arah
2024 model A+calon lebih tinggi daripada model A.

## 4. Calon fitur

Setiap fitur nilainya relatif terhadap d. Kolom boleh kosong bila tidak terdefinisi; penyaring
mengabaikan event kosong. Jumlah calon per grup dicatat untuk tahap 4.

### Grup AB — angka bulat (data tersedia)

**Mekanisme:** Osler (2003) menemukan dua pola penumpukan order:

- Order take-profit menumpuk **di** angka bulat, sehingga harga cenderung berbalik saat mencapainya.
- Order stop-loss menumpuk **sedikit di luar** angka bulat, sehingga harga cenderung melaju setelah
  menembusnya.

Dugaannya, letak PDH/PDL terhadap angka bulat menggeser peluang Reversal.

Kisi angka bulat: kelipatan $10, $50, dan $100 dalam USD.

| Kode | Definisi | Dugaan arah |
|---|---|---|
| AB1_jarak_b50_terus | Jarak (ATR) dari level ke kelipatan $50 terdekat di arah tembus | Dekat (< 1 ATR) → take-profit di depan → lebih banyak Reversal |
| AB2_jarak_b50_balik | Jarak (ATR) dari level ke kelipatan $50 terdekat di arah balik (sisi dalam) | Dekat → angka bulat baru saja dilewati → stop terpicu → Continuation |
| AB3_jarak_b100_terus | Seperti AB1 untuk kelipatan $100 | Seperti AB1 |
| AB4_jarak_b10_terus | Seperti AB1 untuk kelipatan $10 | Seperti AB1 (lemah) |
| AB5_lewat_bulat_sentuh | 1 bila close candle sentuhan melewati kelipatan $10 yang belum dilewati saat candle itu dibuka | 1 → stop terpicu → Continuation |
| AB6_posisi_kisi10 | Posisi level dalam kisi $10, dicerminkan dengan d: 0 = tepat di angka bulat, mendekati 1 = tepat sebelum angka bulat berikutnya di arah tembus | Eksploratif |

### Grup LK — likuiditas di luar level (data tersedia)

**Mekanisme:** MS5 (jarak ke swing H1 yang belum diambil di arah tembus) adalah satu-satunya fitur
lama yang lolos penyaring. Kalau ada likuiditas dekat di luar level, harga cenderung lanjut untuk
mengambilnya. Grup ini memperluas ide itu ke level yang lebih banyak diamati pelaku pasar.

| Kode | Definisi | Dugaan arah |
|---|---|---|
| LK1_jarak_pw_terus | Jarak (ATR) ke high (PDH) / low (PDL) **minggu lalu** di arah tembus. Kosong bila sudah dilewati sebelum keputusan | Dekat → Continuation |
| LK2_jarak_pd_lama_terus | Jarak ke high/low harian D-2 s.d. D-10 terdekat di arah tembus yang belum dilewati sampai keputusan | Dekat → Continuation |
| LK3_equal_level | 1 bila ada high (low) harian lain dalam D-2 s.d. D-10 yang berjarak ≤ 0,1 ATR dari level (equal highs/lows) | 1 → likuiditas menumpuk di level → Continuation saat ditembus |
| LK4_klaster_terus | Jumlah level likuiditas yang belum diambil (swing H1 dalam 120 bar, LK1, LK2) dalam 1 ATR di arah tembus | Banyak → Continuation |
| LK5_jarak_likuiditas_balik | Jarak ke level likuiditas terdekat di arah balik (swing H1 belum diambil, low/high minggu ini, level seberang) | Dekat → target reversal dekat → Reversal |
| LK6_asia_diambil | 1 bila high (PDH) / low (PDL) sesi Asia hari ini (18.00–02.00 NY) sudah dilewati sebelum sentuhan | Eksploratif |

**Klarifikasi pelaksanaan LK (30 November 2026, sebelum LK dihitung).** Definisi di atas belum
menyebut titik acuan jarak dan arti "belum dilewati". Ketetapannya:

- **Jarak** diukur dari entry (close candle keputusan) dalam ATR, seperti MS5, dan selalu positif.
- **Belum dilewati:** tidak ada high (untuk level di atas) atau low (untuk level di bawah) dari bar
  sesudah level terbentuk sampai bar keputusan (termasuk) yang melewati level itu.
- **LK1:** "minggu lalu" adalah minggu (`week_start`) sebelum minggu event. Kosong bila level itu
  tidak berada di arah tembus dari entry atau sudah dilewati.
- **LK2:** sesi D-2 s.d. D-10 (sembilan sesi sebelum sesi sumber level).
- **LK4:** himpunan level = swing H1 (N = 3, terkonfirmasi, terbentuk dalam 120 bar) + LK1 + semua
  level D-2 s.d. D-10 yang memenuhi syarat. Yang dihitung adalah level yang berjarak ≤ 1 ATR dari
  entry di arah tembus.
- **LK5:** kandidat di sisi balik:
  - swing H1 yang belum dilewati;
  - low (untuk d = +1) / high (untuk d = −1) minggu berjalan sampai bar keputusan;
  - level seberang (PDL untuk event PDH).

  Yang dipakai adalah jarak ke kandidat terdekat.
- **LK6:** jendela Asia = bar sesi berjalan dengan jam NY 18–01 (18.00–02.00). Kosong bila candle
  sentuhan berada di dalam jendela Asia atau tidak ada bar Asia sebelum sentuhan.

### Grup VO — volume pada sentuhan (data tersedia: tick volume H1)

**Mekanisme:** Campbell, Grossman & Wang (1993) dan Llorente dkk. (2002):

- Gerakan bervolume tinggi yang didorong kebutuhan likuiditas cenderung berbalik.
- Gerakan yang didorong informasi cenderung berlanjut.

Volume emas sangat dipengaruhi jam, jadi semua volume dinormalkan dengan volume di jam yang sama.

| Kode | Definisi | Dugaan arah |
|---|---|---|
| VO1_vol_relatif_sentuh | log(tick volume candle sentuhan / median tick volume jam NY yang sama, 20 sesi sebelumnya) | Eksploratif: tinggi bisa berarti Reversal (likuiditas) atau Continuation (informasi) |
| VO2_tren_vol_pendekatan | log(rata-rata volume relatif 3 bar sebelum sentuhan / 3 bar sebelumnya) | Volume menurun menjelang level → Reversal |
| VO3_vol_searah | VO1 × tanda d·(close − open) candle sentuhan | Volume tinggi searah tembus → Continuation |
| VO4_vol_hari_relatif | log(volume kumulatif sesi sampai keputusan / median volume kumulatif sampai jam yang sama, 20 sesi sebelumnya) | Hari ramai → Continuation |

**Klarifikasi pelaksanaan VO (30 November 2026, sebelum VO dihitung).**

- **Volume relatif** sebuah bar = tick volume bar itu / median tick volume bar **berjam NY sama** di
  20 sesi sebelumnya (sesi sebelum sesi bar itu). Kosong bila acuannya kurang dari 10 sesi atau
  mediannya 0.
- **VO1** = ln(volume relatif candle sentuhan).
- **VO2** = ln(rata-rata volume relatif bar t−1..t−3 / rata-rata volume relatif bar t−4..t−6). Kosong
  bila salah satunya kosong atau rata-rata penyebutnya 0.
- **VO3** = VO1 × tanda d·(close − open) candle sentuhan. Bernilai 0 bila close = open.
- **VO4** = ln(volume kumulatif sesi berjalan sampai bar keputusan / median volume kumulatif sampai
  jam NY yang sama di 20 sesi sebelumnya). Urutan jam dihitung sejak 18.00 NY.
- **Perubahan penyaring sebelum VO:** kolom diskret (≤ 10 nilai berbeda) sekarang dibandingkan per
  nilai, bukan per kuintil. VO tidak punya kolom diskret, jadi perubahan ini tidak memengaruhi VO.

### Grup AP — konfirmasi antarpasar (butuh data: XAGUSD dan EURUSD H1)

**Mekanisme:** tembusan level emas yang tidak dikonfirmasi pasar terkait (perak, dolar) diduga lebih
sering gagal. Praktisi menyebutnya SMT divergence. Ini informasi dari luar harga emas, jadi
benar-benar baru. Literatur akademik intraday-nya tipis, sehingga grup ini murni hipotesis.

| Kode | Definisi | Dugaan arah |
|---|---|---|
| AP1_perak_tembus | 1 bila XAGUSD sudah melewati PDH (untuk d = +1) / PDL (untuk d = −1) miliknya sampai bar keputusan | 0 (divergensi) → Reversal |
| AP2_perak_jarak | Jarak close XAGUSD ke PDH/PDL-nya, dalam ATR14 H1 XAGUSD, dikali d | Jauh di bawah level (lemah) → Reversal |
| AP3_eur_konfirmasi | 1 bila EURUSD sudah melewati PDH (untuk d = +1, dolar melemah) / PDL (d = −1) miliknya | 0 → Reversal |
| AP4_ret_relatif_perak | d × (return emas − return perak) sejak open sesi, masing-masing dalam satuan ATR hariannya | Emas jauh lebih kuat dari perak → Reversal |
| AP5_ret_eur_sesi | d × return EURUSD sejak open sesi (ATR harian EURUSD) | Searah → Continuation |

Data yang perlu diekspor dari MetaTrader broker yang sama (Blue Capital Trading), dengan zona waktu
server yang sama dengan `XAUUSD_H1.csv`:
- XAGUSD H1 dan EURUSD H1, 2015 – Jul 2026.
- Kalau broker menyediakan indeks dolar (USDX/DXY), boleh menggantikan EURUSD.
- Bar uji 2025–2026 ikut terekspor, tetapi dikunci seperti XAUUSD.

### Grup MT — reaksi di timeframe kecil (butuh data: XAUUSD M5)

**Mekanisme:** candle H1 menyembunyikan apa yang terjadi di dalam jam sentuhan: seberapa cepat harga
datang, berapa lama bertahan di luar level, dan apakah langsung kembali ke dalam.

| Kode | Definisi | Dugaan arah |
|---|---|---|
| MT1_menit_di_luar | Jumlah menit (kelipatan 5) dalam jam sentuhan dengan close M5 di luar level | Lama di luar → Continuation |
| MT2_kecepatan_datang | d × return 3 candle M5 terakhir sebelum harga pertama kali melewati level, dalam ATR H1 | Datang sangat cepat → eksploratif |
| MT3_sweep_reclaim_m5 | 1 bila dalam jam sentuhan ada close M5 di luar level lalu close M5 kembali ke dalam | 1 → Reversal |
| MT4_close_m5_akhir | d × (close M5 terakhir di jam sentuhan − level) / ATR H1 | Sama dengan close H1; dipakai sebagai kontrol |
| MT5_posisi_menit_sentuh | Menit dalam jam saat harga pertama kali melewati level (0–55) | Eksploratif |

Data yang diperlukan: XAUUSD M5, 2015 – Jul 2026, dari broker yang sama. Riwayat M5 di MetaTrader
sering terbatas. Bila tidak sampai 2016, grup ini dinilai hanya pada tahun yang tersedia, dan
kriteria "searah ≥ 6 dari 8 tahun" diganti dengan proporsi yang sama (≥ 75% tahun).

**Klarifikasi pelaksanaan AP dan MT (30 November 2026, sebelum AP/MT dihitung).**

*Data yang diterima:*

| Berkas | Isi | SHA-256 | Zona waktu (diperiksa) |
|---|---|---|---|
| `XAGUSD_H1.csv` | 2011-02-03 – 2026-11-30, 93.491 bar, tanpa header (`waktu,O,H,L,C,V`) | `d6026ab2…2713b` | UTC: korelasi return per jam dengan XAUUSD 0,75 di UTC+0, ≈ 0 di offset lain |
| `XAUUSD_M5_HISTDATA_2009_2026.csv` | 2009-03-15 – 2026-10-23, 1.243.138 bar | `9f1962a9…dc826b` | UTC: diagregasi ke H1, close identik dengan `XAUUSD_H1.csv` di 93–95% jam sejak 2019. Di 2015–2018 feed sedikit berbeda (median selisih close $0,03–0,05), tetap UTC |

Kedua berkas memuat periode uji. Pemuat fitur membuang semua bar sesudah 2024-12-31 sebelum
menghitung apa pun.

*Grup AP (hanya XAGUSD; EURUSD belum ada):*

- **AP3 dan AP5 ditunda** sampai data EURUSD tersedia.
- Bar XAGUSD dipasangkan dengan bar XAUUSD yang **berwaktu UTC sama**. Sesi dan jam NY mengikuti bar
  XAUUSD pasangannya. Bar XAGUSD tanpa pasangan diabaikan.
- **PDH/PDL perak** = high/low bar XAGUSD di sesi sebelumnya. Kosong bila jumlah bar perak di sesi itu
  < 10.
- **AP1:** 1 bila sejak awal sesi sampai bar keputusan (termasuk), high perak > PDH perak (d = +1) /
  low perak < PDL perak (d = −1). Kosong bila bar perak di bar keputusan tidak ada.
- **AP2:** d × (close perak di bar keputusan − PDH/PDL perak) / ATR perak. ATR perak = rata-rata
  true range 14 bar perak terakhir sampai bar keputusan.
- **AP4:** d × [(close emas − open sesi emas) / ATR harian emas − (close perak − open sesi perak) / ATR
  harian perak]. ATR harian = rata-rata rentang high−low 14 sesi sebelumnya untuk masing-masing
  instrumen.

*Grup MT (XAUUSD M5):*

- **Bar M5 jam sentuhan** = bar M5 dengan waktu UTC di [awal candle sentuhan, +1 jam). Semuanya
  sudah selesai saat candle H1 sentuhan ditutup, jadi aman dari bocor. Kosong bila bar M5 di jam
  itu < 10.
- **Penembusan pertama** = bar M5 pertama di jam itu dengan d × (high/low − level) ≥ 0. Kalau feed M5
  tidak menyentuh level di jam itu (bisa terjadi di 2016–2018), semua kolom MT kosong.
- **MT1** = 5 × jumlah bar M5 di jam itu dengan d × (close − level) > 0.
- **MT2** = d × (close M5 tepat sebelum penembusan pertama − close M5 tiga bar sebelumnya) / ATR H1.
- **MT3** = 1 bila di jam itu ada close M5 di luar level yang kemudian diikuti close M5 kembali ke
  dalam (d × (close − level) ≤ 0).
- **MT4** = d × (close M5 terakhir di jam itu − level) / ATR H1.
- **MT5** = menit (0–55) dari bar penembusan pertama.

### Grup WF — waktu fixing London (data tersedia, prioritas rendah)

**Mekanisme:** beberapa studi melaporkan pola harga di sekitar fixing emas London (10.30 dan 15.00
waktu London). Buktinya lemah dan diperdebatkan.

| Kode | Definisi |
|---|---|
| WF1_jam_fix | 1 bila candle sentuhan memuat waktu fixing London (dikonversi ke jam NY dengan aturan DST masing-masing) |
| WF2_jam_ke_fix | Selisih jam dari candle sentuhan ke fixing berikutnya di hari itu (kosong bila sudah lewat) |

**Klarifikasi pelaksanaan WF (30 November 2026, sebelum WF dihitung).** Peneliti memutuskan grup
AP3/AP5 (EURUSD) tidak dikerjakan.

- **Waktu fixing** = 10.30 dan 15.00 waktu London, dikonversi ke waktu New York pada tanggal kalender
  NY candle itu. Konversi memakai zona `Europe/London` dan `America/New_York`, sehingga pekan ketika
  DST kedua kota tidak sama ikut tertangani.
- Hari libur Inggris tidak dikecualikan (perkiraan).
- **WF1** = 1 bila salah satu waktu fixing berada di [awal candle sentuhan, awal + 1 jam).
- **WF2** = jam dari close candle sentuhan (titik keputusan) ke waktu fixing **berikutnya** pada
  tanggal NY yang sama. Kosong bila tidak ada fixing tersisa hari itu.

## 5. Urutan pengerjaan

| Urutan | Grup | Calon | Data | Alasan |
|---|---|---|---|---|
| 1 | AB angka bulat | 6 | ada | Mekanisme paling langsung ke reversal/continuation di level; bukti akademik (Osler) |
| 2 | LK likuiditas | 6 | ada | Memperluas satu-satunya fitur lama yang lolos penyaring (MS5) |
| 3 | VO volume | 4 | ada | Tick volume di sentuhan belum pernah diuji |
| 4 | AP antarpasar | 5 | ekspor XAGUSD, EURUSD | Informasi benar-benar baru dari luar harga emas |
| 5 | MT timeframe kecil | 5 | ekspor XAUUSD M5 | Paling berat; riwayat bisa terbatas |
| 6 | WF fixing | 2 | ada | Bukti lemah |

Total 28 calon. Semuanya dicatat di register, termasuk yang gagal.

## 6. Risiko dan pengaman

- **Data snooping:** makin banyak calon dicoba, makin besar peluang ada yang lolos karena kebetulan.
  Pengamannya:
  - definisi dikunci per grup sebelum dihitung;
  - tahap 4 membandingkan dengan maksimum label acak;
  - register mencatat semua calon;
  - ablation dan cek 2024 menjadi penentu akhir.
- **Kebocoran:** setiap grup wajib lolos uji pemotongan. Grup AP dan MT juga wajib memeriksa bahwa
  bar XAGUSD/EURUSD/M5 yang dipakai berakhir ≤ waktu close candle sentuhan XAUUSD.
- **Zona waktu dan jam hilang (AP, MT):** bar pasangan lain harus disejajarkan dengan bar XAUUSD
  menurut waktu. Bar yang tidak ada pasangannya membuat fitur kosong, bukan diisi nilai lama.
- **Ekspektasi:** prior rendah. Semua fitur lama dari OHLC H1 gagal, dan efek angka bulat Osler
  berasal dari FX 1999–2000. Hasil "tidak ada yang lolos" tetap merupakan temuan yang sah untuk bab
  diskusi.

## 7. Register calon (diisi saat berjalan)

| Grup | Kode | Dikunci (commit) | Uji pemotongan | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | Layak ablation | p banyak-uji | Ablation | Catatan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AB | AB1_jarak_b50_terus | `70ad613` | 0 beda | 0,525 [0,492; 0,554] | 7% | 6/8 | −0,17 | tidak | 0,483 | – | Arah berlawanan dengan dugaan |
| AB | AB2_jarak_b50_balik | `70ad613` | 0 beda | 0,475 [0,440; 0,512] | 8% | 6/8 | −0,18 | tidak | 0,503 | – | Arah berlawanan dengan dugaan |
| AB | AB3_jarak_b100_terus | `70ad613` | 0 beda | 0,528 [0,498; 0,558] | 8% | 6/8 | −0,16 | tidak | 0,363 | – | Arah berlawanan dengan dugaan |
| AB | AB4_jarak_b10_terus | `70ad613` | 0 beda | 0,519 [0,486; 0,554] | 7% | 7/8 | −0,12 | tidak | 0,747 | – | |
| AB | AB5_lewat_bulat_sentuh | `70ad613` | 0 beda | 0,495 [0,470; 0,521] | 1% | 4/8 | +0,54 | tidak | 1,000 | – | Duplikat c1 |
| AB | AB6_posisi_kisi10 | `70ad613` | 0 beda | 0,481 [0,448; 0,512] | 5% | 5/8 | −0,07 | tidak | 0,760 | – | |
| LK | LK1_jarak_pw_terus | `2a2930f` | 0 beda | 0,506 [0,469; 0,545] | 6% | 5/8 | −0,64 | tidak | 1,000 | – | Duplikat (blok A) |
| LK | LK2_jarak_pd_lama_terus | `2a2930f` | 0 beda | 0,551 [0,516; 0,586] | 14% | 6/8 | −0,21 | **ya** | **0,043** | tidak membantu (2/5) | Korelasi +0,85 dengan MS5 (di luar blok A) |
| LK | LK3_equal_level | `2a2930f` | 0 beda | 0,513 [0,494; 0,532] | 0%* | 5/8 | −0,08 | tidak | 0,930 | – | Biner |
| LK | LK4_klaster_terus | `2a2930f` | 0 beda | 0,458 [0,440; 0,477] | 0%* | 8/8 | −0,18 | tidak | 0,140 | – | Searah dugaan; tidak lolos p banyak-uji |
| LK | LK5_jarak_likuiditas_balik | `2a2930f` | 0 beda | 0,483 [0,451; 0,513] | 7% | 4/8 | +0,37 | tidak | 0,850 | – | |
| LK | LK6_asia_diambil | `2a2930f` | 0 beda | 0,498 [0,461; 0,535] | 0%* | 4/8 | +0,36 | tidak | 1,000 | – | Biner, terisi 53% |
| VO | VO1_vol_relatif_sentuh | `dfc494e` | 0 beda | 0,517 [0,486; 0,547] | 7% | 5/8 | +0,14 | tidak | 0,700 | – | |
| VO | VO2_tren_vol_pendekatan | `dfc494e` | 0 beda | 0,490 [0,456; 0,523] | 7% | 6/8 | +0,05 | tidak | 0,943 | – | |
| VO | VO3_vol_searah | `dfc494e` | 0 beda | 0,508 [0,476; 0,540] | 7% | 4/8 | +0,06 | tidak | 0,973 | – | |
| VO | VO4_vol_hari_relatif | `dfc494e` | 0 beda | 0,543 [0,511; 0,575] | 11% | 7/8 | +0,08 | **ya** | **0,043** | tidak membantu (2/5); 2024 lebih buruk | Tick volume broker hampir rata per jam |
| AP | AP1_perak_tembus | `526df17` | 0 beda | 0,475 [0,449; 0,502] | 4% | 6/8 | +0,22 | tidak | 0,290 | – | Searah dugaan, lemah |
| AP | AP2_perak_jarak | `526df17` | 0 beda | 0,464 [0,432; 0,495] | 6% | 7/8 | +0,36 | tidak | 0,043 | – | Searah dugaan; IK tidak memuat 0,5, tetapi selisih kuintil < 10% |
| AP | AP3_eur_konfirmasi | – | – | – | – | – | – | – | – | – | Tidak dikerjakan (keputusan peneliti) |
| AP | AP4_ret_relatif_perak | `526df17` | 0 beda | 0,511 [0,482; 0,544] | 5% | 4/8 | +0,21 | tidak | 0,830 | – | |
| AP | AP5_ret_eur_sesi | – | – | – | – | – | – | – | – | – | Tidak dikerjakan (keputusan peneliti) |
| MT | MT1_menit_di_luar | `526df17` | 0 beda | 0,535 [0,501; 0,565] | 9% | 8/8 | +0,58 | tidak | 0,140 | – | Berlawanan dugaan; duplikat |
| MT | MT2_kecepatan_datang | `526df17` | 0 beda | 0,489 [0,455; 0,525] | 7% | 5/8 | +0,25 | tidak | 0,930 | – | |
| MT | MT3_sweep_reclaim_m5 | `526df17` | 0 beda | 0,512 [0,484; 0,542] | 2% | 6/8 | +0,32 | tidak | 0,913 | – | |
| MT | MT4_close_m5_akhir | `526df17` | 0 beda | 0,507 [0,475; 0,541] | 7% | 3/8 | +0,99 | tidak | 0,980 | – | Kontrol (= f09) |
| MT | MT5_posisi_menit_sentuh | `526df17` | 0 beda | 0,481 [0,449; 0,514] | 4% | 5/8 | −0,33 | tidak | 0,637 | – | |
| WF | WF1_jam_fix | `1de5146` | 0 beda | 0,489 [0,476; 0,503] | 8% | 7/8 | +0,26 | tidak | 0,613 | – | Biner; 125 event di jam fixing |
| WF | WF2_jam_ke_fix | `1de5146` | 0 beda | 0,483 [0,441; 0,526] | 9% | 6/8 | −0,68 | tidak | 0,423 | – | Duplikat f08; terisi 46% |

\* Selisih kuintil 0% untuk kolom biner/cacah: nilai seri menyatukan kuintil, sehingga kriteria
kuintil tidak bermakna. Untuk kolom seperti ini penyaring perlu membandingkan per nilai. Perbaikan itu
dicatat untuk grup berikutnya dan tidak mengubah status LK3/LK4/LK6, karena p banyak-uji ketiganya
≥ 0,14.

## 8. Adendum: ablation LK2 (30 November 2026, sebelum ablation dijalankan)

LK2 lolos penyaring (tahap 3) dan cek banyak-uji (tahap 4, p = 0,043). Sesuai Bagian 3 tahap 5:

| Hal | Isi |
|---|---|
| Himpunan | A (17 kolom blok A) vs A+LK2. LK2 boleh kosong (NaN, 26% event) |
| Walk-forward | Validasi 2019–2023. Kisi 8 konfigurasi dan aturan pemilihan GB tesis; tiap himpunan memilih konfigurasinya sendiri |
| Aturan | LK2 membantu bila log loss OOF A+LK2 < A pada ≥ 3 dari 5 lipatan |
| Cek 2024 | Kedua himpunan dilatih di seluruh dev (purging ke 2024) dengan konfigurasi terpilih masing-masing, tanpa τ. Dilaporkan: log loss, AUC arah, AUC Netral, dan selisih log loss dengan IK 95% bootstrap mingguan |
| Sinyal arah | Dinyatakan ada bila LK2 membantu menurut aturan **dan** AUC arah 2024 A+LK2 > A |

**Catatan sebelum dijalankan:** LK2 berkorelasi +0,85 dengan MS5. Blok MS (termasuk MS5) tidak
membantu di ablation sebelumnya, tetapi MS5 tidak pernah diuji sendirian. **Dugaan:** LK2 membantu
di paling banyak 2 dari 5 lipatan, dan AUC arah 2024 tidak naik berarti.

## 9. Adendum: ablation VO4 (30 November 2026, sebelum ablation dijalankan)

VO4 lolos penyaring dan cek banyak-uji (p = 0,043). Aturannya sama dengan Bagian 8: A vs A+VO4,
kisi GB tesis, membantu bila log loss OOF lebih kecil di ≥ 3 dari 5 lipatan. Cek 2024 tanpa τ.
Sinyal arah dinyatakan ada bila VO4 membantu **dan** AUC arah 2024 A+VO4 > A.

**Catatan data sebelum dijalankan:** tick volume dari broker ini hampir rata di semua jam. Mediannya
sekitar 280–370 per jam, baik di sesi Asia maupun New York (CV 0,07–0,24). Jadi tick volume di sini
lebih mencerminkan frekuensi kutipan broker daripada volume transaksi sebenarnya, dan mekanisme
Campbell–Grossman–Wang belum tentu berlaku. VO4 bisa jadi hanya menangkap seberapa aktif harga
bergerak hari itu (volatilitas).

**Dugaan:** VO4 tidak membantu (≤ 2 dari 5 lipatan), atau membantu lewat bagian Netral dan bukan
lewat arah.

## 10. Adendum: model A + LK2 + VO4 (30 November 2026, PASCA-HOC, sebelum dijalankan)

Permintaan peneliti: melatih model dengan blok A ditambah kedua calon yang lolos penyaring (LK2, VO4).
Kedua calon sudah gagal di ablation masing-masing (Bagian 8 dan 9), jadi uji gabungan ini pasca-hoc.
Yang ingin dilihat: apakah keduanya saling melengkapi.

| Hal | Isi |
|---|---|
| Himpunan | A (17 kolom) vs A+LK2+VO4 (19 kolom). LK2 boleh kosong |
| Walk-forward | Validasi 2019–2023, kisi 8 konfigurasi dan aturan pemilihan GB tesis |
| Aturan | Membantu bila log loss OOF A+LK2+VO4 < A pada ≥ 3 dari 5 lipatan |
| Cek 2024 | Dilatih di seluruh dev (purging ke 2024), tanpa τ: log loss, AUC arah, AUC Netral, selisih dengan IK 95% bootstrap mingguan |
| Sinyal arah | Ada bila membantu menurut aturan **dan** AUC arah 2024 > A |
| Data uji | Tidak dibuka |

**Dugaan:** tidak membantu (≤ 2 dari 5 lipatan). Masing-masing calon memperburuk log loss 2024, dan
VO4 memburuk secara nyata (+0,0133).

**Hasil:** tidak membantu (2/5); log loss 2024 +0,0119 [−0,0018; +0,0273]; AUC arah 2024 0,525. Lihat
`HASIL_SARING_FITUR_ARAH.md`.

## 11. Adendum: penyaringan ulang 26 calon dengan label 2/1/12 (3 Desember 2026, PASCA-HOC, sebelum dijalankan)

Permintaan peneliti: penyaringan Bagian 3 diulang dengan label **2/1/12** (label model A 2/1/12,
RENCANA_EKSPLORASI_FVG Bagian 10). Ke-26 calon sudah gagal dengan label 2/1/8 (Bagian 7), jadi ini
kesempatan kedua dan bersifat **pasca-hoc**.

| Hal | Isi |
|---|---|
| Calon | Ke-26 kolom yang sudah dihitung: AB1–AB6, LK1–LK6, VO1–VO4, AP1, AP2, AP4, MT1–MT5, WF1, WF2. Nilai fitur **tidak dihitung ulang**: dipakai berkas `runs/tesis/model/fitur_arah_baru/{ab,lk,vo,ap,mt,wf}_dev.csv` apa adanya (SHA-256 awal: ab `762ccbcb21465478`, lk `c0fef12228277288`, vo `85af407843634e9d`, ap `bd0ac016a15629db`, mt `8408a7c56555ffc9`, wf `7481d0a0f6050683`) |
| Label | `runs/fvg_2_1_12/data/labels_dev.csv` (SHA-256 awal `a3701403d49eb8dc`): dev 2016–2023, 1.751 event; Reversal 482, Continuation 1.077, Netral 192. Netral dikeluarkan untuk AUC arah. Event 2/1/8 yang tidak ada di 2/1/12 (90 event, horizon 12 melewati akhir pekan) tidak ikut |
| Blok A untuk cek duplikat | `runs/tesis/model/eksplorasi_ms/data/fitur_ms_dev.csv` (SHA-256 awal `6454583ecee88bab`). Nilai blok A tidak bergantung pada label |
| Kriteria penyaring | Sama dengan Bagian 3, ambang tidak diubah: memisahkan (IK 95% AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil/nilai ujung ≥ 10 poin persen), konsisten (searah di ≥ 6 dari 8 tahun), bukan duplikat (\|korelasi\| dengan blok A < 0,5) |
| Cek banyak-uji | **Max-T atas ke-26 kolom sekaligus** (bukan per grup), karena semuanya disaring dalam satu putaran: 300 pengacakan label Reversal/Continuation, seed 20261117. Di atas derau bila p < 0,05 |
| Layak ablation | Lolos ketiga kriteria **dan** p banyak-uji 26 kolom < 0,05 |
| Ablation (hanya bila ada yang layak) | Per calon: model A vs A+calon dengan label 2/1/12, walk-forward 2019–2023, kisi 8 konfigurasi dan aturan pemilihan GB tesis. Membantu bila log loss OOF A+calon < A pada ≥ 3 dari 5 lipatan. Cek 2024: dilatih di seluruh dev (purging ke 2024), tanpa τ. Sinyal arah ada bila membantu **dan** AUC arah 2024 A+calon > A |
| Data | Penyaring hanya dev. Kalibrasi 2024 hanya di cek ablation. Data uji tidak dibaca |
| Keluaran | `docs/saring_fitur_arah/ulang_2_1_12/` (laporan_saring.md + gambar per kolom), baris hasil di `HASIL_SARING_FITUR_ARAH.md` |

Perubahan kode yang diizinkan sebelum dijalankan: penyaring boleh menerima beberapa berkas kandidat
sekaligus dan berkas label dari run lain (opsi baru), tanpa mengubah statistik atau ambang. Hasil
penyaringan 2/1/8 di Bagian 7 harus tetap tereproduksi dengan kode baru.

**Dugaan:** 0–2 calon lolos penyaring, dan tidak ada yang membantu di ablation. Besar efek setiap
calon tetap kecil (\|AUC arah − 0,5\| < 0,05). Calon yang di 2/1/8 searah dugaan (LK2, VO4, AP2, LK4)
paling mungkin muncul lagi, tetapi syarat max-T 26 kolom lebih ketat daripada per grup.

**Hasil:** 2 calon lolos tiga kriteria (LK2, LK4), tetapi p banyak-uji 26 kolom 0,203 dan 0,427, jadi
**tidak ada yang layak ablation** dan ablation tidak dijalankan. Dugaan sesuai. Lihat
`HASIL_SARING_FITUR_ARAH.md`.
