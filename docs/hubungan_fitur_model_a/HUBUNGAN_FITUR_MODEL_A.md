# Hubungan Antar-Fitur Model A (GB, label 2/1/12)

**Sifat:** EKSPLORATIF dan deskriptif. Tidak ada putusan, tidak ada model yang dilatih ulang.
**Data:** dev 2016–2023 (1.751 event) dan model akhir tersegel `model_A.txt` (300 pohon, kedalaman 2).
Validasi 2024 dan data uji tidak dibaca. Tanggal: 4 Desember 2026.
**Angka mentah:** `hubungan_fitur.json`. **Skrip:** `skrip/hubungan_fitur.py`.

Tiga gambar menjawab tiga pertanyaan yang berbeda:

| Gambar | Pertanyaan | Sumber |
|---|---|---|
| 1 | Fitur mana yang isinya mirip (tumpang tindih)? | Data saja, tanpa model |
| 2 | Fitur mana yang dipasangkan model di pohon yang sama? | Struktur pohon |
| 3 | Seberapa besar efek gabungan tiap pasangan pada prediksi? | Nilai interaksi SHAP |

Urutan fitur di ketiga gambar sama (urutan pengelompokan gambar 1), supaya bisa dibandingkan langsung.

## Ringkasan

- **Tumpang tindih ada di dua kelompok:** enam fitur candle sentuhan (c1, f09, f13, f10, c2, f07) dan
  pasangan f04 sesi dengan f08 waktu sejak open sesi (0,90).
- **f06 rezim volatilitas adalah pusat interaksi.** Lima dari enam pasangan interaksi terbesar
  melibatkan f06.
- **Pasangan yang berinteraksi kuat umumnya tidak berkorelasi di data.** Jadi model memakai f06
  sebagai "syarat": pengaruh fitur lain berbeda saat volatilitas tinggi dan rendah.
- **Sekitar 31% pengaruh fitur pada skor model berasal dari interaksi pasangan**, sisanya efek
  masing-masing fitur sendiri.
- Ini menggambarkan cara model memakai fitur, **bukan** bukti bahwa pasangan itu benar-benar
  memprediksi. Lihat bagian keterbatasan.

## 1. Hubungan di data

![Hubungan antar-fitur di data](h1_hubungan_data.png)

**Cara membaca:** merah = dua fitur naik bersama, biru = berlawanan. Makin pekat makin mirip isinya.
Pohon di atas mengelompokkan fitur yang mirip; cabang berwarna adalah kelompok dengan rata-rata
|hubungan| ≥ 0,5. Fitur angka memakai korelasi Spearman. Fitur kategori (bertanda *) memakai ukuran
kekuatan 0 sampai 1 tanpa tanda.

| Kelompok | Anggota | Hubungan terkuat |
|---|---|---|
| Candle sentuhan | c1 body, f09 posisi close, f13 wick penolakan, f07 momentum | c1–f09 +0,75; f13–f09 −0,68; c1–f13 −0,67 |
| Ukuran candle | c2 rentang sentuhan, f10 penetrasi | c2–f10 +0,65; f10–f09 +0,69 |
| Waktu | f04 sesi, f08 waktu sejak open sesi | 0,90 |
| Posisi harian | f03 jarak level ke open sesi, d1 body D1 | −0,64; f03–d2 +0,60 |

- Dua kelompok pertama sebenarnya satu rumpun: enam fitur itu semuanya mengukur bentuk candle sentuhan.
- **f04 sesi hampir seluruhnya terkandung dalam f08.** Ini menjelaskan kenapa f04 hampir tidak
  dipakai model.
- **Berdiri sendiri:** f01 jenis level, f05 hari, a1 tren harian 5, f06 rezim volatilitas (hanya
  +0,45 dengan f02).

Catatan: angka di sini Spearman, jadi sedikit berbeda dari Pearson di laporan saring (c1–f09 +0,80).

## 2. Pasangan di dalam pohon

![Pasangan fitur di dalam pohon](h2_pasangan_pohon.png)

**Cara membaca:** tiap pohon model A punya satu pemisahan induk lalu paling banyak dua pemisahan
anak. Sel menunjukkan berapa persen gain model datang dari pemisahan anak pada pasangan itu.
Makin gelap, makin sering dan makin berguna pasangan itu dipakai bersama.

- 36% gain model datang dari pemisahan induk, 64% dari pemisahan anak.
- Induk terbanyak: f06 (11,5% gain), f08 (9,1%), f07 (4,3%), f03 (4,1%).

| Pasangan | % gain | Korelasi di data |
|---|---|---|
| f06 rezim volatilitas dengan f08 waktu sejak open | 3,9 | +0,08 |
| f06 dengan d1 body D1 | 3,7 | −0,02 |
| f06 dengan f05 hari | 3,4 | 0,19 |
| f08 dengan d2 wick D1 | 2,7 | +0,37 |
| f06 dengan f03 jarak level ke open sesi | 2,4 | +0,01 |
| a1 tren harian 5 dengan f05 hari | 2,2 | 0,07 |

- Baris dan kolom f06 dan f08 paling terisi: hampir semua fitur lain "menumpang" pada keduanya.
- a6, f04, dan f01 nyaris kosong, sama dengan hasil saring (hampir tidak dipakai).

## 3. Interaksi SHAP

![Interaksi SHAP](h3_interaksi_shap.png)

**Cara membaca:** sel menunjukkan porsi efek gabungan pasangan itu dari seluruh interaksi model.
Efek gabungan adalah bagian prediksi yang hanya muncul bila kedua fitur dilihat bersamaan, di luar
sumbangan masing-masing.

| Pasangan | % interaksi | Korelasi di data | Bacaan |
|---|---|---|---|
| f06 dengan f05 hari | 6,1 | 0,19 | Bersyarat |
| f06 dengan f02 rentang hari sebelumnya | 5,9 | +0,45 | Bersyarat, sebagian mirip |
| f06 dengan c1 body sentuhan | 5,1 | +0,15 | Bersyarat |
| d1 body D1 dengan d2 wick D1 | 4,8 | −0,33 | Bentuk candle D1 dibaca berdua |
| f06 dengan d1 body D1 | 4,6 | −0,02 | Bersyarat |
| f06 dengan f08 waktu sejak open | 3,7 | +0,08 | Dua fitur terkuat saling mengondisikan |
| f09 posisi close dengan f07 momentum | 3,2 | +0,56 | Mirip dan berinteraksi |
| d1 dengan f08; c2 dengan f08 | 3,0; 3,0 | −0,40; +0,46 | |

Besar efek per fitur (rata-rata |efek| pada skor mentah, dijumlah atas tiga kelas):

| Fitur | Efek sendiri | Efek lewat interaksi |
|---|---|---|
| f06 rezim volatilitas | 0,356 | 0,147 |
| f08 waktu sejak open sesi | 0,256 | 0,074 |
| d1 body D1 | 0,148 | 0,070 |
| f07 momentum pendekatan | 0,134 | 0,068 |
| f02 rentang hari sebelumnya | 0,126 | 0,058 |
| c1, f10, f13 | 0,065 sampai 0,073 | 0,047 sampai 0,049 |
| f04, a6, f01 | ≤ 0,020 | ≤ 0,005 |

- c1, f10, dan f13 punya efek sendiri kecil tetapi porsi interaksinya relatif besar (sekitar 40%
  dari total efeknya). Pengaruh ketiganya lebih banyak muncul bersama fitur lain.

## 4. Membaca ketiganya bersama

| Pola | Artinya | Contoh |
|---|---|---|
| Korelasi tinggi, interaksi rendah | **Tumpang tindih.** Satu bisa menggantikan yang lain | c1–f09, c2–f10, f04–f08 |
| Korelasi rendah, interaksi tinggi | **Saling melengkapi menurut model.** Informasinya berbeda dan dipakai berdua | f06–f05, f06–d1, f06–c1 |
| Korelasi tinggi, interaksi tinggi | Campuran, tidak bisa dipisah dengan cara ini | f06–f02, f09–f07 |
| Keduanya rendah | Tidak berhubungan, atau fiturnya tidak dipakai | a6, f01 dengan semua |

Kaitan dengan hasil saring:

1. Membuang satu fitur candle tidak terlihat pengaruhnya karena rumpun itu saling menggantikan
   (pola baris pertama). Yang perlu diuji adalah membuang **beberapa sekaligus**, bukan satu per satu.
2. f06 terbukti berdampak di hasil saring dan di sini terlihat sebabnya: f06 dipakai sendiri dan
   juga sebagai syarat bagi banyak fitur lain.
3. Fitur baru yang berpeluang menambah informasi adalah yang **tidak** masuk rumpun candle dan
   **tidak** mirip f08. Calon yang korelasinya tinggi dengan rumpun itu kemungkinan besar hanya
   menambah tumpang tindih.

## 5. Keterbatasan

1. **Interaksi menurut model belum tentu nyata.** Model A lemah (AUC arah OOF 0,557) dan 15 dari 17
   fitur tidak bisa dibedakan dari noise. Pasangan yang dipakai model bisa saja pola kebetulan.
2. **Dihitung pada data latih.** Model akhir dilatih dengan data dev yang sama, jadi gambar 2 dan 3
   menunjukkan apa yang dipelajari model, bukan apa yang bertahan di data baru.
3. **Hanya pasangan.** Pohon berkedalaman 2 hanya bisa memuat interaksi dua fitur dalam satu pohon.
   Interaksi tiga fitur atau lebih tidak ada di model ini.
4. **Fitur berkorelasi mengaburkan pembagian.** Untuk pasangan yang mirip, pembagian antara "efek
   sendiri" dan "interaksi" tidak tunggal.
5. **Pustaka `shap` tidak terpasang** di venv GB. Nilai interaksi dihitung langsung dari struktur
   pohon dengan definisi yang sama (Shapley interaction index, perilaku `tree_path_dependent`).
   Nilai SHAP per kolom dari perhitungan ini cocok dengan `pred_contrib` LightGBM (beda maksimum
   1,1e-15). Nilai interaksinya sendiri belum dicocokkan dengan pustaka `shap`.
6. **Bukan dasar memangkas fitur.** Sama seperti hasil saring: pemangkasan perlu adendum dan
   validasi yang belum dipakai.

## Cara mengulang

```bash
PYTHONPATH=src "../Pemodelan PDH-PDL/.venv/bin/python" docs/hubungan_fitur_model_a/skrip/hubungan_fitur.py runs/fvg_2_1_12 docs/hubungan_fitur_model_a
```
