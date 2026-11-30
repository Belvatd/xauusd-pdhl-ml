# Rencana Eksplorasi: Fitur Market Structure (BOS/CHoCH) (Gradient Boosting, label 2/1/8)

**Status:** spesifikasi fitur **dikunci** 30 November 2026 oleh peneliti. Saat dikunci, fitur belum
dihitung untuk model dan label belum dibaca. Frekuensi di Bagian 5 dihitung dari event dev tanpa
label. Perubahan sesudah ini dicatat sebagai adendum.

**Sifat:** eksploratif dan pasca-hoc. Rencana ini tidak mengubah ketetapan penelitian maupun putusan
RQ1/RQ2 yang disegel. **Hanya Gradient Boosting**, sama seperti eksplorasi FVG
([RENCANA_EKSPLORASI_FVG.md](RENCANA_EKSPLORASI_FVG.md)). Itu soal cakupan, bukan karena LSTM
kalah.

**Latar:** sejauh ini fitur tesis, fitur arah a1–a7, dan FVG belum memberi sinyal arah (AUC arah
sekitar 0,5). Market structure (swing, BOS, CHoCH) belum pernah diukur secara eksplisit. Peneliti
menduga struktur pasar ikut menentukan arah sesudah sentuhan PDH/PDL.

## 1. Data, label, dan pembagian

Sama dengan eksplorasi FVG Bagian 1:

- Data dari run `runs/tesis/data/`; bar mulai 2015 sebagai pemanasan.
- Pengembangan 2016–2023 (1.841 event), walk-forward dengan validasi 2019–2023.
- Label 2/1/8 dengan tiga kelas.
- Bar keputusan = candle sentuhan; entry = close candle sentuhan.

**Data uji tidak dibuka dalam rencana ini.** Data uji 2/1/8 sudah dipakai untuk model A dan A+F.
Kalau nanti diputuskan model A+MS dinilai di data uji, keputusan itu dicatat dulu sebagai adendum
tersendiri, dan hasilnya berstatus pasca-hoc.

## 2. Konvensi

- **Point-in-time:** hanya bar sampai bar keputusan (close candle sentuhan). Untuk H4/D1, hanya bar
  besar yang sudah selesai.
- **Arah:** d = +1 (PDH) / −1 (PDL). Positif berarti searah tembusan (continuation). Semua fitur
  dicerminkan untuk PDL.
- **Satuan jarak:** ATR14 H1 pada bar keputusan.
- **Status struktur** dihitung berurutan dari bar pertama data (2015). Status di bar t hanya
  bergantung pada bar ≤ t.

## 3. Definisi market structure (dikunci)

| Aturan | Isi |
|---|---|
| Swing high di bar j | high[j] **lebih tinggi** dari high 3 bar di kiri dan 3 bar di kanan (N = 3, ketat; kalau ada yang sama, bukan swing). Swing low sebaliknya |
| Konfirmasi | Swing di bar j baru boleh dipakai di bar j + 3 |
| Swing aktif | Swing high (low) terkonfirmasi **terbaru** yang belum ditembus close. Swing baru menggantikan yang lama |
| Break | Naik: close[t] > swing high aktif. Turun: close[t] < swing low aktif. Swing yang sudah ditembus tidak aktif lagi. Hanya wick yang melewati **bukan** break |
| Jenis break | Searah tren = **BOS**; berlawanan tren = **CHoCH**, dan tren ikut berbalik; dari tren kosong = BOS |
| Tren | +1 bullish / −1 bearish / 0 belum ada break; mengikuti break terakhir |
| Bar H4 | Blok 4 jam sejak open sesi 18.00 NY (18, 22, 02, 06, 10, 14). Blok terakhir sesi berisi 3 bar (14.00–17.00) |
| Bar D1 | Satu sesi (18.00–17.00 NY) |
| Selesai (H4/D1) | Selesai di bar H1 terjadwal terakhirnya. Kalau bar itu hilang, dianggap selesai saat blok berikutnya mulai. Blok yang belum selesai tidak dipakai |
| Struktur H4/D1 | Aturan swing (N = 3), break dengan close, dan BOS/CHoCH yang sama, diterapkan pada bar H4/D1 |

## 4. Daftar fitur

### Blok A — dasar

Sama persis dengan blok A eksplorasi FVG: 17 kolom, termasuk a1_tren_harian_5.

### Blok MS — market structure

| Kode | Nama kolom | Isi | Kosong bila |
|---|---|---|---|
| MS1_H4 | `MS1_H4_arah_struktur` | d × tren H4 pada bar H4 terakhir yang sudah selesai (−1, 0, +1) | tidak pernah (0 bila belum ada break) |
| MS1_D1 | `MS1_D1_arah_struktur` | d × tren D1 pada sesi terakhir yang sudah selesai (−1, 0, +1) | tidak pernah |
| MS2 | `MS2_choch_terakhir` | 1 bila break H1 terakhir (sampai bar keputusan) adalah CHoCH, 0 bila BOS | belum ada break H1 |
| MS3 | `MS3_umur_break` | jumlah bar H1 dari break terakhir ke bar keputusan (0 = break di candle sentuhan) | belum ada break H1 |
| MS4 | `MS4_bos_beruntun` | jumlah break H1 searah berturut-turut sampai break terakhir, dikali tanda d × arah break; **dipotong di ±5** | belum ada break H1 |
| MS5 | `MS5_jarak_swing_terus` | jarak (ATR) dari entry ke swing H1 terkonfirmasi terdekat **di arah tembus** yang belum dilewati wick, dari swing yang terbentuk dalam 120 bar terakhir | tidak ada swing seperti itu |
| MS6 | `MS6_jarak_swing_balik` | sama dengan MS5, tetapi di arah reversal | tidak ada swing seperti itu |
| MS7 | `MS7_break_saat_sentuh` | **kategori:** tidak ada / BOS / CHoCH. Diisi bila candle sentuhan menembus (close) swing H1 aktif searah d | tidak pernah |
| MS8 | `MS8_sweep_saat_sentuh` | 1 bila wick candle sentuhan melewati swing H1 aktif searah d tetapi close-nya tidak melewati | tidak pernah |

MS1 versi H1 **dibuang**: 91,7% event bernilai +1 (Bagian 5).

## 5. Frekuensi di data pengembangan (2016–2023, tanpa label)

| Fitur | Frekuensi |
|---|---|
| Struktur H1 | 4.179 break: BOS 2.065, CHoCH 2.114; median 12 bar antar break |
| Struktur H4 | 1.147 break: BOS 621, CHoCH 526; median 12 bar H4 antar break |
| Struktur D1 | 171 break: BOS 91, CHoCH 80; median 13,5 sesi antar break |
| MS1 H1 (dibuang) | +1 91,7%, −1 8,3% |
| MS1_H4 | +1 61,9%, −1 38,1% |
| MS1_D1 | +1 51,4%, −1 48,6% |
| MS2 | CHoCH 49,6% |
| MS3 | median 1 bar; 45% break terjadi di candle sentuhan |
| MS4 | kebanyakan 1–3; sebelum dipotong, ekor sampai 13 |
| MS5 | terisi 62,2%, median 1,89 ATR |
| MS6 | terisi 99,2%, median 3,46 ATR |
| MS7 | tidak ada 55,8%, BOS 27,6%, CHoCH 16,5% |
| MS8 | 25,9% |
| Bantu: level ≤ 0,1 ATR dari swing H1 aktif | 38,5% |

Uji pemotongan (bar dipotong di bar keputusan; 47 event; H1, H4, D1) menghasilkan 0 nilai berbeda.

Ilustrasi: [rencana_ms/ilustrasi_ms.png](rencana_ms/ilustrasi_ms.png) (H1) dan
[rencana_ms/ilustrasi_ms_htf.png](rencana_ms/ilustrasi_ms_htf.png) (H4/D1). Skrip draf ada di
[rencana_ms/skrip/](rencana_ms/skrip/).

## 6. Catatan kritis

1. **Struktur H1 dengan N = 3 berganti arah kira-kira setengah hari sekali**, dan BOS dan CHoCH
   hampir 50:50. Pada harga acak, arah break berikutnya juga kira-kira 50:50. Jadi "tren" H1 di
   skala ini sebagian besar derau. Di H4/D1, BOS 53–54%.
2. **MS1 H1 bersifat mekanis.** Untuk sampai ke PDH, harga biasanya menembus swing high di
   perjalanannya. Itu sebabnya MS1 H1 dibuang dan diganti versi H4/D1.
3. **Tumpang tindih dengan blok A** (korelasi di event dev):

   | Fitur MS | Berkorelasi dengan |
   |---|---|
   | MS1_H4 | a1 +0,57 |
   | MS1_D1 | a1 +0,28 |
   | MS7 | c1 +0,47, f13 −0,39, f09 +0,34 |
   | MS8 | f13 +0,48, f09 −0,47, c1 −0,42 |
   | MS2 | d1 −0,35 |

   Informasi yang benar-benar baru ada di pembedaan BOS/CHoCH, acuan ke swing (bukan ke PDH/PDL),
   dan MS1_D1.
4. **MS1_D1 hanya berganti sekitar 17 kali setahun.** Event yang berdekatan punya nilai sama, jadi
   jumlah rezim independen di dev hanya sekitar 135. Pola yang dipelajari dari MS1_D1 rawan terhadap
   pembalikan antar tahun.
5. **Rancangan ablation:**
   - Model A dan model A+MS, keduanya walk-forward dengan kisi dan aturan seleksi GB tesis, sama
     dengan eksplorasi FVG.
   - **Blok MS membantu bila log loss OOF A+MS < A pada ≥ 3 dari 5 lipatan** (2019–2023).
   - Dilaporkan juga: AUC arah, AUC Netral, dan porsi gain blok MS.

   Aturan ini ditetapkan sebelum fitur dihitung.
6. **Dugaan sebelum dihitung:** blok MS **tidak membantu** (≤ 2 dari 5 lipatan), dan AUC arah tetap
   sekitar 0,5. Alasannya, tren (a1), penolakan (f13/c1), dan penetrasi (f10) yang paling dekat
   dengan MS sudah ada di blok A tanpa sinyal arah. Kalau ada yang bergerak, kemungkinan besar dari
   MS1_D1, tetapi dengan sekitar 135 rezim hasilnya akan rapuh.

## 7. Adendum: seleksi fitur eliminasi mundur (30 November 2026, PASCA-HOC, sebelum dijalankan)

Tujuan peneliti: merampingkan model A, yaitu mencari himpunan fitur yang lebih kecil dengan log loss
yang tidak lebih buruk. Ini bukan upaya mencari sinyal arah. Diagnosis kapasitas sudah menunjukkan
fitur blok A tidak memuat informasi arah. Aturan ini ditulis dan di-commit sebelum eliminasi
dijalankan.

| Hal | Isi |
|---|---|
| Himpunan awal | A+MS: 26 kolom asal (blok A 17 + blok MS 9). Kolom kategori (f04, f05, MS7) dihapus atau dipertahankan sebagai satu kelompok |
| Model | Konfigurasi tetap `d2_n100_m50` (terpilih untuk A dan A+MS); parameter teknis Kunci-1 |
| Skor | Log loss OOF walk-forward 2019–2023, lipatan dan purging sama dengan ablation |
| Langkah | Di setiap langkah, coba hapus tiap kolom satu per satu. Pilih penghapusan dengan log loss OOF terkecil. Terima bila log loss itu ≤ log loss sekarang + 1e-6 (toleransi seri Kunci-1). Berhenti bila semua penghapusan memperburuk |
| Pemeriksaan jujur | Skor OOF himpunan terpilih bias ke bawah karena dipakai untuk memilih. Karena itu himpunan terpilih (S\*), A, dan A+MS masing-masing dilatih pada seluruh dev 2016–2023 (dengan purging ke 2024) lalu dinilai di **kalibrasi 2024** tanpa τ: log loss, AUC arah, AUC Netral, dan selisih log loss S\* − A dengan IK 95% bootstrap mingguan |
| Bacaan | Perampingan **berhasil** bila S\* lebih kecil daripada A dan log loss 2024-nya tidak lebih buruk daripada A secara titik. Kalau IK selisihnya memuat 0, ditulis "setara" |
| Data uji | Tidak dibuka |

**Dugaan:** eliminasi membuang sebagian besar kolom MS dan beberapa kolom blok A yang saling
berkorelasi (misalnya c1/f09/f13). Log loss 2024 S\* setara dengan A, dan AUC arah tetap sekitar
0,5.
