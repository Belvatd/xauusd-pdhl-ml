# Rencana Penyaringan Fitur Model A (GB, label 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Dokumen ini di-commit **sebelum** kode penyaring dijalankan pada
data. Mengubah metode, seed, atau aturan bacaan sesudah hasil terlihat harus dicatat sebagai adendum.

**Tanggal kunci:** 4 Desember 2026.

## 1. Pertanyaan

Untuk setiap fitur dari 17 fitur blok A: bila fitur itu dibuang atau diacak, apakah prediksi dan
keputusan model A memburuk, tetap, atau membaik? Fitur yang membuat model lebih buruk saat dipakai
disebut *merugikan* (noise).

## 2. Data dan batasan

| Hal | Isi |
|---|---|
| Run | `runs/fvg_2_1_12/` (`configs/fvg_2_1_12.json`), fitur dan label yang sama dengan model A tersegel |
| Penentu putusan | OOF walk-forward 2019–2023 (1.100 event), lipatan dan purging sama dengan tesis |
| Validasi 2024 | Dilaporkan sebagai cek deskriptif saja. **Tidak** menentukan putusan, supaya 2024 tetap bersih sebagai validasi |
| Data uji | Tidak dibaca |
| Model A tersegel | Tidak diubah. Penyaring hanya melaporkan. Membuang fitur dari model adalah keputusan terpisah lewat adendum |
| Konfigurasi | Tetap `d2_n100_m50` (konfigurasi model A). Pemilihan ulang konfigurasi per himpunan hanya cek kepekaan |

Sebelum analisis, OOF model 17 fitur dihitung ulang dan harus sama dengan `oof_A.csv` (beda maksimum
< 1e-9). Bila tidak sama, penyaring berhenti.

## 3. Tiga analisis

| | Analisis | Cara |
|---|---|---|
| A | **Buang satu fitur** (utama) | Model dilatih ulang tanpa fitur f di setiap lipatan. Fitur kategori (sesi, hari) dibuang sebagai satu kelompok kolom |
| B | **Permutasi** | Model lipatan 17 fitur dipakai apa adanya; nilai fitur f diacak di dalam tahun validasinya, 20 ulangan, seed 20261203 |
| C | **Patokan fitur acak** | Satu kolom N(0,1) ditambahkan ke 17 fitur lalu model dilatih ulang; 30 seed (20261204 + i) |

## 4. Ukuran

**Kontribusi fitur** = nilai metrik *tanpa* fitur dikurangi nilai *dengan* fitur. Untuk log loss,
kontribusi positif berarti fitur itu memperbaiki model.

| Metrik | Keterangan |
|---|---|
| Log loss OOF | Kriteria pemilihan model tesis; **penentu putusan** |
| AUC arah | Reversal lawan Continuation, skor p_rev / (p_rev + p_cont), Netral dikeluarkan |
| AUC Netral | Netral lawan lainnya, skor p_net |
| Keputusan | Aturan SM δ = 0,1 dengan τ dan m_rev/m_cont model akhir tersegel: porsi event yang keputusannya berubah, dan selisih R kotor per event |

Selang kepercayaan 95%: bootstrap klaster mingguan berpasangan, 1.000 ulangan, seed 20261117.

Catatan: τ dan m dihitung untuk model 17 fitur lalu dipakai juga untuk model varian. Ini pendekatan;
τ = 0,98 sehingga pengaruhnya kecil.

## 5. Aturan bacaan (ditetapkan sebelum dihitung)

Memakai kontribusi log loss dari analisis A:

| Putusan | Syarat |
|---|---|
| **Berdampak** | Kontribusi > 0 pada ≥ 4 dari 5 lipatan **dan** batas bawah IK 95% gabungan > 0 |
| **Merugikan (noise)** | Kontribusi < 0 pada ≥ 4 dari 5 lipatan **dan** batas atas IK 95% gabungan < 0 |
| **Tidak terdeteksi** | Selain itu |

Setiap fitur juga diberi keterangan apakah kontribusinya berada **di dalam rentang patokan fitur
acak** (persentil 2,5 sampai 97,5 dari 30 kolom acak di analisis C). Fitur di dalam rentang itu tidak
bisa dibedakan dari noise murni dengan data ini.

Analisis B dan metrik selain log loss adalah pendukung dan tidak mengubah putusan.

## 6. Keterbatasan yang sudah diketahui

1. **Daya uji rendah.** OOF 1.100 event dan AUC arah model 0,557. "Tidak terdeteksi" bukan bukti
   bahwa fitur itu noise.
2. **Banyak uji.** 17 fitur dinilai sekaligus tanpa koreksi; satu atau dua bisa tampak berdampak
   atau merugikan karena kebetulan. Patokan fitur acak dipakai untuk menimbang ini.
3. **Fitur berkorelasi.** Membuang satu fitur bisa tampak tidak berpengaruh karena fitur lain
   menggantikannya. Laporan mencantumkan pasangan fitur dengan |korelasi| ≥ 0,5.
4. **Bukan dasar pemilihan fitur tanpa validasi baru.** Bila fitur dibuang berdasarkan hasil ini,
   angka OOF model yang baru sudah ikut terpilih dan terlalu optimistis.

**Dugaan sebelum dihitung:** f06 rezim volatilitas dan f08 waktu sejak open sesi (gain tertinggi)
berdampak, terutama lewat Netral. Sebagian besar fitur lain tidak terdeteksi.

## 7. Calon fitur baru

Penyaring yang sama menerima `--kandidat calon.csv` (`event_id` + kolom angka, point-in-time, dikali
d). Yang dibandingkan: 17 fitur + satu calon lawan 17 fitur, dengan metrik, aturan bacaan, dan
patokan fitur acak yang sama. Setiap calon yang pernah dinilai dicatat, bukan hanya yang lolos.
