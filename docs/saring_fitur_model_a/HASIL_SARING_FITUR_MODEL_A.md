# Hasil Penyaringan Fitur Model A (GB, label 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Rencana dan aturan bacaan dikunci lebih dulu di
`docs/RENCANA_SARING_FITUR_MODEL_A.md` (commit `fdf1fa9`). Tanggal run: 4 Desember 2026.
**Data:** OOF walk-forward 2019–2023, 1.100 event. Validasi 2024 hanya cek deskriptif. Data uji tidak dibaca.
**Tabel lengkap:** [laporan_saring_fitur.md](laporan_saring_fitur.md). **Angka mentah:** `saring_fitur.json`.

## Ringkasan

- **2 dari 17 fitur terbukti berdampak:** f06 rezim volatilitas dan f08 waktu sejak open sesi.
- **Tidak ada fitur yang terbukti merugikan (noise).**
- **15 fitur lain tidak terdeteksi.** Kontribusi semuanya berada di dalam rentang yang dihasilkan
  kolom acak murni, jadi dengan data ini 15 fitur itu tidak bisa dibedakan dari noise. Ini bukan
  bukti bahwa 15 fitur itu noise; daya ujinya memang rendah.
- Hasilnya sama dengan dugaan yang ditulis sebelum dihitung.

![Kontribusi log loss per fitur](saring_fitur.png)

**Cara membaca gambar:** titik di kanan garis nol berarti model memburuk bila fitur itu dibuang
(kiri) atau diacak (kanan), artinya fitur itu membantu. Garis adalah IK 95%. Pita kuning adalah
rentang efek 30 kolom acak. Hanya f06 dan f08 yang keluar dari pita itu.

## 1. Fitur yang berdampak

| Fitur | Δ log loss bila dibuang [IK 95%] | Lipatan memburuk | Δ AUC arah | Δ AUC Netral | Keputusan berubah |
|---|---|---|---|---|---|
| f06 rezim volatilitas | +0,0106 [+0,0045; +0,0164] | 5 dari 5 | −0,017 | −0,023 | 19,7% |
| f08 waktu sejak open sesi | +0,0056 [+0,0004; +0,0109] | 4 dari 5 | −0,010 | −0,013 | 10,1% |

- Keduanya juga teratas di analisis permutasi, dan di sana pengaruh terbesarnya ada pada pengenalan
  **Netral** (AUC Netral turun 0,053 dan 0,046 saat diacak), bukan pada arah.
- Di validasi 2024, f08 bertahan (+0,0127 [+0,0021; +0,0243]). f06 tidak terulang jelas
  (+0,0030 [−0,0161; +0,0179]); selangnya lebar karena 2024 hanya 216 event.
- Batas bawah IK f08 hampir nol (+0,0004), jadi putusannya lebih lemah daripada f06.

## 2. Lima belas fitur yang tidak terdeteksi

Patokan fitur acak: menambahkan satu kolom N(0,1) mengubah log loss sebesar −0,0055 sampai +0,0025
(30 seed). Kontribusi 15 fitur ini berkisar −0,0018 sampai +0,0021, semuanya di dalam rentang itu.

Yang patut dicatat:

- **Paling dekat ke "merugikan":** c1 body sentuhan (−0,0018) dan d2 wick D1 (−0,0014). Model
  sedikit membaik tanpa masing-masing fitur ini di 4 dari 5 lipatan, jadi syarat lipatan terpenuhi,
  tetapi IK-nya memuat nol.
- **f07 momentum pendekatan dipakai model tetapi bisa digantikan.** Saat diacak, log loss naik
  +0,0071 [+0,0005; +0,0138]. Saat dibuang lalu model dilatih ulang, hampir tidak ada bedanya
  (+0,0010). Fitur lain yang berkorelasi dengannya (c1 dan f09, korelasi 0,62) mengambil alih.
- **Hampir tidak dipakai sama sekali:** a6 seberang tersentuh, f04 sesi, dan f01 jenis level.
  Membuangnya mengubah keputusan di 1,6% sampai 4,4% event saja.
- **Fitur candle sentuhan saling tumpang tindih:** c1–f09 (+0,80), f10–f09 (+0,74), c2–f10 (+0,72).
  Karena itu membuang satu saja dari kelompok ini tidak terlihat pengaruhnya.

## 3. Pengaruh pada keputusan

Model dasar membuat 564 transaksi dari 1.100 event dengan R +0,039 per event.

- Membuang satu fitur mengubah keputusan di 2% sampai 27% event, tetapi **selisih R per event tidak
  bisa dibedakan dari nol** untuk 16 dari 17 fitur.
- Satu pengecualian: membuang f04 sesi menaikkan R +0,012 per event [+0,003; +0,022]. Ini 1 dari 17
  uji tanpa koreksi dan hanya 2% keputusan yang berubah, jadi kemungkinan besar kebetulan.
- Artinya keputusan model cukup sensitif terhadap fitur (banyak yang berubah), tetapi perubahan itu
  tidak mengarah ke R yang lebih baik atau lebih buruk secara konsisten.

## 4. Cek kepekaan

Bila setiap himpunan "tanpa satu fitur" memilih konfigurasinya sendiri dari grid tesis, urutan dan
besarnya hampir sama: f06 +0,0097 (4 dari 5 lipatan), f08 +0,0053 (5 dari 5), sisanya di antara
−0,0023 dan +0,0021.

## 5. Yang bisa dan tidak bisa disimpulkan

1. Model A praktis bertumpu pada dua fitur konteks (volatilitas dan waktu dalam sesi), dan keduanya
   terutama membantu mengenali Netral. Ini sejalan dengan diagnosis sebelumnya bahwa arah hampir
   tidak terbaca.
2. Tidak ada dasar untuk menyebut fitur tertentu sebagai noise yang merusak model.
3. **Jangan memangkas fitur hanya dari hasil ini.** Kalau 15 fitur dibuang lalu OOF dihitung ulang,
   angka barunya sudah ikut terpilih dan terlalu optimistis. Pemangkasan perlu adendum dan validasi
   yang belum dipakai.
4. Untuk calon fitur baru, patokannya sekarang jelas: kontribusi log loss harus di atas +0,0025
   (batas atas rentang fitur acak) **dan** memenuhi aturan lipatan serta IK. Dengan 1.100 event,
   hanya efek sebesar f08 ke atas yang bisa terdeteksi.

## Cara mengulang

```bash
PYTHONPATH=src "../Pemodelan PDH-PDL/.venv/bin/python" -m model.model_a_gb.saring_fitur --config configs/fvg_2_1_12.json --pilih-ulang-konfigurasi
```

Untuk calon fitur baru, tambahkan `--kandidat calon.csv` (kolom `event_id` sama persis dengan event
dev, ditambah satu atau beberapa kolom angka).
