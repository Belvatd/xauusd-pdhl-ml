# Penyaring cepat calon fitur arah

Skrip `src/model/penyaring_fitur.py` menilai calon fitur arah (Reversal lawan Continuation) dalam
hitungan menit, **sebelum** fitur itu ditulis ke rencana dan diuji lewat ablation. Yang dibaca
hanya event dev 2016–2023 dengan label 2/1/8. Kalibrasi 2024 dan data uji tidak disentuh.

Penyaring ini adalah **saringan awal, bukan bukti**. Fitur yang lolos belum tentu membantu model.
Contohnya MS5 di bawah: lolos penyaring, tetapi blok MS yang memuatnya tidak membantu di ablation.

## Cara pakai

1. Siapkan CSV berisi kolom `event_id` (sama dengan event dev) dan satu atau beberapa kolom calon
   fitur berisi angka. Aturannya:
   - Nilai kosong boleh; event tanpa nilai tidak ikut dihitung.
   - Kategori harus dikodekan sebagai angka, atau satu kolom 0/1 per kategori.
   - Fitur harus dinyatakan **relatif terhadap arah sentuhan** (dikali d: +1 PDH, −1 PDL), dan
     dihitung hanya dari bar sampai bar keputusan.
2. Jalankan dari akar repo dengan venv `Pemodelan PDH-PDL`:

```bash
PYTHONPATH=src "../Pemodelan PDH-PDL/.venv/bin/python" -m model.penyaring_fitur --kandidat calon.csv --runs runs/tesis --keluar hasil_saring
```

- `--kolom a b c` untuk menilai sebagian kolom saja.
- `--tanpa-gambar` untuk melewati gambar.

Keluaran di folder `--keluar`:
- `laporan_saring.md`: tabel semua kolom.
- `saring_<kolom>.png`: tiga panel per kolom, yaitu porsi Reversal per kuintil, AUC arah per tahun,
  dan sebaran per kelas.

## Kriteria

| Kriteria | Otomatis? | Syarat |
|---|---|---|
| Memisahkan | ya | IK 95% AUC arah (bootstrap klaster mingguan, 1000 ulangan) tidak memuat 0,5, **dan** selisih porsi Reversal antara kuintil tertinggi dan terendah ≥ 10 poin persen |
| Konsisten | ya | AUC arah per tahun searah dengan AUC gabungan pada ≥ 6 dari 8 tahun |
| Bukan duplikat | ya | \|korelasi\| tertinggi dengan kolom blok A < 0,5 |
| Ada mekanisme | manual | Alasan ditulis **sebelum** melihat hasil penyaring |
| Bebas bocor | manual | Uji pemotongan di kode fitur |
| Bertahan di luar sampel | manual | Hanya lewat rencana yang dikunci, ablation, lalu uji |

**"Layak ablation"** berarti tiga kriteria otomatis terpenuhi.

Mencoba banyak calon lalu memilih yang lolos tetap berisiko *data snooping*. Catat semua calon yang
pernah disaring, bukan hanya yang lolos.

## Contoh: fitur yang sudah ada (blok A dan MS)

Hasil lengkap ada di [contoh_fitur_lama/laporan_saring.md](contoh_fitur_lama/laporan_saring.md).

| Kolom | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi | Layak? |
|---|---|---|---|---|---|
| f10 penetrasi | 0,533 [0,501; 0,566] | 10% | 8/8 | +0,74 | tidak (duplikat) |
| f07 momentum pendekatan | 0,458 [0,425; 0,489] | 9% | 6/8 | +0,64 | tidak |
| f02 rentang hari sebelumnya | 0,460 [0,429; 0,492] | 7% | 6/8 | +0,47 | tidak |
| f13 wick penolakan | 0,519 [0,487; 0,551] | 5% | 6/8 | −0,57 | tidak |
| MS1_D1 | 0,525 [0,499; 0,551] | 4% | 4/8 | +0,28 | tidak |
| **MS5 jarak swing di luar level** | **0,552 [0,511; 0,595]** | **18%** | 6/8 | −0,25 | **ya** |
| 15 kolom lain | 0,47–0,52 | 0–8% | 3–7/8 | – | tidak |

Dari 21 kolom, hanya MS5 yang lolos. Efeknya terutama di kuintil terbawah: kalau ada swing yang
belum diambil tepat di luar level, porsi Reversal cuma 16%. MS5 juga hanya terisi di 62% event.

Untuk kolom blok A sendiri, kriteria "bukan duplikat" membandingkan dengan kolom blok A lain. Banyak
yang gagal di sini karena blok A memang saling berkorelasi, misalnya f09 dan c1 (+0,80).
