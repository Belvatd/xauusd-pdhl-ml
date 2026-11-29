# Evaluasi Data Uji: Eksekusi Tunggal dan Metrik Evaluasi RQ1/RQ2

Dokumen ini menjelaskan `src/model/evaluasi_uji/`: satu perintah yang membuka data uji tertutup
(2025-01-02 s.d. 2026-07-31), melabelinya dengan aturan Kunci-1, menjalankan model akhir
*gradient boosting* (GB) dan LSTM dari segel Kunci-2, lalu menulis laporan yang menjawab dua
pertanyaan penelitian:

- **RQ1.** Apakah model mengestimasi peluang *reversal* dan *continuation* lebih baik daripada peluang
  dasar (B0) dan aturan heuristik *wick* penolakan (B1)?
- **RQ2.** Apakah seleksi sentuhan berdasarkan peluang model (SM) menghasilkan R bersih yang lebih baik
  setelah biaya *spread* daripada tanpa seleksi (S0) dan seleksi heuristik *wick* (S1)?

Ketetapan yang berlaku ada di [KETETAPAN_PENELITIAN.md](KETETAPAN_PENELITIAN.md); rujukan "§" di dokumen ini menunjuk
ke sana. Hasil dan putusan final eksekusi 29 Nov 2026 ada di
[HASIL_EVALUASI_DATA_UJI.md](HASIL_EVALUASI_DATA_UJI.md).

> **Status (28 Nov 2026).** Kode, uji, dan gladi sudah selesai. Kunci-2 GB yang resmi **belum**
> disegel dan data uji **belum** dibuka. Keduanya dijalankan peneliti (Bagian 2).

## 1. Prinsip

1. **Sekali jalan.** Data uji dibuka satu kali. Sesudah berkas prediksi beku tertulis, prediksi tidak
   pernah dihitung ulang. Evaluasi hanya membaca berkas beku dan boleh dibuat ulang.
2. **Segel dulu.** Data uji baru dibuka sesudah Kunci-1, Kunci-2 GB, dan
   Kunci-2 LSTM lolos verifikasi, dan `src/`, `configs/`, `references/`, `pyproject.toml` sudah
   di-*commit*.
3. **Gladi dulu.** Alur yang sama dijalankan pada kalibrasi 2024 dan harus mereproduksi artefak tahap
   pemodelan. Bila ada yang berbeda, atau artefak acuannya tidak ada, data uji tidak dibuka.
4. **Dua jalan.** Segel, gladi, dan pembukaan tidak boleh terjadi dalam satu pemanggilan. Pembukaan
   ditolak bila Kunci-2 GB atau laporan gladi baru dibuat pada pemanggilan itu.
5. **Prediksi sebelum label.** Kedua model memprediksi tanpa menerima label, dan hanya menerima
   kolom *event* yang dibaca kode fitur. Sidik (SHA-256) prediksi dicatat di log sebelum *event*
   dilabeli.
6. **Satu pintu.** Hanya `data_uji.muat_terkunci` yang membaca isi `kunci_uji/`, dan hanya dengan izin
   dari `protokol.terbitkan_izin`. Loader pemodelan (`load_model_csv`) tetap menolak data uji.

## 2. Cara menjalankan

GB dan LSTM disegel di lingkungan berbeda, jadi setiap model diprediksi dengan interpreternya
sendiri. Jalankan dari *checkout* yang memuat `runs/tesis/`, sesudah cabang ini digabung dan pohon
kerja bersih.

```bash
export PDHL_PYTHON_GB="../Pemodelan PDH-PDL/.venv/bin/python"   # Python 3.10 + LightGBM 4.7.0
export PDHL_PYTHON_LSTM=".venv/bin/python"                       # Python 3.13 + PyTorch 2.15.0
```

**Sebelum jalan pertama: segel ulang Kunci-2 LSTM.** Skrip `src/model/lstm/*.py` berubah sesudah
segel 27 Nov 2026 (hanya komentar dan pesan galat; bobot, scaler, τ, dan aturan keputusan tidak
berubah), sehingga segel lama tidak lagi lolos verifikasi. Hapus folder segel lama, lalu segel ulang
dari artefak yang sama:

```bash
chmod -R u+w runs/tesis/model/lstm/kunci_2 && rm -rf runs/tesis/model/lstm/kunci_2
PYTHONPATH=src .venv/bin/python -m model.lstm kunci-2 --config configs/tesis.json
```

Gladi pada jalan pertama membuktikan bahwa model dari segel baru mereproduksi prediksi 2024 yang
tersimpan.

**Jalan pertama (isi data uji tidak dibaca).** Menyegel Kunci-2 GB bila belum ada, memverifikasi
semua segel, menjalankan gladi, mencocokkan hash kunci uji, lalu berhenti.

```bash
PYTHONPATH=src .venv/bin/python -m model.evaluasi_uji jalankan --config configs/tesis.json
```

Periksa `runs/tesis/model/gradient_boosting/kunci_2/KUNCI-2_gb_beku.md` dan
`runs/tesis/eksekusi_uji/gladi/laporan_gladi.md`. Semua cek gladi harus `COCOK`.

**Jalan kedua (eksekusi tunggal).**

```bash
PYTHONPATH=src .venv/bin/python -m model.evaluasi_uji jalankan --config configs/tesis.json --buka-data-uji
```

Laporan ada di `runs/tesis/eksekusi_uji/evaluasi/laporan_evaluasi_uji.md`. Menjalankan perintah yang
sama lagi hanya memverifikasi segel beku dan membuat ulang evaluasi.

Pilihan lain:

| Pilihan | Guna |
| --- | --- |
| `--gladi` | Hanya gladi kalibrasi 2024. Tidak butuh pohon kerja bersih, tidak menyentuh kunci uji, tidak membuat segel. |
| `--alasan-ulang "..."` | Wajib bila pembukaan sebelumnya terputus sebelum beku. Alasannya dicatat di log. Bila prediksi sempat tercatat, sidik prediksi pada pengulangan harus sama persis; kalau tidak, *event* tidak dilabeli. |
| `--tanpa-acuan`, `--kunci-dir`, `--reference` | Hanya untuk gladi dan uji. Ditolak bersama `--buka-data-uji`. |
| `--python-gb`, `--python-lstm` | Interpreter pekerja; mengalahkan variabel lingkungan. |
| `segel-ketetapan` (tahap) | Menulis ulang `MANIFEST_KUNCI_1.json` sesudah berkas parameter Kunci-1 disunting. Ditolak bila Kunci-2 GB sudah disegel atau data uji sudah dibuka. |

Kunci-2 GB juga bisa disegel dan dicek terpisah:

```bash
PYTHONPATH=src python3 -m model.gradient_boosting kunci-2 --config configs/tesis.json
PYTHONPATH=src python3 -m model.gradient_boosting verifikasi-kunci-2 --config configs/tesis.json
```

Sesudah Kunci-2 GB disegel, 12 skrip `src/model/gradient_boosting/*.py` tidak boleh diubah lagi
(hash-nya tercatat di manifest), sama seperti 13 skrip LSTM. Kode `src/model/evaluasi_uji/` tidak
ikut disegel: *commit*-nya dicatat di log pembukaan dan di manifest berkas beku. *Commit* baru sesudah
segel tidak merusak segel.

**Batas penjagaan.** Aturan sekali jalan bertumpu pada `runs/tesis/eksekusi_uji/` (log dan folder
beku), yang tidak ikut git. Menghapus folder itu, atau memakai `--runs-dir` lain, tidak terdeteksi
oleh kode. Jangan menjalankan dua pembukaan bersamaan.

## 3. Alur eksekusi

```mermaid
flowchart TD
    A["Kunci-1<br/>cocok dengan manifest"] --> B["git bersih"]
    B --> C["Kunci-2 GB dan LSTM<br/>utuh dan konsisten"]
    C --> D["Gladi kalibrasi 2024<br/>cocok dengan artefak pemodelan"]
    D --> E["Hash kunci uji<br/>= manifest = acuan"]
    E --> F{"--buka-data-uji?"}
    F -- tidak --> G["Berhenti: data uji belum dibaca"]
    F -- ya --> H["Log: mulai"]
    H --> I["Baca kunci_uji/<br/>event valid + bar kontinu"]
    I --> J["Pekerja GB dan LSTM<br/>prediksi tanpa label"]
    J --> K["Log: sidik prediksi"]
    K --> L["Label triple barrier"]
    L --> M["beku/ hanya-baca + manifest"]
    M --> N["Evaluasi RQ1 dan RQ2<br/>dari berkas beku"]
    N --> O["Laporan, rekonsiliasi, gambar"]
```

**Mengapa dua pekerja.** `sum()` memberi bit terakhir yang berbeda di Python 3.10 dan 3.13, dan
pembulatan 10 desimal CSV adalah bagian dari alur beku setiap model (GB menilai fitur yang dibaca
ulang dari CSV; LSTM memutuskan dari peluang yang dibaca ulang dari CSV). Karena itu fitur, skor,
peluang, nilai harapan, dan rekomendasi dihitung di dalam pekerja model itu
(`_pekerja_gb.py`, `_pekerja_lstm.py`) dengan fungsi asli tahap pemodelan. Pekerja gagal bila versi
Python atau pustakanya berbeda dari catatan segel.

## 4. Keluaran

Semua di `runs/tesis/eksekusi_uji/`:

| Berkas | Isi |
| --- | --- |
| `log_pembukaan.jsonl` | Catatan tambah-saja: `mulai`, `prediksi_selesai`, `beku`, `evaluasi`, `gagal`. |
| `beku/prediksi_uji_beku.csv` | Satu baris per *event*: peluang GB, LSTM, B0, B1; nilai harapan; rekomendasi SM untuk setiap δ, S0, S1; label; R; ATR. |
| `beku/label_uji.csv` | Label lengkap, kolom sama dengan `labels_calib.csv`. |
| `beku/fitur_uji_gb.csv` | 15 fitur GB per *event*. |
| `beku/shap_uji_gb.csv` | Nilai SHAP per *event*, kelas, dan kolom fitur (skor mentah). |
| `beku/ringkasan_eksekusi.json` | Jumlah *event*, nilai kosong, lingkungan, hash segel, ringkasan SHAP dev. |
| `beku/MANIFEST_EKSEKUSI_UJI.json` | SHA-256 berkas beku, *commit*, hash semua segel. |
| `evaluasi/laporan_evaluasi_uji.md` | Laporan per RQ dan per model. |
| `evaluasi/evaluasi_uji_rekonsiliasi.json` | Semua angka laporan, terbaca mesin. |
| `evaluasi/gambar_*.png` | Gambar R1-1, R2-1, R2-2, dan S-1. |
| `gladi/` | Keluaran gladi kalibrasi 2024; bukan hasil penelitian. |

## 5. Isi laporan

| Bagian | KETETAPAN_PENELITIAN.md |
| --- | --- |
| Ringkasan putusan RQ1 dan RQ2 per model | §1, §6, §7 |
| Tabel R1-1: *log loss*, Brier, ECE per kelas; rincian PDH/PDL | §6 |
| Tabel R1-2: *D*0, *D*1, interval 95%, proporsi ulangan < 0, putusan | §6 |
| Tabel R1-3: matriks konfusi, *precision*/*recall*/F1, ROC-AUC, PR-AUC, *precision* rekomendasi *reversal* | §6 |
| Gambar R1-1: reliabilitas 2024 (sebelum/sesudah τ) dan data uji | §12 |
| Tabel R1-4: kestabilan *walk-forward* per tahun | §12 |
| Tabel R2-1: SM, S0, S1 per *spread*; ΔR̄ + interval; tafsir; putusan | §7 |
| Tabel R2-2: *spread* impas S* dan S*Δ | §7 |
| Gambar R2-1, R2-2; Tabel R2-5: R kumulatif dan kurva cakupan–kinerja δ | §12 |
| Tabel R2-3, R2-4: proporsi kelas per tahun, waktu hingga *barrier* | §12 |
| GB dan LSTM berdampingan (deskriptif) | §9 |
| Interpretasi GB (TreeSHAP) | §10 |
| Lampiran audit | §11 |

**Kriteria putusan.**

- RQ1 didukung untuk sebuah model bila batas atas interval 95% *D*k* < 0 terhadap B0 **dan** B1.
- RQ2 didukung pada *spread* *S* bila batas bawah interval 95% ΔR̄(*S*) > 0 terhadap S0 **dan** S1.
- Interval yang mencakup 0 berarti *tidak dapat disimpulkan*.
- Interval berasal dari *bootstrap* klaster mingguan: 2.000 ulangan, *seed* 20261117, satu matriks
  indeks untuk semua deret.

## 6. Gladi

`--gladi` menjalankan alur penuh dengan kalibrasi 2024 sebagai pengganti data uji dan mencocokkan
delapan hal dengan artefak tahap pemodelan:

| Cek | Acuan |
| --- | --- |
| Label | `data/labels_calib.csv` (teks identik) |
| Fitur GB | `features_calib.csv` (teks identik) |
| Skor, peluang, E, rekomendasi GB | `model_akhir_calib.csv` |
| Logit dan peluang LSTM | `calib_pred_lstm.csv` |
| E dan keputusan LSTM | `keputusan_calib_lstm.csv` |
| Metrik dan strategi GB | `model_akhir_rekonsiliasi.json` |
| Metrik LSTM | `kalibrasi_rekonsiliasi.json` |
| Interval *bootstrap* | `model/perbandingan/output/perbandingan_rekonsiliasi.json` (bila ada) |

Tujuh cek pertama wajib: bila acuannya tidak ada, gladi gagal dan data uji tidak dibuka. Cek interval
*bootstrap* boleh dilewati karena acuannya berasal dari perbandingan deskriptif di luar kedua jalur.

Pada gladi 28 November 2026 (salinan artefak tanpa `kunci_uji/`), kedelapan cek berstatus `COCOK`:
lima cek pertama identik per teks CSV, dan tiga cek angka berselisih relatif paling besar 1,2 × 10⁻¹¹.
Model yang dimuat ulang dari segel karena itu mereproduksi prediksi 2024 yang tersimpan.

Angka di laporan gladi bukan hasil penelitian: τ diestimasi pada data yang sama.

## 7. Uji

```bash
python3 -m unittest discover -s tests -v
```

| Berkas | Cakupan |
| --- | --- |
| `tests/test_uji_metrik.py` | *Bootstrap*, metrik peluang dan klasifikasi, metrik strategi; nilai hitung tangan dan uji silang dengan implementasi GB/LSTM. |
| `tests/test_uji_protokol.py` | Manifest Kunci-1, git, konsistensi segel, kunci uji, izin, pelabelan, pekerja, segel. |
| `tests/test_uji_eksekusi.py` | Evaluasi hitung tangan; dua-jalan ujung ke ujung pada run sintetis dengan pekerja palsu. |
| `tests/test_gb_kunci_2.py` | Segel Kunci-2 GB. |

Uji gladi data asli (`TestGladiDataAsli`) hanya berjalan bila `PDHL_RUNS_GLADI` menunjuk salinan
`runs/` yang Kunci-2 GB-nya sudah disegel dan kedua variabel `PDHL_PYTHON_*` diisi.

## 8. Yang tidak dikerjakan di sini

- Sensitivitas label (9 kombinasi) dan pembanding responden: hanya memakai data dev, ditunda
  (§13).
- Penjelasan SHAP lokal berbentuk kalimat, dan interpretasi LSTM.
- Pembaruan dokumen LSTM lama yang masih menyebut uji plasebo (tidak dipakai, §13).
