# Diagnosis: fitur atau kapasitas model? (dev 2016–2023, fitur blok A, deskriptif)

Pertanyaan: apakah arah (Reversal vs Continuation) gagal terbaca karena fiturnya tidak membawa
informasi, atau karena modelnya kurang fleksibel atau overfit? Data yang dipakai hanya dev
2016–2023. Validasi memakai walk-forward 2019–2023, dengan data latih semua tahun sebelumnya.

## 1. Model makin fleksibel, dengan kontrol label diacak

AUC latih yang tinggi **tidak** membuktikan ada informasi. Model yang cukup fleksibel bisa
menghafal derau. Karena itu setiap model juga dilatih dengan label latih **diacak** (5 kali). Kalau
AUC latih dengan label asli sama dengan AUC latih dengan label acak, AUC latih itu murni hafalan.

| Model | Latih (asli) | Latih (acak) | Validasi (asli) | Validasi (acak) |
|---|---|---|---|---|
| **Reversal vs Continuation** | | | | |
| LGBM model A (kedalaman 2) | 0,782 | 0,772 | 0,533 | 0,512 |
| LGBM sedang (kedalaman 6) | 1,000 | 1,000 | 0,519 | 0,514 |
| RF teregularisasi (min 20/daun) | 0,893 | 0,915 | 0,532 | 0,498 |
| LGBM sangat fleksibel (255 daun, tanpa regularisasi) | 1,000 | 1,000 | 0,475 | 0,501 |
| RF penuh (pohon tanpa batas) | 1,000 | 1,000 | 0,516 | 0,497 |
| LDA (linier) | 0,592 | 0,575 (p95 0,596) | 0,520 | – |
| **Netral vs lainnya (kontrol positif)** | | | | |
| LGBM model A | 0,814 | 0,771 | **0,740** | 0,506 |
| LGBM sedang | 1,000 | 1,000 | 0,685 | 0,503 |
| RF teregularisasi | 0,882 | 0,937 | **0,740** | 0,517 |
| LGBM sangat fleksibel | 1,000 | 1,000 | 0,674 | 0,502 |
| RF penuh | 1,000 | 1,000 | 0,720 | 0,527 |
| LDA | 0,727 | – | 0,733 | – |

![Kapasitas](kapasitas_latih_vs_validasi.png)

Bacaan:

- **AUC latih 1,000 juga muncul dengan label acak.** Kenaikan AUC latih tidak menunjukkan informasi
  sama sekali; itu hafalan. Uji "lihat AUC di data train" tidak bisa membedakan fitur yang tidak
  informatif dari overfitting.
- **Ukuran yang benar adalah AUC validasi dibanding validasi label acak.**
  - Arah: AUC validasi 0,48–0,53 di semua model. Dengan label acak 0,50–0,51. Selisihnya 0,00–0,03.
  - Netral: AUC validasi 0,67–0,74, jauh di atas versi label acak (0,50–0,53).
- **Model fleksibel tidak membantu arah.** Validasinya malah turun (0,475 di LGBM tanpa
  regularisasi). Kalau masalahnya kapasitas, AUC validasi seharusnya naik ketika model diberi
  kelonggaran. Yang terjadi di Netral sama: model paling sederhana justru yang terbaik.
- **Pada model A (kedalaman 2), AUC latih arah hampir sama dengan versi acak** (0,782 lawan 0,772).
  Untuk Netral selisihnya jauh lebih besar (0,814 lawan 0,771). Bahkan di data latih, fitur
  hampir tidak memuat pola arah yang bisa dipelajari.

## 2. Proyeksi PCA, t-SNE, dan LDA

![Proyeksi](proyeksi_pca_tsne_lda.png)

- **PCA dan t-SNE:** titik Reversal dan Continuation bercampur rata di setiap wilayah. Gugus-gugus
  di t-SNE terbentuk oleh fitur kategori sesi × hari, bukan oleh kelas. Di dalam setiap gugus,
  biru dan oranye tercampur.
- **Netral berbeda:** titik hijau terkumpul di gugus tertentu (sesi tertentu) dan di satu sisi
  PCA.
- **LDA**, pemisah linier terbaik yang dipasang di seluruh data:
  - Arah: AUC 0,592, masih di rentang yang bisa dicapai dengan label acak (rata-rata 0,575, p95
    0,596). Di walk-forward turun ke 0,520.
  - Netral: AUC in-sample 0,727 dan walk-forward 0,733. Pemisahannya nyata dan bertahan di luar
    sampel.
- **kNN (25 tetangga di ruang fitur asli):** AUC arah 0,488, AUC Netral 0,656. Tetangga terdekat
  sebuah event Reversal tidak lebih sering Reversal daripada rata-rata.
- **UMAP** (n_neighbors 30, min_dist 0,1), dua versi:

  | Versi | AUC kNN arah | AUC kNN Netral |
  |---|---|---|
  | Semua kolom blok A | 0,466 | 0,644 |
  | Kolom numerik saja (tanpa sesi/hari) | 0,508 | 0,616 |

  ![UMAP](umap.png)

  Dengan semua kolom, UMAP juga membentuk gugus menurut sesi × hari. Tanpa kolom kategori, UMAP
  membentuk dua wilayah besar. Di kedua versi, Reversal dan Continuation tetap tercampur rata,
  sedangkan Netral lebih padat di bagian tertentu.

## 3. Kesimpulan

Dengan fitur blok A, **masalahnya ada di fitur, bukan di kapasitas model**:

- Model paling sederhana sampai paling fleksibel (LightGBM, Random Forest, LDA, kNN) sama-sama
  memberi AUC validasi arah sekitar 0,5, setara dengan label acak.
- Pipeline, fitur, dan model yang sama mampu membaca Netral (0,67–0,74). Jadi kegagalan ini bukan
  karena cara pengujiannya.

## Skrip

Di folder `skrip/`:

| Skrip | Isi | Venv |
|---|---|---|
| `data_diag.py` | Data bersama | – |
| `kapasitas.py ... lgbm` | Tangga kapasitas LightGBM | `Pemodelan PDH-PDL/.venv` |
| `kapasitas.py ... rf` | Random Forest | `.venv-logreg`, scikit-learn |
| `proyeksi.py` | PCA, t-SNE, LDA, kNN | `.venv-logreg` |
| `gambar_diag.py` | Gambar | `Pemodelan PDH-PDL/.venv` |
| `umap_diag.py` | UMAP dan kNN di ruang UMAP | venv terpisah dengan umap-learn 0.6.0, scikit-learn 1.9.1, matplotlib |

Angkanya ada di `hasil/`. Baseline LDA dengan label acak dan LDA walk-forward dihitung terpisah
(50 pengacakan, seed 5) dan angkanya dicatat di tabel di atas.

## 4. Tuning bersarang untuk arah (1 Desember 2026, ditulis sebelum dijalankan)

Permintaan peneliti: buang fitur derau, ganti model, atau tuning. Pembuangan fitur sudah dikerjakan
(eliminasi mundur, S\* 15 kolom, setara A). Penggantian model juga sudah (Bagian 1: LightGBM 3
tingkat, Random Forest, LDA, kNN; tesis juga punya LSTM dan regresi logistik). Yang belum ada adalah
**pencarian hiperparameter khusus untuk arah dengan validasi bersarang**. Itu yang diuji di sini.

| Hal | Isi |
|---|---|
| Tugas | Biner Reversal vs Continuation (Netral dikeluarkan), dev 2016–2023 |
| Himpunan fitur | A (17); S\* (15, hasil eliminasi mundur); SEMUA = A + MS + seluruh calon AB/LK/VO/AP/MT/WF (yang kosong menjadi NaN) |
| Model | LightGBM biner, 40 konfigurasi acak (seed 7): num_leaves 4–63, learning rate 0,01–0,1, pohon 100–800, min data per daun 10–200, feature_fraction 0,5–1, lambda_l2 0–10 |
| Lingkar dalam (memilih) | Tahun validasi 2019, 2020, 2021 (latih semua tahun dev sebelumnya). Konfigurasi dipilih dengan rata-rata AUC arah terbesar |
| Lingkar luar (menilai) | Konfigurasi terpilih dinilai di 2022 dan 2023 (walk-forward) dan di 2024 (latih 2016–2023). Data uji tidak dibuka |
| Kontrol | (a) Konfigurasi model A (kedalaman 2, 100 pohon, min 50/daun) dinilai di lingkar luar yang sama. (b) Pencarian yang sama diulang dengan label diacak (5 kali, himpunan SEMUA), untuk melihat AUC dalam terbaik yang bisa didapat dari derau |
| Bacaan | Tuning dianggap menolong arah bila AUC luar (2022–2023 gabungan **dan** 2024) > 0,55 **dan** lebih tinggi daripada konfigurasi model A |

**Dugaan:** AUC dalam terbaik terlihat lebih tinggi (0,55–0,57), tetapi setara dengan hasil pencarian
pada label acak. AUC luar kembali ke sekitar 0,50–0,53, dan tidak ada himpunan yang lolos bacaan.

### Hasil tuning bersarang

Skrip `skrip/tuning_bersarang.py`, angka di `hasil/tuning_bersarang.json`. Waktu jalan 5,5 menit.

| Himpunan | Kolom | AUC dalam (2019–21): tuning terbaik | AUC dalam: konfigurasi model A | AUC luar 2022–23: tuning | AUC luar 2022–23: model A | AUC 2024: tuning | AUC 2024: model A | Lolos? |
|---|---|---|---|---|---|---|---|---|
| A | 17 | 0,548 | 0,534 | 0,506 | 0,539 | 0,570 | 0,611 | tidak |
| S\* | 15 | 0,551 | 0,511 | 0,500 | 0,571 | 0,553 | 0,596 | tidak |
| SEMUA | 52 | 0,564 | 0,532 | 0,565 | 0,562 | 0,574 | 0,603 | tidak |

Pencarian yang sama dengan label diacak (himpunan SEMUA, 5 kali) menghasilkan AUC dalam terbaik
0,465–0,529.

**Bacaan:**

1. **Tuning menaikkan AUC di tahun yang dipakai memilih** (0,534 → 0,548 untuk A; 0,532 → 0,564 untuk
   SEMUA). Kenaikan itu **tidak bertahan** di tahun yang tidak dipakai memilih. Di 2022–2023 dan 2024,
   konfigurasi hasil tuning hampir selalu **lebih buruk** daripada konfigurasi model A yang sederhana
   (kedalaman 2, 100 pohon). Ini pola klasik overfitting pada proses pencarian.
2. **Tidak ada himpunan yang lolos bacaan.** SEMUA hasil tuning hanya unggul tipis atas konfigurasi
   model A di 2022–2023 (0,565 lawan 0,562), tetapi kalah di 2024 (0,574 lawan 0,603).
3. **AUC dalam terbaik pada label asli (0,548–0,564) di atas pencarian label acak (≤ 0,529).** Jadi
   ada sedikit struktur arah di tahun 2019–2021. Namun struktur itu tidak memberi keunggulan yang
   konsisten di tahun lain.
4. **AUC 2024 dengan konfigurasi model A (0,60–0,61) lebih tinggi daripada di tahun lain.** Ini
   sejalan dengan temuan sebelumnya bahwa 2024 tahun yang "ramah reversal". Di data uji 2025–2026, AUC
   arah model A turun ke 0,48.

**Kesimpulan:** membuang fitur, mengganti model, maupun tuning hiperparameter dengan validasi bersarang
tidak menghasilkan model arah yang lebih baik daripada konfigurasi sederhana model A. Batasnya ada
di informasi dalam fitur, bukan di model atau pengaturannya. Dugaan sebelum dijalankan sesuai.
