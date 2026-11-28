# Ketetapan Penelitian yang Berlaku

Dokumen ini memuat **keadaan akhir** semua ketetapan yang dikunci sebelum data uji dibuka, dalam satu
tempat. Kode dan laporan merujuk ke bagian dokumen ini.

Angkanya dibaca kode dari empat berkas ber-hash di `configs/kunci_1/` (Lampiran). Bila dokumen ini
dan berkas itu berbeda, berkas itu yang berlaku, dan dokumen ini harus diperbaiki.

## 1. Pertanyaan penelitian dan model

- **RQ1.** Apakah model mengestimasi peluang *reversal* dan *continuation* pada sentuhan PDH/PDL
  lebih baik daripada peluang dasar (B0) dan aturan heuristik *wick* penolakan (B1)?
- **RQ2.** Apakah seleksi sentuhan berdasarkan peluang model (SM) menghasilkan R bersih yang lebih
  baik setelah biaya *spread* daripada tanpa seleksi (S0) dan seleksi heuristik *wick* (S1)?

Dua model dikembangkan dan dinilai **setara**, dengan RQ, pembanding, kriteria, dan data yang sama:

| Model | Konfigurasi akhir | Masukan |
| --- | --- | --- |
| *Gradient boosting* (GB) | LightGBM `d2_n100_m50` | 15 fitur per *event* |
| LSTM | `L46_h32`, rata-rata 5 *seed* | sekuens 46 bar × 13 fitur |

RQ1 dan RQ2 diputus **per model**. Tidak ada model yang dipilih berdasarkan hasil uji, dan tidak ada
koreksi uji jamak antarmodel.

## 2. Data, *event*, dan label

- **Data:** XAUUSD H1. Pengembangan 2016–2023, kalibrasi 2024, uji tertutup 2025-01-02 s.d.
  2026-07-31 (341 *event* valid).
- ***Event*:** sentuhan pertama PDH atau PDL dalam satu sesi; keputusan pada penutupan *candle*
  sentuhan (*k* = 0).
- **Label:** *triple barrier* dengan *a* = 2, *b* = 1 (kelipatan ATR(14) H1), *T* = 8 *candle*.
  Target tersentuh lebih dahulu → *Reversal*; *stop* tersentuh, termasuk bersamaan dengan target →
  *Continuation*; tidak ada yang tersentuh → Netral. Urutan kelas: [Reversal, Continuation, Netral].
- **Satuan R:** *Reversal* (+*a*/*b*, −1), *Continuation* (−1, +*b*/*a*), Netral dinilai pada
  penutupan *candle* ke-*T*; tidak bertransaksi = 0.
- ***Purging*:** *event* yang jendela labelnya melewati akhir bagiannya dikeluarkan dari bagian itu,
  dan jumlahnya dilaporkan. Pada data uji jumlah ini diharapkan 0.

## 3. Fitur

**GB, 15 fitur *point-in-time*:**

| No. | Kolom | Isi |
| --- | --- | --- |
| 1–12 | `f01`–`f12` | Fitur dasar: jenis level, rentang hari sebelumnya, jarak level ke *open* sesi, sesi, hari, rezim volatilitas, momentum pendekatan, waktu sejak *open* sesi, posisi *close*, penetrasi, jarak EMA50, *return* minggu |
| 13 | `f13_wick_penolakan` | *Wick* searah *reversal* / (*high* − *low*) *candle* sentuhan; 0 bila *high* = *low* |
| 14 | `f14_cmf21_d` | *Chaikin Money Flow* 21 bar sampai bar keputusan, bertanda *d* |
| 15 | `f15_pe48` | *Permutation entropy* ternormalisasi atas 48 *log return*, orde 3, tunda 1; tidak bertanda *d* |

f04 (sesi) dan f05 (hari) dikodekan *one-hot*. Parameter terbaca mesin: `kunci_1_fitur.json`.

**LSTM, 13 fitur per bar:** jarak ke level, badan, rentang, dua *wick*, jarak EMA50, rezim
volatilitas, volume relatif per jam, jam dan hari (sin/cos), jeda antarbar. Jarak harga dibagi ATR bar
keputusan; fitur non-siklik distandarkan dengan statistik 85% awal data pengembangan.

## 4. Pembanding dan strategi

- **B0:** frekuensi kelas pada data pengembangan.
- **B1:** frekuensi kelas pada data pengembangan, dipisah menurut f13 ≥ 2/3. Sel yang kehilangan
  salah satu kelas diberi koreksi Laplace (+1 per kelas).
- **S0:** semua sentuhan diambil sebagai *reversal*.
- **S1:** *reversal* bila f13 ≥ 2/3, selain itu abstain.
- **SM:** aturan keputusan model (§5).

B0, B1, S0, dan S1 sama untuk kedua model.

## 5. Kalibrasi dan aturan keputusan

- **Kalibrasi:** *temperature scaling*, *p* = softmax(*z*/τ); τ meminimalkan *log loss* 2024, dicari
  dengan *golden-section* pada [0,05; 20]. B0 dan B1 tidak dikalibrasi.
- **Nilai harapan (R):** E(rev) = *p*rev·*a*/*b* − *p*cont + *p*net·*m*rev;
  E(cont) = *p*cont·*b*/*a* − *p*rev + *p*net·*m*cont. *m*rev dan *m*cont adalah rata-rata R pada
  *event* Netral data pengembangan.
- **Rekomendasi:** aksi dengan nilai harapan tertinggi bila ≥ δ; selain itu abstain.
- **δ = 0,1R**, ditetapkan lebih dahulu tanpa disetel pada data. Grid δ {0; 0,1; 0,2; 0,3}R hanya
  untuk kurva cakupan–kinerja.

## 6. RQ1: kualitas estimasi peluang

- **Metrik utama:** *log loss*, ℓ = −ln *p*(label), logaritma natural; peluang dipotong ke
  [10⁻¹⁵, 1] lalu dinormalkan ulang.
- **Selisih berpasangan:** *D*k* = rata-rata (ℓ model − ℓ B*k*) pada *event* uji yang sama, untuk
  B0 dan B1. Negatif berarti model lebih baik.
- **Kriteria:** RQ1 didukung bila batas atas interval 95% *D*k* < 0 untuk **B0 dan B1**
  (kerangka *intersection–union*; tanpa koreksi uji jamak antarpembanding).
- **Pendukung probabilistik:** Brier multikelas; ECE per kelas (satu-lawan-semua, 10 bin selebar
  0,1); diagram reliabilitas; rincian PDH/PDL.
- **Pendukung klasifikasi** (kelas prediksi = *argmax*): matriks konfusi 3×3; *precision*, *recall*,
  F1 per kelas dan *macro*-F1; ROC-AUC dan PR-AUC satu-lawan-semua; *precision* rekomendasi
  *reversal* dibandingkan titik impas *b*/(*a* + *b*) = 1/3. Tidak ada putusan yang bergantung
  padanya.

## 7. RQ2: hasil seleksi sesudah biaya

- **Ukuran utama:** rata-rata R bersih per *event*, abstain dihitung 0.
- **Biaya:** R bersih = R − *S*·*c*, dengan *c* = 1/(*b*·ATR) untuk *reversal*, 1/(*a*·ATR) untuk
  *continuation*, 0 untuk abstain. ATR = ATR *event*.
- **Grid *spread*:** *S* ∈ {0; 0,15; 0,25; 0,35; 0,50; 1,00} USD per oz.
- **Selisih:** ΔR̄(*S*) untuk SM − S0 dan SM − S1, dengan interval 95%.

| Interval 95% ΔR̄(*S*) | Tafsir |
| --- | --- |
| Batas bawah > 0 | SM lebih baik |
| Batas atas < 0 | SM lebih buruk |
| Mencakup 0 | Tidak dapat disimpulkan |

- **Kriteria:** RQ2 didukung pada *spread* *S* hanya bila SM lebih baik daripada S0 **dan** S1 pada
  *S* itu. Grid *spread* adalah analisis sensitivitas atas satu hipotesis, tanpa koreksi uji jamak.
- **Deskriptif:** R bersih per transaksi, cakupan, jumlah transaksi, R kumulatif, *maximum drawdown*.
- ***Spread* impas:** *S** = Σ R / Σ *c*; bila Σ R ≤ 0, strategi tidak impas. Untuk selisih,
  *S**Δ = ΔR̄(0) / Δc̄.
- Tidak ada klaim profitabilitas di luar periode uji.

## 8. *Bootstrap*

- **Klaster:** minggu kalender, yaitu Senin dari `session_date`; minggu diurutkan naik.
- **Ulangan:** 2.000, *seed* 20261117, `random.Random`; setiap ulangan menarik *n*minggu kali
  `randrange(n_minggu)`.
- **Statistik:** rata-rata per *event* pada setiap ulangan.
- **Indeks bersama:** satu matriks indeks untuk kedua model, kedua RQ, dan semua *spread*.
- **Interval:** persentil 2,5–97,5 dengan interpolasi linear. Interval 97,5% dilaporkan sebagai
  keterangan sensitivitas.
- **Penjumlahan:** `math.fsum`.

## 9. GB dan LSTM berdampingan

Dilaporkan secara deskriptif dengan *bootstrap* yang sama: selisih *log loss* LSTM − GB, selisih R
bersih SM GB − SM LSTM pada setiap *S*, dan matriks kesepakatan rekomendasi. Tafsirnya tiga arah
seperti §7. Perbandingan ini tidak mengubah putusan RQ1 maupun RQ2.

## 10. Konvensi metrik pendukung

- **Seri *argmax*:** dimenangkan kelas yang lebih dulu pada urutan kelas.
- **Penyebut nol:** F1 dihitung 0; *precision* dan *recall* dilaporkan kosong.
- **ROC-AUC:** Mann–Whitney dengan peringkat rata-rata untuk skor seri.
- **PR-AUC:** *average precision*, ambang pada setiap nilai skor berbeda; acuannya prevalensi.
- **Urutan *event*** untuk R kumulatif: `decision_ts_ny`, lalu `event_id`.
- ***Maximum drawdown*:** penurunan terbesar R bersih kumulatif dari puncak sebelumnya, titik awal 0.
- **Gambar R kumulatif:** pada *S* = 0 dan *S* = 0,25.
- **SHAP (GB):** `pred_contrib` LightGBM atas skor mentah per kelas, satuan skor mentah. Ringkasan
  global = rata-rata |SHAP| pada data pengembangan, *one-hot* dijumlahkan per fitur asal. LSTM tidak
  diinterpretasi.

## 11. Eksekusi tunggal data uji

- **Dua jalan.** Jalan pertama menyegel Kunci-2 GB, memverifikasi semua segel, dan menjalankan gladi
  tanpa membaca isi data uji. Data uji dibuka pada pemanggilan berikutnya dengan bendera eksplisit.
- **Segel.** Model, τ, *m*rev, *m*cont, δ, dan pembanding setiap model dibekukan sebagai Kunci-2
  sebelum data uji dibuka.
- **Alur beku per model.** Setiap model diprediksi dengan interpreter tempat modelnya disegel,
  termasuk pembulatan 10 desimal berkas antara, dan memakai *m* dari segelnya sendiri.
- **Gladi.** Alur yang sama pada kalibrasi 2024 harus mereproduksi artefak tahap pemodelan (identik
  per teks CSV atau berselisih ≤ 10⁻⁹). Bila tidak, atau acuannya tidak ada, data uji tidak dibuka.
  Hanya pencocokan interval *bootstrap* yang boleh dilewati.
- **Prediksi sebelum label.** SHA-256 prediksi dicatat di log sebelum *event* dilabeli.
- **Nilai kosong.** GB meneruskan NaN ke LightGBM, yang oleh model akhir diperlakukan sama dengan 0.
  Bila sekuens LSTM tidak dapat dihitung, eksekusi berhenti sebelum pelabelan.
- **Berkas beku.** Prediksi, label, fitur GB, dan SHAP ditulis sekali, hanya-baca, 10 desimal.
  Seluruh evaluasi hanya membaca berkas beku; prediksi tidak pernah dihitung ulang.
- **Pembukaan terputus.** Pengulangan hanya dengan alasan tertulis di log; sidik prediksi harus sama
  dengan yang sudah tercatat.
- **Kode dan acuan.** `src/`, `configs/`, `references/`, dan `pyproject.toml` harus sudah
  di-*commit*.
- **Hash skrip `pdhl_data/events.py`.** Manifest kunci uji mencatat
  `f9d9f6a7d28032fd910a477d51d379a460cc2ee25d590097f480c343065af3c6`, sedangkan kode sekarang
  `1c8f7196ef4597c564082643b5cb7440dc5247b4e3e60ae22404e2ccb53dfeb7` (kunci dibuat dari pohon kerja
  yang belum di-*commit*). Tepat pasangan ini diterima; hash ketiga berkas uji tetap wajib cocok
  dengan manifest dan `references/tesis.json`.

## 12. Keluaran yang dilaporkan

| Keluaran | Isi |
| --- | --- |
| Tabel R1-1 | *Log loss*, Brier, ECE per kelas untuk model, B0, B1; rincian PDH/PDL |
| Tabel R1-2 | *D*0, *D*1, interval 95%, proporsi ulangan < 0, putusan RQ1 |
| Tabel R1-3 | Metrik klasifikasi pendukung |
| Gambar R1-1 | Reliabilitas 2024 (sebelum/sesudah τ) dan data uji |
| Tabel R1-4 | Kestabilan *walk-forward* per tahun (pengembangan) |
| Tabel R2-1 | SM, S0, S1 per *spread*; ΔR̄ + interval; tafsir; putusan RQ2 |
| Tabel R2-2 | *S** setiap strategi dan *S**Δ |
| Gambar R2-1, R2-2 | R kumulatif; kurva cakupan–kinerja δ |
| Tabel R2-3, R2-4 | Proporsi kelas per tahun; waktu hingga *barrier* |

## 13. Yang tidak dikerjakan

- **Ditunda** (hanya memakai data pengembangan): sensitivitas label *a* ∈ {1,5; 2; 3} ×
  *T* ∈ {4; 8; 12}, dan pembanding responden.
- **Tidak dipakai:** pembanding regresi logistik (B2), uji level plasebo, evaluasi pengguna, fitur
  *engulfing* dan volume relatif.

## Lampiran: berkas parameter

Angka di dokumen ini dibaca kode dari `configs/kunci_1/`. `MANIFEST_KUNCI_1.json` mencatat SHA-256
keempat berkas; kode menolak berjalan bila ada yang berbeda, dan kedua segel Kunci-2 mencatat hash
manifest itu.

| Berkas | Isi | Bagian |
| --- | --- | --- |
| `kunci_1.json` | Label: *a*, *b*, *T*, *k* | §2 |
| `kunci_1_fitur.json` | Fitur 13–15 dan aturan B1 | §3, §4 |
| `kunci_1_analisis.json` | RQ1, RQ2, *bootstrap*, teknis LightGBM, analisis yang ditunda | §5–§8, §13 |
| `kunci_1_eksekusi.json` | Dua model, konvensi metrik, pelaksanaan eksekusi tunggal | §1, §9–§11 |

Berkas boleh disunting sampai Kunci-2 GB disegel; sesudah menyunting, jalankan
`python -m model.evaluasi_uji segel-ketetapan --config configs/tesis.json` untuk menulis ulang
manifestnya. Sesudah Kunci-2 disegel, berkas ini tidak boleh berubah.

**Riwayat.** Ketetapan ini semula tersebar di naskah bertanggal 7, 17, 25, dan 28 November 2026
dengan rantai manifest sendiri. Naskah dan manifest asli itu tersimpan di riwayat git pada tag
`kunci-1-arsip-2026-11-28`, dibuat sebelum data uji dibuka.
