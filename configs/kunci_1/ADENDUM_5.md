# Kunci-1, Adendum 5: Evaluasi Dua Model pada Data Uji dan Rincian Eksekusi Tunggal

**Tanggal:** 28 November 2026, sebelum Kunci-2 *gradient boosting* dan sebelum data uji dibuka
**Dasar:**

- Keputusan peneliti 28 November 2026: *gradient boosting* (GB) dan LSTM sama-sama dievaluasi pada data uji.
- Pemeriksaan kode dan artefak sebelum eksekusi tunggal (28 November 2026).

**Parameter terbaca mesin:** `kunci_1_adendum_5.json`
**Integritas:** `MANIFEST_KUNCI_1_ADENDUM_5.json`. Manifest lama dan kesembilan berkas sebelumnya tidak diubah.

Adendum ini **tidak** mengubah:

- parameter label, 15 fitur GB, 13 fitur sekuensial LSTM, dan aturan B1;
- model akhir, τ, *m*rev, *m*cont, dan δ kedua model;
- metrik utama, kriteria RQ1 dan RQ2, pembanding B0/B1, strategi S0/S1;
- grid *spread*, grid δ, jumlah ulangan dan *seed* *bootstrap*.

Yang berubah hanya **model mana yang dievaluasi** (§1–§2). Sisanya (§3–§7) menetapkan rincian pelaksanaan yang belum ditentukan `RENCANA_ANALISIS_RQ2.md` dan `ADENDUM_3.md`, agar tidak ada pilihan yang dibuat sesudah hasil uji terlihat. Bila isi adendum ini bertentangan dengan `ADENDUM_3.md` §2.7, adendum ini yang berlaku.

## 1. GB dan LSTM dievaluasi dengan kriteria yang sama

`ADENDUM_3.md` §2.7 ("Perbandingan *gradient boosting* vs LSTM tidak dipakai") **dicabut**.

- Kedua model akhir dijalankan pada data uji dalam **satu** eksekusi tunggal: GB `d2_n100_m50` dan LSTM `L46_h32`, masing-masing dari segel Kunci-2-nya.
- RQ1 dan RQ2 diputus **per model**, dengan kriteria `ADENDUM_3.md` §2.1 dan §2.4 tanpa perubahan. Pembanding B0 dan B1 serta strategi S0 dan S1 sama untuk kedua model.
- Hasil dilaporkan berdampingan. **Tidak ada model yang dipilih sebagai "model akhir" berdasarkan hasil uji.**
- **Tidak ada koreksi uji jamak** antarmodel: setiap model adalah klaim tersendiri atas pertanyaan yang sama. Sebagai keterangan, interval 97,5% dilaporkan di samping interval 95% untuk memperlihatkan apakah putusan RQ1 bertahan bila kedua model diperlakukan sebagai satu keluarga uji. Putusan tetap memakai interval 95%.
- Bila putusan kedua model berbeda, keduanya dilaporkan apa adanya.

## 2. Perbandingan GB vs LSTM bersifat deskriptif

Dilaporkan, dengan *bootstrap* klaster mingguan yang sama:

- selisih *log loss* berpasangan LSTM − GB;
- selisih R bersih per *event* SM GB − SM LSTM pada setiap *S*;
- matriks kesepakatan rekomendasi SM kedua model (δ = 0,1R).

Tafsir intervalnya mengikuti tiga arah `ADENDUM_3.md` §2.4 (lebih baik, lebih buruk, tidak dapat disimpulkan). Perbandingan ini **tidak mengubah putusan RQ1 maupun RQ2**.

## 3. Rincian *bootstrap*

`RENCANA_ANALISIS_RQ2.md` §2.2 menetapkan klaster, jumlah ulangan, *seed*, statistik, dan interval. Yang ditetapkan di sini:

- **Klaster:** Senin dari `session_date` setiap *event*. Minggu diurutkan naik.
- **Pembangkit:** `random.Random(20261117)` (Python, Mersenne Twister). Ulangan dibangkitkan berurutan; setiap ulangan menarik *n*minggu kali `randrange(n_minggu)`.
- **Indeks bersama:** satu matriks indeks dipakai untuk semua deret: kedua model, *D*0, *D*1, semua selisih R bersih pada semua *S*, dan selisih GB vs LSTM.
- **Kuantil:** persentil dengan interpolasi linear.
- **Penjumlahan:** `math.fsum`, agar hasil sama di semua versi Python.

Skema ini sama dengan yang dipakai perbandingan deskriptif 27 November 2026 pada data pengembangan dan kalibrasi.

## 4. Pengecualian hash skrip pada manifest kunci uji

`MANIFEST_KUNCI_UJI.json` (24 November 2026) mencatat SHA-256 lima skrip *pipeline*. Empat cocok dengan kode sekarang. Satu tidak:

| Skrip | Hash di manifest | Hash kode sekarang |
| --- | --- | --- |
| `pdhl_data/events.py` | `f9d9f6a7d28032fd910a477d51d379a460cc2ee25d590097f480c343065af3c6` | `1c8f7196ef4597c564082643b5cb7440dc5247b4e3e60ae22404e2ccb53dfeb7` |

**Sebab.** Kunci uji ditulis dari pohon kerja yang belum di-*commit* (manifest mencatat `ada_perubahan_belum_commit: true`), sehingga versi `events.py` saat itu tidak tersimpan di git.

**Mengapa diterima.** Yang dijaga kunci uji adalah isi data, bukan teks skrip. SHA-256 ketiga berkas uji di manifest sama dengan `references/tesis.json`, dan acuan itu direproduksi dari data mentah oleh kode sekarang (`tests/test_reproduksi.py`).

**Ketetapan.** Eksekusi tunggal menerima **tepat** pasangan hash di atas untuk `pdhl_data/events.py`. Selisih hash skrip lain, atau hash lain untuk skrip ini, menghentikan eksekusi. Hash ketiga berkas uji tetap wajib cocok dengan manifest dan acuan.

## 5. Nilai kosong

- **GB:** nilai fitur kosong pada data uji diteruskan ke LightGBM sebagai NaN (`RENCANA_ANALISIS_RQ2.md` §5). Jumlahnya dilaporkan. Data latih tidak punya nilai kosong, sehingga model akhir memperlakukan NaN sama dengan 0: pada 227 *event* kalibrasi 2024, skor mentah dengan satu fitur diganti NaN identik dengan skor saat fitur itu diganti 0 (diperiksa 28 November 2026 untuk f06, f07, f11, f14, dan f15). Menurut riwayat bar yang tersedia, jumlah nilai kosong pada data uji diharapkan 0.
- **LSTM:** tidak ada aturan pengisian. Bila sekuens sebuah *event* tidak dapat dihitung, eksekusi berhenti **sebelum pelabelan**, yaitu sebelum ada label uji yang terlihat. Penanganannya diputuskan lewat adendum baru.
- *Event* yang jendela labelnya melewati akhir data dikeluarkan dan jumlahnya dilaporkan (`RENCANA_ANALISIS_RQ2.md` §1). Menurut aturan validitas *event*, jumlah ini diharapkan 0.

## 6. Konvensi metrik pendukung

Tidak ada putusan yang bergantung pada butir di bawah.

- **Kelas prediksi:** *argmax*; seri dimenangkan kelas yang lebih dulu pada urutan [Reversal, Continuation, Netral].
- ***Precision*, *recall*, F1:** F1 dengan penyebut nol dihitung 0, dan *macro*-F1 adalah rata-rata sederhana tiga kelas. *Precision* atau *recall* dengan penyebut nol dilaporkan kosong (–).
- **ROC-AUC:** satu-lawan-semua, statistik Mann–Whitney dengan peringkat rata-rata untuk skor seri.
- **PR-AUC:** *average precision*, ambang pada setiap nilai skor yang berbeda; acuannya prevalensi kelas.
- **B0 dan B1** ikut ditampilkan pada tabel metrik klasifikasi.
- **Rincian PDH/PDL:** *log loss*, Brier, dan ECE.
- **Urutan *event*** untuk R kumulatif: `decision_ts_ny`, lalu `event_id`.
- ***Maximum drawdown*:** penurunan terbesar R bersih kumulatif dari puncak sebelumnya, dengan titik awal 0; dilaporkan pada setiap *S*.
- **Gambar R kumulatif:** pada *S* = 0 dan *S* = 0,25 USD per oz.
- **Kurva cakupan–kinerja δ:** pada setiap *S* di grid.
- ***S** tanpa transaksi (Σ *c* = 0):** dilaporkan "tanpa transaksi".
- ***S**Δ:** dilaporkan bersama tanda ΔR̄(0) dan Δc̄ serta arah keunggulannya.
- **SHAP (GB):** TreeSHAP bawaan LightGBM (`pred_contrib`) atas skor mentah setiap kelas, satuan skor mentah (tidak dibagi τ). Ringkasan global: rata-rata |SHAP| pada data dev, dengan kolom *one-hot* dijumlahkan per fitur asal. Plot ketergantungan: f13 terhadap kelas *Reversal*, dengan garis bantu 2/3. Penjelasan lokal berbentuk kalimat tidak dibuat. LSTM tidak diinterpretasi.

## 7. Pelaksanaan eksekusi tunggal

- **Alur beku per model.** Setiap model diprediksi dengan interpreter tempat modelnya disegel, mengikuti alur tahap pemodelannya, termasuk pembulatan 10 desimal pada berkas antara: GB menilai fitur yang dibaca ulang dari teks CSV; LSTM memutuskan dari peluang yang dibaca ulang dari teks CSV. Setiap model memakai *m*rev dan *m*cont dari segelnya sendiri. Versi Python dan pustaka harus sama dengan catatan segel.
- **Dua jalan.** Perintah eksekusi dijalankan dua kali. Jalan pertama menyegel Kunci-2 GB, memverifikasi semua segel, dan menjalankan gladi, tanpa membaca isi data uji. Data uji baru dibuka pada pemanggilan berikutnya dengan bendera eksplisit, sesudah segel dan laporan gladi sempat diperiksa.
- **Gladi.** Sebelum data uji dibuka, alur yang sama dijalankan pada kalibrasi 2024 dan dicocokkan dengan artefak tahap pemodelan: label, fitur, skor, peluang, nilai harapan, keputusan, metrik, dan interval *bootstrap*. Cocok berarti identik per teks CSV atau berselisih ≤ 10⁻⁹. Bila ada yang di luar itu, atau artefak acuannya tidak ada, data uji tidak dibuka. Satu-satunya pencocokan yang boleh dilewati adalah interval *bootstrap*, karena acuannya berasal dari perbandingan deskriptif 27 November 2026 di luar kedua jalur pemodelan.
- **Prediksi sebelum label.** Kedua model memprediksi tanpa menerima label. SHA-256 prediksi dicatat di log sebelum *event* dilabeli.
- **Berkas beku.** Prediksi, label, fitur GB, dan nilai SHAP ditulis sekali, hanya-baca, dengan manifest SHA-256. Nilai disimpan dengan 10 desimal. **Seluruh evaluasi hanya membaca berkas beku.**
- **Sekali jalan.** Sesudah berkas beku ada, prediksi tidak pernah dihitung ulang. Evaluasi boleh dibuat ulang dari berkas beku; setiap pengulangan dicatat di log.
- **Pembukaan terputus.** Bila pembukaan gagal sebelum berkas beku tertulis, pengulangan hanya boleh dengan alasan tertulis yang dicatat di log. Bila prediksi sempat tercatat, SHA-256 prediksi pada pengulangan harus sama persis dengan yang tercatat; bila berbeda, *event* tidak dilabeli.
- **Kode dan acuan.** Eksekusi hanya berjalan bila `src/`, `configs/`, `references/`, dan `pyproject.toml` sudah di-*commit*; *commit*-nya dicatat di log. Pembukaan data uji wajib memakai `configs/kunci_1/` dan `references/tesis.json` milik repo.

## 8. Analisis pendukung yang ditunda

Dua analisis `ADENDUM_3.md` §3 hanya memakai data pengembangan dan tidak membutuhkan data uji. Keduanya **tidak** termasuk eksekusi tunggal dan dikerjakan terpisah:

- sensitivitas label (9 kombinasi *a* dan *T*);
- pembanding responden.

Proporsi kelas per tahun dan waktu hingga *barrier* dilaporkan untuk data pengembangan dan data uji.

## 9. Informasi yang sudah dilihat sebelum adendum ini

**Data uji belum dibuka.** Yang sudah diketahui peneliti saat adendum ditulis:

- hasil pengembangan kedua model: *log loss* OOF 2019–2023 (GB 0,9282; LSTM 0,9185) dan kalibrasi 2024 (GB 0,9351; LSTM 0,9597);
- perbandingan deskriptif 27 November 2026 pada kalibrasi 2024 (227 *event*, 53 minggu): LSTM − GB = +0,0246 (IK95 −0,0015 s.d. +0,0537); GB − B0 = −0,0616 (IK95 −0,0997 s.d. −0,0269); LSTM − B0 = −0,0370 (IK95 −0,0769 s.d. +0,0065);
- perkiraan kuat uji di `ADENDUM_3.md` §4.

Angka-angka ini **tidak** dipakai untuk mengubah kriteria, δ, grid *spread*, pembanding, atau parameter *bootstrap*. Keputusan mengevaluasi kedua model diambil sebelum satu pun hasil uji tersedia, dan tidak ada model yang akan dipilih berdasarkan hasil uji.
