# Laporan Metrik Klasifikasi Model Gradient Boosting (LightGBM) Tesis, Label 2/1/8

Model GB tesis memakai 15 fitur tesis, dengan konfigurasi terpilih `d2_n100_m50` (kedalaman 2, 100 pohon, minimal 50 event per daun). Labelnya triple-barrier 2/1/8 (target 2 ATR, stop 1 ATR, batas 8 bar H1), dengan tiga kelas: **Reversal**, **Continuation**, dan **Netral**.

Laporan ini membahas **metrik klasifikasi** di tiga set data, dan setiap metrik diberi penjelasan. Struktur dan cara hitungnya sama dengan laporan model LSTM tesis ([KLASIFIKASI_LSTM_TESIS.md](KLASIFIKASI_LSTM_TESIS.md)); kedua model dilaporkan setara, satu laporan per model. Putusan RQ1/RQ2 tesis yang disegel tidak berubah oleh laporan ini.

## 0. Ringkasan

| | OOF 2019–2023 | Validasi 2024 | Uji 2025–Jul 2026 |
|---|---|---|---|
| Jumlah event | 1.152 | 227 | 341 |
| Akurasi GB | 0,574 | 0,555 | 0,622 |
| Akurasi "selalu Continuation" | 0,584 | 0,551 | 0,639 |
| Balanced accuracy | 0,357 | 0,364 | 0,340 |
| Macro-F1 | 0,311 | 0,301 | 0,290 |
| Cohen's kappa | 0,039 | 0,052 | 0,010 |
| MCC | 0,063 | 0,099 | 0,018 |
| ROC-AUC Reversal / Continuation / Netral | 0,560 / 0,557 / 0,730 | 0,622 / 0,571 / 0,749 | 0,529 / 0,560 / 0,677 |
| AUC arah (Reversal vs Continuation) | 0,514 | 0,581 | 0,499 |
| Tebakan Reversal (argmax) | 15 | 0 | 0 |

**Inti temuan:**

1. **Akurasi GB tidak lebih baik daripada selalu menebak Continuation.** Di OOF dan uji GB bahkan
   sedikit di bawahnya (0,574 lawan 0,584; 0,622 lawan 0,639). Reversal hampir tidak pernah ditebak:
   15 kali di OOF, nol di 2024 dan uji.
2. **Metrik tahan ketidakseimbangan menunjukkan kemampuan sangat kecil.** Kappa 0,04 / 0,05 / 0,01 dan
   MCC 0,06 / 0,10 / 0,02. Di uji keduanya praktis nol.
3. **Kemampuan nyata hanya di kelas Netral** (ROC-AUC 0,73 / 0,75 / 0,68).
4. **Reversal tidak terbedakan dari Continuation.** AUC arah 0,514 / 0,581 / 0,499, dan di uji aturan
   keputusan memilih Reversal pada porsi yang hampir sama untuk event yang aktualnya Reversal (37%) dan
   Continuation (34%).

## 1. Data dan cara membaca

| Set | Isi | Peluang yang dinilai |
|---|---|---|
| **OOF 2019–2023** | Lima lipatan walk-forward: tiap tahun diprediksi model yang dilatih dari 2016 sampai tahun sebelumnya | Mentah (tanpa kalibrasi) |
| **Validasi 2024** | Model akhir (latih 2016–2023) memprediksi 2024 | Sesudah temperature scaling (τ = 1,010, dicari di 2024) |
| **Uji 2025–Jul 2026** | Model akhir yang sama memprediksi data uji. Laporan ini hanya membaca berkas prediksi dari pembukaan per model (30 Nov 2026) | Sesudah τ |

Ada tiga cara mengubah peluang menjadi kelas, dan masing-masing dilaporkan terpisah:

- **Argmax** (Bagian 3–6): kelas dengan peluang tertinggi. Ini cara baku metrik klasifikasi.
- **Argmax setelah koreksi prior** (Bagian 8): peluang dibagi frekuensi kelas di data latih sebelum argmax, untuk menghilangkan efek "kelas mayoritas selalu menang".
- **Aturan keputusan tesis** (Bagian 9): aksi Reversal/Continuation/Abstain berdasarkan nilai harapan dengan ambang δ = 0,1R. Di OOF, aksi dihitung ulang dengan aturan dan parameter yang sama. Di 2024, aksi yang dihitung ulang sama persis dengan keputusan tersimpan (0 beda).

IK 95% memakai bootstrap klaster mingguan, 1.000 ulangan.

## 2. Distribusi kelas aktual dan kelas tebakan

![Distribusi](gb/k01_distribusi_aktual_prediksi.png)

| Set | Aktual Rev / Cont / Net | Tebakan argmax Rev / Cont / Net |
|---|---|---|
| OOF | 258 / 673 / 221 (22 / 58 / 19%) | 15 / 1069 / 68 (1 / 93 / 6%) |
| 2024 | 62 / 125 / 40 (27 / 55 / 18%) | 0 / 215 / 12 (0 / 95 / 5%) |
| Uji | 62 / 218 / 61 (18 / 64 / 18%) | 0 / 325 / 16 (0 / 95 / 5%) |

**Penjelasan.** Continuation adalah kelas mayoritas (55–64%), dan tebakan GB jauh lebih timpang
(93–95% Continuation). Peluang Reversal GB tidak pernah cukup tinggi untuk menang argmax: p_rev tertinggi
0,55 di OOF dan sekitar 0,38–0,40 di 2024 dan uji, sedangkan p_cont hampir selalu di atas 0,38. Ini
gabungan ketidakseimbangan kelas dan lemahnya sinyal arah.

## 3. Matriks konfusi (argmax)

![Konfusi argmax](gb/k02_konfusi_argmax.png)

Baris = kelas aktual, kolom = kelas tebakan; persen per baris.

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 4 (2%) | 245 (95%) | 9 (3%) | 0 (0%) | 59 (95%) | 3 (5%) | 0 (0%) | 60 (97%) | 2 (3%) |
| Cont | 9 (1%) | 631 (94%) | 33 (5%) | 0 (0%) | 121 (97%) | 4 (3%) | 0 (0%) | 208 (95%) | 10 (5%) |
| Net | 2 (1%) | 193 (87%) | 26 (12%) | 0 (0%) | 35 (88%) | 5 (12%) | 0 (0%) | 57 (93%) | 4 (7%) |

**Penjelasan.** Hampir semua event, apa pun kelas aktualnya, jatuh di kolom Continuation. Di uji,
97% event Reversal dan 93% event Netral ditebak Continuation. Dari 15 tebakan Reversal di OOF, hanya 4
yang benar. Diagonal Netral kecil (4–26 event).

## 4. Metrik keseluruhan

![Metrik keseluruhan](gb/k06_metrik_keseluruhan.png)

| Metrik | OOF [IK 95%] | 2024 [IK 95%] | Uji [IK 95%] | Selalu Continuation (OOF / 2024 / Uji) |
|---|---|---|---|---|
| Akurasi | 0,574 [0,544; 0,600] | 0,555 [0,494; 0,616] | 0,622 [0,568; 0,680] | 0,584 / 0,551 / 0,639 |
| Balanced accuracy | 0,357 [0,340; 0,373] | 0,364 [0,334; 0,401] | 0,340 [0,319; 0,365] | 0,333 / 0,333 / 0,333 |
| Macro-F1 | 0,311 [0,284; 0,336] | 0,301 [0,248; 0,353] | 0,290 [0,257; 0,328] | 0,246 / 0,237 / 0,260 |
| Weighted-F1 | 0,464 | 0,426 | 0,508 | 0,431 / 0,391 / 0,499 |
| Cohen's kappa | 0,039 [0,005; 0,071] | 0,052 [-0,003; 0,113] | 0,010 [-0,038; 0,065] | 0,000 / 0,000 / 0,000 |
| MCC | 0,063 [0,008; 0,113] | 0,099 [-0,007; 0,190] | 0,018 [-0,070; 0,113] | 0,000 / 0,000 / 0,000 |

Penjelasan tiap metrik:

- **Akurasi** = porsi event yang tebakannya benar. Di data tidak seimbang akurasi menyesatkan: menebak Continuation untuk semua event sudah memberi akurasi setinggi porsi Continuation.
- **Balanced accuracy** = rata-rata recall ketiga kelas. Nilai 1/3 setara menebak satu kelas saja.
- **Macro-F1** = rata-rata F1 ketiga kelas, dengan bobot sama untuk setiap kelas.
- **Weighted-F1** = rata-rata F1 yang dibobot jumlah event, sehingga didominasi Continuation.
- **Cohen's kappa** = kesesuaian tebakan dengan label setelah dikurangi kesesuaian karena kebetulan (0 = setara kebetulan, 1 = sempurna; 0–0,20 kategori terendah "slight" pada skala Landis–Koch).
- **MCC** = korelasi antara tebakan dan label versi multikelas. Dianggap paling jujur untuk data tidak seimbang; 0 = tidak lebih baik dari kebetulan.

**Bacaan.**

- **Akurasi** GB sama dengan atau sedikit di bawah selalu-Continuation di ketiga set. Akurasi 62% di
  uji hanya cerminan porsi Continuation (64%).
- **Balanced accuracy** 0,34–0,36, hanya sedikit di atas 1/3. Kenaikannya datang dari recall Netral.
- **Macro-F1** 0,29–0,31, di atas selalu-Continuation (0,24–0,26) karena F1 Netral tidak nol.
- **Kappa dan MCC** di OOF kecil tetapi di atas 0 (IK tidak memuat 0). Di 2024 dan uji IK-nya memuat
  0, dan di uji nilainya praktis nol (kappa 0,010, MCC 0,018).

Setelah ketidakseimbangan kelas diperhitungkan, GB hanya sedikit di atas kebetulan di data
pengembangan, dan tidak terbedakan dari kebetulan di data uji.

## 5. Metrik per kelas

![Per kelas](gb/k05_metrik_per_kelas.png)

| Set | Kelas | Aktual | Ditebak | Presisi | Recall | Spesifisitas | F1 |
|---|---|---|---|---|---|---|---|
| OOF | Reversal | 258 | 15 | 0,27 | 0,02 | 0,99 | 0,03 |
|  | Continuation | 673 | 1069 | 0,59 | 0,94 | 0,09 | 0,72 |
|  | Netral | 221 | 68 | 0,38 | 0,12 | 0,95 | 0,18 |
| 2024 | Reversal | 62 | 0 | – | 0,00 | 1,00 | 0,00 |
|  | Continuation | 125 | 215 | 0,56 | 0,97 | 0,08 | 0,71 |
|  | Netral | 40 | 12 | 0,42 | 0,12 | 0,96 | 0,19 |
| Uji | Reversal | 62 | 0 | – | 0,00 | 1,00 | 0,00 |
|  | Continuation | 218 | 325 | 0,64 | 0,95 | 0,05 | 0,77 |
|  | Netral | 61 | 16 | 0,25 | 0,07 | 0,96 | 0,10 |

- **Presisi** = dari yang ditebak kelas k, berapa yang benar k.
- **Recall (sensitivitas)** = dari yang aktualnya k, berapa yang tertebak.
- **Spesifisitas** = dari yang aktualnya bukan k, berapa yang tidak ditebak k.
- **F1** = rata-rata harmonik presisi dan recall.

**Bacaan per kelas.**

- **Reversal:** recall 0–2% dan F1 hampir 0. Spesifisitas 0,99–1,00 bukan prestasi, melainkan akibat
  model hampir tidak pernah menebak Reversal.
- **Continuation:** recall 0,94–0,97 karena hampir semua ditebak Continuation. Presisinya (0,56–0,64)
  praktis sama dengan porsi Continuation di set itu. Spesifisitas 0,05–0,09 berarti hampir semua event
  yang bukan Continuation ikut ditebak Continuation.
- **Netral:** presisi 0,38 (OOF) dan 0,42 (2024), sekitar dua kali porsi Netral. Di uji presisinya
  turun ke 0,25 dengan recall 7%.

## 6. ROC-AUC dan PR-AUC per kelas

ROC-AUC dan PR-AUC menilai **urutan peluang** dan tidak bergantung pada ambang argmax.

![ROC](gb/k07_roc_per_kelas.png)

![PR](gb/k08_pr_per_kelas.png)

| Set | ROC-AUC Rev | ROC-AUC Cont | ROC-AUC Net | ROC-AUC makro | PR-AUC Rev (prevalensi) | PR-AUC Cont (prev.) | PR-AUC Net (prev.) |
|---|---|---|---|---|---|---|---|
| OOF | 0,560 | 0,557 | 0,730 | 0,616 | 0,256 (0,22) | 0,630 (0,58) | 0,338 (0,19) |
| 2024 | 0,622 | 0,571 | 0,749 | 0,647 | 0,431 (0,27) | 0,616 (0,55) | 0,362 (0,18) |
| Uji | 0,529 | 0,560 | 0,677 | 0,589 | 0,197 (0,18) | 0,698 (0,64) | 0,276 (0,18) |

- **ROC-AUC** = peluang event acak dari kelas k mendapat skor k lebih tinggi daripada event acak dari kelas lain (0,5 = acak).
- **PR-AUC (average precision)** dibandingkan dengan **prevalensi** kelas, yaitu nilai PR-AUC untuk tebakan acak.

**Bacaan.** Netral satu-satunya kelas dengan ROC-AUC jelas di atas 0,5 (0,68–0,75) dan PR-AUC di
atas prevalensinya (0,28–0,36 lawan 0,18–0,19). ROC-AUC Reversal 0,52–0,62 dan Continuation 0,56–0,57.
ROC-AUC Netral turun dari 0,75 (2024) ke 0,68 (uji).

## 7. AUC arah: Reversal vs Continuation

Hanya event Reversal dan Continuation, dengan skor p_rev / (p_rev + p_cont).

![ROC arah](gb/k09_roc_arah.png)

| Set | AUC arah |
|---|---|
| OOF 2019–2023 | 0,514 |
| Validasi 2024 | 0,581 |
| Uji 2025–Jul 2026 | 0,499 |

**Bacaan.** AUC arah 0,514 (OOF), 0,581 (2024), dan 0,499 (uji). GB tidak bisa mengurutkan event
Reversal di atas event Continuation. Nilai 2024 yang lebih tinggi tidak bertahan di uji.

## 8. Matriks konfusi setelah koreksi prior

Peluang dibagi frekuensi kelas di data latih 2016–2023 (Reversal 22,5%, Continuation 56,6%, Netral 20,9%), lalu diambil argmax-nya.

![Konfusi koreksi prior](gb/k03_konfusi_koreksi_prior.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 83 (32%) | 92 (36%) | 83 (32%) | 27 (44%) | 16 (26%) | 19 (31%) | 15 (24%) | 15 (24%) | 32 (52%) |
| Cont | 207 (31%) | 219 (33%) | 247 (37%) | 43 (34%) | 36 (29%) | 46 (37%) | 67 (31%) | 48 (22%) | 103 (47%) |
| Net | 32 (14%) | 33 (15%) | 156 (71%) | 4 (10%) | 7 (18%) | 29 (72%) | 8 (13%) | 6 (10%) | 47 (77%) |

| Metrik | OOF | 2024 | Uji |
|---|---|---|---|
| Akurasi | 0,398 | 0,405 | 0,323 |
| Balanced accuracy | 0,451 | 0,483 | 0,411 |
| Macro-F1 | 0,386 | 0,407 | 0,306 |
| Kappa | 0,117 | 0,144 | 0,068 |
| MCC | 0,130 | 0,161 | 0,088 |

**Bacaan.**

- **Baris Netral jelas berbeda:** 71–77% event Netral tertebak Netral.
- **Baris Reversal dan Continuation hampir sama.** Di OOF event Reversal ditebak Rev/Cont/Net =
  32/36/32%, dan event Continuation 31/33/37%. Di uji 24/24/52% lawan 31/22/47%. GB memperlakukan
  kedua kelas dengan pola yang sama.
- Balanced accuracy dan kappa naik dibanding argmax biasa, tetapi kenaikannya dari Netral.

## 9. Konfusi aturan keputusan (cara model dipakai)

Aturan keputusan tesis memilih **Reversal** atau **Continuation** bila nilai harapannya ≥ 0,1R, dan **Abstain** bila tidak.

![Konfusi aturan](gb/k04_konfusi_aturan_keputusan.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Abstain | 2024: Rev | Cont | Abstain | Uji: Rev | Cont | Abstain |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 72 (28%) | 41 (16%) | 145 (56%) | 18 (29%) | 6 (10%) | 38 (61%) | 23 (37%) | 6 (10%) | 33 (53%) |
| Cont | 210 (31%) | 119 (18%) | 344 (51%) | 28 (22%) | 16 (13%) | 81 (65%) | 74 (34%) | 21 (10%) | 123 (56%) |
| Net | 86 (39%) | 25 (11%) | 110 (50%) | 14 (35%) | 4 (10%) | 22 (55%) | 19 (31%) | 3 (5%) | 39 (64%) |

| Set | Transaksi Reversal | Tepat (aktual Reversal) | Presisi | Titik impas |
|---|---|---|---|---|
| OOF | 368 | 72 | 19,6% | 33,3% |
| 2024 | 60 | 18 | 30,0% | 33,3% |
| Uji | 116 | 23 | 19,8% | 33,3% |

**Bacaan.**

- Aturan keputusan paling sering memilih Reversal, kebalikan dari argmax. Ini karena nilai harapan
  Reversal memakai rasio hasil 2:1 ditambah kontribusi event Netral.
- **Di uji, event Reversal dipilih sebagai Reversal 37% dan event Continuation 34%**, praktis sama.
  Aturan memilih Reversal tanpa memandang apakah harga benar-benar berbalik.
- Presisi transaksi Reversal 19,6% (OOF), 30,0% (2024), dan 19,8% (uji), semuanya di bawah titik
  impas 33,3%.

## 10. Temuan

1. Secara argmax, GB tesis setara dengan "selalu menebak Continuation", dan Reversal hampir tidak
   pernah ditebak.
2. Kappa dan MCC kecil di data pengembangan dan praktis nol di data uji.
3. Kemampuan yang nyata hanya pada kelas Netral (ROC-AUC 0,68–0,75; 71–77% Netral tertebak setelah
   koreksi prior). Kemampuan ini sedikit melemah di uji.
4. Reversal dan Continuation tidak dapat dibedakan: AUC arah sekitar 0,5 di OOF dan uji, baris konfusi
   keduanya hampir identik setelah koreksi prior, dan aturan keputusan memilih Reversal dengan porsi
   yang sama untuk keduanya.
5. Masalahnya bukan pada ambang atau ketidakseimbangan kelas, tetapi pada informasi arah dalam fitur.

Semua angka di laporan ini bersifat deskriptif dan tidak mengubah putusan tesis yang disegel.

## Lampiran: cara membuat ulang

`skrip/baris_tesis.py` merakit baris per event dari keluaran tesis (OOF walk-forward konfigurasi terpilih, prediksi 2024, dan berkas pembukaan uji per model). Lalu `docs/evaluasi_model_a_218/skrip/klasifikasi.py` (awalan kolom `m_`) menghitung metrik dan gambar, dan `skrip/tulis_laporan.py` menulis laporan ini. Folder `eksekusi_uji/` tidak dibaca.
