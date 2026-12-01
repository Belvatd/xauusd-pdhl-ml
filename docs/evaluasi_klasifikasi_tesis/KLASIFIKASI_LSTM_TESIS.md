# Laporan Metrik Klasifikasi Model LSTM Tesis, Label 2/1/8

Model LSTM tesis memakai sekuens bar H1 dan fitur event tesis, dengan konfigurasi terpilih `L46_h32` (sekuens 46 bar H1, 32 unit tersembunyi). Labelnya triple-barrier 2/1/8 (target 2 ATR, stop 1 ATR, batas 8 bar H1), dengan tiga kelas: **Reversal**, **Continuation**, dan **Netral**.

Laporan ini membahas **metrik klasifikasi** di tiga set data, dan setiap metrik diberi penjelasan. Struktur dan cara hitungnya sama dengan laporan model Gradient Boosting tesis ([KLASIFIKASI_GB_TESIS.md](KLASIFIKASI_GB_TESIS.md)); kedua model dilaporkan setara, satu laporan per model. Putusan RQ1/RQ2 tesis yang disegel tidak berubah oleh laporan ini.

## 0. Ringkasan

| | OOF 2019–2023 | Validasi 2024 | Uji 2025–Jul 2026 |
|---|---|---|---|
| Jumlah event | 1.152 | 227 | 341 |
| Akurasi LSTM | 0,590 | 0,559 | 0,622 |
| Akurasi "selalu Continuation" | 0,584 | 0,551 | 0,639 |
| Balanced accuracy | 0,367 | 0,401 | 0,367 |
| Macro-F1 | 0,316 | 0,354 | 0,333 |
| Cohen's kappa | 0,064 | 0,090 | 0,060 |
| MCC | 0,114 | 0,138 | 0,082 |
| ROC-AUC Reversal / Continuation / Netral | 0,562 / 0,590 / 0,731 | 0,602 / 0,522 / 0,692 | 0,499 / 0,553 / 0,644 |
| AUC arah (Reversal vs Continuation) | 0,513 | 0,520 | 0,469 |
| Tebakan Reversal (argmax) | 0 | 0 | 0 |

**Inti temuan:**

1. **Akurasi LSTM setara dengan selalu menebak Continuation.** Di OOF sedikit di atas (0,590 lawan 0,584,
   IK memuat keduanya); di uji sedikit di bawah (0,622 lawan 0,639). **Reversal tidak pernah ditebak**
   di ketiga set.
2. **Metrik tahan ketidakseimbangan menunjukkan kemampuan kecil.** Kappa 0,06 / 0,09 / 0,06 dan MCC
   0,11 / 0,14 / 0,08. IK di OOF dan 2024 tidak memuat 0; di uji memuat 0.
3. **Kemampuan nyata terutama di kelas Netral** (ROC-AUC 0,73 / 0,69 / 0,64), dengan presisi Netral
   tertinggi 0,52 di 2024.
4. **Reversal tidak terbedakan dari Continuation.** AUC arah 0,513 / 0,520 / 0,469, dan di uji aturan
   keputusan memilih Reversal pada porsi yang sama (48%) untuk event yang aktualnya Reversal maupun
   Continuation.

## 1. Data dan cara membaca

| Set | Isi | Peluang yang dinilai |
|---|---|---|
| **OOF 2019–2023** | Lima lipatan walk-forward: tiap tahun diprediksi model yang dilatih dari 2016 sampai tahun sebelumnya | Mentah (tanpa kalibrasi) |
| **Validasi 2024** | Model akhir (latih 2016–2023) memprediksi 2024 | Sesudah temperature scaling (τ = 1,238, dicari di 2024) |
| **Uji 2025–Jul 2026** | Model akhir yang sama memprediksi data uji. Laporan ini hanya membaca berkas prediksi dari pembukaan per model (30 Nov 2026) | Sesudah τ |

Ada tiga cara mengubah peluang menjadi kelas, dan masing-masing dilaporkan terpisah:

- **Argmax** (Bagian 3–6): kelas dengan peluang tertinggi. Ini cara baku metrik klasifikasi.
- **Argmax setelah koreksi prior** (Bagian 8): peluang dibagi frekuensi kelas di data latih sebelum argmax, untuk menghilangkan efek "kelas mayoritas selalu menang".
- **Aturan keputusan tesis** (Bagian 9): aksi Reversal/Continuation/Abstain berdasarkan nilai harapan dengan ambang δ = 0,1R. Di OOF, aksi dihitung ulang dengan aturan dan parameter yang sama. Di 2024, aksi yang dihitung ulang sama persis dengan keputusan tersimpan (0 beda).

IK 95% memakai bootstrap klaster mingguan, 1.000 ulangan.

## 2. Distribusi kelas aktual dan kelas tebakan

![Distribusi](lstm/k01_distribusi_aktual_prediksi.png)

| Set | Aktual Rev / Cont / Net | Tebakan argmax Rev / Cont / Net |
|---|---|---|
| OOF | 258 / 673 / 221 (22 / 58 / 19%) | 0 / 1088 / 64 (0 / 94 / 6%) |
| 2024 | 62 / 125 / 40 (27 / 55 / 18%) | 0 / 206 / 21 (0 / 91 / 9%) |
| Uji | 62 / 218 / 61 (18 / 64 / 18%) | 0 / 310 / 31 (0 / 91 / 9%) |

**Penjelasan.** Continuation adalah kelas mayoritas (55–64%), dan tebakan LSTM jauh lebih timpang
(91–94% Continuation). LSTM sama sekali tidak menebak Reversal: p_rev tertinggi hanya 0,40 di OOF, 0,45
di 2024, dan 0,37 di uji, sedangkan p_cont jarang di bawah 0,35–0,41. Porsi tebakan Netral lebih besar
di 2024 dan uji (9%) daripada di OOF (6%).

## 3. Matriks konfusi (argmax)

![Konfusi argmax](lstm/k02_konfusi_argmax.png)

Baris = kelas aktual, kolom = kelas tebakan; persen per baris.

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 0 (0%) | 247 (96%) | 11 (4%) | 0 (0%) | 61 (98%) | 1 (2%) | 0 (0%) | 59 (95%) | 3 (5%) |
| Cont | 0 (0%) | 650 (97%) | 23 (3%) | 0 (0%) | 116 (93%) | 9 (7%) | 0 (0%) | 201 (92%) | 17 (8%) |
| Net | 0 (0%) | 191 (86%) | 30 (14%) | 0 (0%) | 29 (72%) | 11 (28%) | 0 (0%) | 50 (82%) | 11 (18%) |

**Penjelasan.** Hampir semua event jatuh di kolom Continuation. Di uji, 95% event Reversal dan 82%
event Netral ditebak Continuation. Kolom Reversal kosong di ketiga set. Diagonal Netral 11–30 event.

## 4. Metrik keseluruhan

![Metrik keseluruhan](lstm/k06_metrik_keseluruhan.png)

| Metrik | OOF [IK 95%] | 2024 [IK 95%] | Uji [IK 95%] | Selalu Continuation (OOF / 2024 / Uji) |
|---|---|---|---|---|
| Akurasi | 0,590 [0,566; 0,615] | 0,559 [0,500; 0,622] | 0,622 [0,569; 0,676] | 0,584 / 0,551 / 0,639 |
| Balanced accuracy | 0,367 [0,353; 0,383] | 0,401 [0,356; 0,454] | 0,367 [0,337; 0,402] | 0,333 / 0,333 / 0,333 |
| Macro-F1 | 0,316 [0,294; 0,338] | 0,354 [0,298; 0,414] | 0,333 [0,293; 0,376] | 0,246 / 0,237 / 0,260 |
| Weighted-F1 | 0,472 | 0,450 | 0,530 | 0,431 / 0,391 / 0,499 |
| Cohen's kappa | 0,064 [0,035; 0,092] | 0,090 [0,019; 0,171] | 0,060 [-0,004; 0,127] | 0,000 / 0,000 / 0,000 |
| MCC | 0,114 [0,066; 0,159] | 0,138 [0,031; 0,246] | 0,082 [-0,006; 0,172] | 0,000 / 0,000 / 0,000 |

Penjelasan tiap metrik:

- **Akurasi** = porsi event yang tebakannya benar. Di data tidak seimbang akurasi menyesatkan: menebak Continuation untuk semua event sudah memberi akurasi setinggi porsi Continuation.
- **Balanced accuracy** = rata-rata recall ketiga kelas. Nilai 1/3 setara menebak satu kelas saja.
- **Macro-F1** = rata-rata F1 ketiga kelas, dengan bobot sama untuk setiap kelas.
- **Weighted-F1** = rata-rata F1 yang dibobot jumlah event, sehingga didominasi Continuation.
- **Cohen's kappa** = kesesuaian tebakan dengan label setelah dikurangi kesesuaian karena kebetulan (0 = setara kebetulan, 1 = sempurna; 0–0,20 kategori terendah "slight" pada skala Landis–Koch).
- **MCC** = korelasi antara tebakan dan label versi multikelas. Dianggap paling jujur untuk data tidak seimbang; 0 = tidak lebih baik dari kebetulan.

**Bacaan.**

- **Akurasi** LSTM berada di sekitar selalu-Continuation: sedikit di atas di OOF dan 2024, sedikit di
  bawah di uji. Akurasi 62% di uji hanya cerminan porsi Continuation (64%).
- **Balanced accuracy** 0,37–0,40. Kenaikan dari 1/3 seluruhnya dari recall Netral, karena recall
  Reversal nol.
- **Macro-F1** 0,32–0,35, di atas selalu-Continuation (0,24–0,26) berkat F1 Netral.
- **Kappa dan MCC** kecil (kategori "slight"). IK di OOF dan 2024 tidak memuat 0; di uji memuat 0.

Setelah ketidakseimbangan kelas diperhitungkan, LSTM sedikit di atas kebetulan di data pengembangan,
dan di data uji tidak terbedakan dari kebetulan pada IK 95%.

## 5. Metrik per kelas

![Per kelas](lstm/k05_metrik_per_kelas.png)

| Set | Kelas | Aktual | Ditebak | Presisi | Recall | Spesifisitas | F1 |
|---|---|---|---|---|---|---|---|
| OOF | Reversal | 258 | 0 | – | 0,00 | 1,00 | 0,00 |
|  | Continuation | 673 | 1088 | 0,60 | 0,97 | 0,09 | 0,74 |
|  | Netral | 221 | 64 | 0,47 | 0,14 | 0,96 | 0,21 |
| 2024 | Reversal | 62 | 0 | – | 0,00 | 1,00 | 0,00 |
|  | Continuation | 125 | 206 | 0,56 | 0,93 | 0,12 | 0,70 |
|  | Netral | 40 | 21 | 0,52 | 0,28 | 0,95 | 0,36 |
| Uji | Reversal | 62 | 0 | – | 0,00 | 1,00 | 0,00 |
|  | Continuation | 218 | 310 | 0,65 | 0,92 | 0,11 | 0,76 |
|  | Netral | 61 | 31 | 0,35 | 0,18 | 0,93 | 0,24 |

- **Presisi** = dari yang ditebak kelas k, berapa yang benar k.
- **Recall (sensitivitas)** = dari yang aktualnya k, berapa yang tertebak.
- **Spesifisitas** = dari yang aktualnya bukan k, berapa yang tidak ditebak k.
- **F1** = rata-rata harmonik presisi dan recall.

**Bacaan per kelas.**

- **Reversal:** tidak pernah ditebak, sehingga recall dan F1 nol dan presisi tidak terdefinisi.
  Spesifisitas 1,00 adalah akibat model tidak pernah mencoba.
- **Continuation:** recall 0,92–0,97. Presisinya (0,56–0,65) praktis sama dengan porsi Continuation di
  set itu. Spesifisitas 0,09–0,12.
- **Netral:** presisi 0,47 (OOF) dan 0,52 (2024), lebih dari dua kali porsi Netral. Di uji presisinya
  0,35 dengan recall 18%.

## 6. ROC-AUC dan PR-AUC per kelas

ROC-AUC dan PR-AUC menilai **urutan peluang** dan tidak bergantung pada ambang argmax.

![ROC](lstm/k07_roc_per_kelas.png)

![PR](lstm/k08_pr_per_kelas.png)

| Set | ROC-AUC Rev | ROC-AUC Cont | ROC-AUC Net | ROC-AUC makro | PR-AUC Rev (prevalensi) | PR-AUC Cont (prev.) | PR-AUC Net (prev.) |
|---|---|---|---|---|---|---|---|
| OOF | 0,562 | 0,590 | 0,731 | 0,628 | 0,265 (0,22) | 0,653 (0,58) | 0,358 (0,19) |
| 2024 | 0,602 | 0,522 | 0,692 | 0,605 | 0,383 (0,27) | 0,572 (0,55) | 0,403 (0,18) |
| Uji | 0,499 | 0,553 | 0,644 | 0,565 | 0,188 (0,18) | 0,688 (0,64) | 0,286 (0,18) |

- **ROC-AUC** = peluang event acak dari kelas k mendapat skor k lebih tinggi daripada event acak dari kelas lain (0,5 = acak).
- **PR-AUC (average precision)** dibandingkan dengan **prevalensi** kelas, yaitu nilai PR-AUC untuk tebakan acak.

**Bacaan.** Netral satu-satunya kelas dengan ROC-AUC jelas di atas 0,5 (0,64–0,73) dan PR-AUC di atas
prevalensinya (0,29–0,40 lawan 0,18–0,19). ROC-AUC Reversal 0,50–0,60 dan Continuation 0,52–0,59.
ROC-AUC Netral turun bertahap dari 0,73 (OOF) ke 0,69 (2024) dan 0,64 (uji).

## 7. AUC arah: Reversal vs Continuation

Hanya event Reversal dan Continuation, dengan skor p_rev / (p_rev + p_cont).

![ROC arah](lstm/k09_roc_arah.png)

| Set | AUC arah |
|---|---|
| OOF 2019–2023 | 0,513 |
| Validasi 2024 | 0,520 |
| Uji 2025–Jul 2026 | 0,469 |

**Bacaan.** AUC arah 0,513 (OOF), 0,520 (2024), dan 0,469 (uji). LSTM tidak bisa mengurutkan event
Reversal di atas event Continuation di set mana pun; di uji nilainya di bawah 0,5.

## 8. Matriks konfusi setelah koreksi prior

Peluang dibagi frekuensi kelas di data latih 2016–2023 (Reversal 22,5%, Continuation 56,6%, Netral 20,9%), lalu diambil argmax-nya.

![Konfusi koreksi prior](lstm/k03_konfusi_koreksi_prior.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 102 (40%) | 64 (25%) | 92 (36%) | 38 (61%) | 5 (8%) | 19 (31%) | 20 (32%) | 5 (8%) | 37 (60%) |
| Cont | 250 (37%) | 174 (26%) | 249 (37%) | 70 (56%) | 5 (4%) | 50 (40%) | 74 (34%) | 24 (11%) | 120 (55%) |
| Net | 45 (20%) | 17 (8%) | 159 (72%) | 13 (32%) | 2 (5%) | 25 (62%) | 11 (18%) | 5 (8%) | 45 (74%) |

| Metrik | OOF | 2024 | Uji |
|---|---|---|---|
| Akurasi | 0,378 | 0,300 | 0,261 |
| Balanced accuracy | 0,458 | 0,426 | 0,390 |
| Macro-F1 | 0,376 | 0,287 | 0,257 |
| Kappa | 0,124 | 0,069 | 0,046 |
| MCC | 0,145 | 0,092 | 0,066 |

**Bacaan.**

- **Baris Netral jelas berbeda:** 63–74% event Netral tertebak Netral.
- **Baris Reversal dan Continuation hampir sama.** Di OOF event Reversal ditebak Rev/Cont/Net =
  40/25/36%, dan event Continuation 37/26/37%. Di uji 32/8/60% lawan 34/11/55%.
- Pada LSTM, koreksi prior hampir mengosongkan kolom Continuation di 2024 dan uji. Peluang LSTM sesudah
  τ (1,238) lebih rata, sehingga pembagian dengan prior menggeser hampir semua tebakan ke Reversal dan
  Netral. Akibatnya akurasi turun tajam (0,30 dan 0,26), tetapi pola "Reversal = Continuation" tetap.

## 9. Konfusi aturan keputusan (cara model dipakai)

Aturan keputusan tesis memilih **Reversal** atau **Continuation** bila nilai harapannya ≥ 0,1R, dan **Abstain** bila tidak.

![Konfusi aturan](lstm/k04_konfusi_aturan_keputusan.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Abstain | 2024: Rev | Cont | Abstain | Uji: Rev | Cont | Abstain |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 71 (28%) | 7 (3%) | 180 (70%) | 27 (44%) | 0 (0%) | 35 (56%) | 30 (48%) | 1 (2%) | 31 (50%) |
| Cont | 189 (28%) | 25 (4%) | 459 (68%) | 57 (46%) | 0 (0%) | 68 (54%) | 104 (48%) | 3 (1%) | 111 (51%) |
| Net | 121 (55%) | 3 (1%) | 97 (44%) | 19 (48%) | 0 (0%) | 21 (52%) | 27 (44%) | 3 (5%) | 31 (51%) |

| Set | Transaksi Reversal | Tepat (aktual Reversal) | Presisi | Titik impas |
|---|---|---|---|---|
| OOF | 381 | 71 | 18,6% | 33,3% |
| 2024 | 103 | 27 | 26,2% | 33,3% |
| Uji | 161 | 30 | 18,6% | 33,3% |

**Bacaan.**

- Aturan keputusan hampir hanya memilih Reversal atau Abstain. Continuation hanya dipilih 35 kali di
  OOF, nol di 2024, dan 7 kali di uji.
- **Di uji, event Reversal dan event Continuation sama-sama dipilih sebagai Reversal pada porsi 48%.**
  Aturan memilih Reversal tanpa memandang apakah harga benar-benar berbalik.
- Presisi transaksi Reversal 18,6% (OOF), 26,2% (2024), dan 18,6% (uji), semuanya di bawah titik impas
  33,3%.

## 10. Temuan

1. Secara argmax, LSTM tesis setara dengan "selalu menebak Continuation", dan Reversal tidak pernah
   ditebak di set mana pun.
2. Kappa dan MCC kecil; di data pengembangan sedikit di atas 0, di data uji IK-nya memuat 0.
3. Kemampuan yang nyata terutama pada kelas Netral (ROC-AUC 0,64–0,73, presisi Netral sampai 0,52),
   dan kemampuan ini melemah dari OOF ke uji.
4. Reversal dan Continuation tidak dapat dibedakan: AUC arah 0,47–0,52, baris konfusi keduanya hampir
   identik setelah koreksi prior, dan aturan keputusan memilih Reversal dengan porsi sama (48%) untuk
   keduanya di uji.
5. Masalahnya bukan pada ambang atau ketidakseimbangan kelas, tetapi pada informasi arah dalam input
   model.

Semua angka di laporan ini bersifat deskriptif dan tidak mengubah putusan tesis yang disegel.

## Lampiran: cara membuat ulang

`skrip/baris_tesis.py` merakit baris per event dari keluaran tesis (OOF walk-forward konfigurasi terpilih, prediksi 2024, dan berkas pembukaan uji per model). Lalu `docs/evaluasi_model_a_218/skrip/klasifikasi.py` (awalan kolom `m_`) menghitung metrik dan gambar, dan `skrip/tulis_laporan.py` menulis laporan ini. Folder `eksekusi_uji/` tidak dibaca.
