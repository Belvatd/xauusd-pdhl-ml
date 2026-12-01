# Laporan Metrik Klasifikasi Model A, Label 2/1/8 (EKSPLORATIF)

Model A adalah model Gradient Boosting (LightGBM) eksplorasi FVG dengan 17 fitur blok A. Labelnya
triple-barrier 2/1/8, dengan tiga kelas: **Reversal**, **Continuation**, dan **Netral**.

Laporan ini membahas **metrik klasifikasi** model A di tiga set data, dan setiap metrik diberi
penjelasan. Metrik peluang (log loss, Brier, kalibrasi) dan hasil aturan keputusan dalam R ada di
[EVALUASI_MODEL_A_2_1_8.md](EVALUASI_MODEL_A_2_1_8.md).

## 0. Ringkasan

| | OOF 2019–2023 | Validasi 2024 | Uji 2025–Jul 2026 |
|---|---|---|---|
| Jumlah event | 1.152 | 227 | 341 |
| Akurasi model A | 0,580 | 0,551 | 0,636 |
| Akurasi "selalu Continuation" | 0,584 | 0,551 | 0,639 |
| Balanced accuracy | 0,359 | 0,379 | 0,355 |
| Macro-F1 | 0,312 | 0,325 | 0,311 |
| Cohen's kappa | 0,049 | 0,062 | 0,052 |
| MCC | 0,080 | 0,101 | 0,090 |
| ROC-AUC Reversal / Continuation / Netral | 0,574 / 0,576 / 0,746 | 0,633 / 0,563 / 0,735 | 0,520 / 0,568 / 0,712 |
| AUC arah (Reversal vs Continuation) | 0,528 | 0,592 | 0,482 |
| Tebakan Reversal (argmax) | 14 | 0 | 0 |

**Inti temuan:**

1. **Akurasi model A sama dengan tebakan paling sederhana**, yaitu selalu menebak Continuation, di
   ketiga set. Model hampir selalu menebak Continuation dan tidak pernah menebak Reversal di 2024 dan
   uji.
2. **Metrik yang memperhitungkan ketidakseimbangan kelas** (kappa 0,05–0,06, MCC 0,08–0,10) menunjukkan
   bahwa kemampuan klasifikasi di atas kebetulan sangat kecil.
3. **Satu-satunya kelas yang bisa dibedakan adalah Netral** (ROC-AUC 0,71–0,75, stabil).
4. **Reversal tidak bisa dibedakan dari Continuation.** Di uji AUC arah 0,48, dan aturan keputusan
   memilih Reversal pada porsi yang sama (39%) baik untuk event yang aktualnya Reversal maupun
   Continuation.

## 1. Data dan cara membaca

| Set | Isi | Peluang yang dinilai |
|---|---|---|
| **OOF 2019–2023** | Lima lipatan walk-forward: tiap tahun diprediksi model yang dilatih dari 2016 sampai tahun sebelumnya | Mentah (tanpa kalibrasi) |
| **Validasi 2024** | Model akhir (latih 2016–2023) memprediksi 2024 | Sesudah temperature scaling (τ = 1,051, dicari di 2024) |
| **Uji 2025–Jul 2026** | Model akhir yang sama memprediksi data uji. Dibuka sekali pada 30 Nov 2026; laporan ini hanya membaca berkas prediksi yang tersimpan | Sesudah τ |

Ada tiga cara mengubah peluang menjadi kelas, dan masing-masing dilaporkan terpisah:

- **Argmax** (Bagian 3–6): kelas dengan peluang tertinggi. Ini cara baku metrik klasifikasi.
- **Argmax setelah koreksi prior** (Bagian 8): peluang dibagi frekuensi kelas di data latih sebelum
  argmax. Cara ini menghilangkan efek "kelas mayoritas selalu menang", sehingga kemampuan membedakan
  kelas terlihat langsung.
- **Aturan keputusan** (Bagian 9): aksi Reversal/Continuation/Abstain berdasarkan nilai harapan
  dengan ambang δ = 0,1R. Ini cara model sebenarnya dipakai.

IK 95% memakai bootstrap klaster mingguan, 1.000 ulangan.

## 2. Distribusi kelas aktual dan kelas tebakan

![Distribusi](klasifikasi/k01_distribusi_aktual_prediksi.png)

| Set | Aktual Rev / Cont / Net | Tebakan argmax Rev / Cont / Net |
|---|---|---|
| OOF | 258 / 673 / 221 (22 / 58 / 19%) | 14 / 1.075 / 63 (1 / 93 / 5%) |
| 2024 | 62 / 125 / 40 (27 / 55 / 18%) | 0 / 209 / 18 (0 / 92 / 8%) |
| Uji | 62 / 218 / 61 (18 / 64 / 18%) | 0 / 324 / 17 (0 / 95 / 5%) |

**Penjelasan.** Kelas aktual tidak seimbang: Continuation mayoritas (55–64%). Tebakan model jauh
lebih timpang lagi (92–95% Continuation).

Penyebabnya: peluang Reversal hampir tidak pernah melewati peluang Continuation. p_rev tertinggi
hanya 0,50 di OOF dan 0,39 di 2024 dan uji, sedangkan p_cont jarang di bawah 0,39. Ini akibat
gabungan dua hal: ketidakseimbangan kelas, dan lemahnya sinyal arah. Kalau model bisa membedakan arah,
akan ada event dengan p_rev tinggi yang menang argmax.

## 3. Matriks konfusi (argmax)

![Konfusi argmax](klasifikasi/k02_konfusi_argmax.png)

Baris = kelas aktual, kolom = kelas tebakan.

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 6 | 241 | 11 | 0 | 60 | 2 | 0 | 58 | 4 |
| Cont | 5 | 639 | 29 | 0 | 117 | 8 | 0 | 211 | 7 |
| Net | 3 | 195 | 23 | 0 | 32 | 8 | 0 | 55 | 6 |

**Penjelasan.**

- Hampir semua event, apa pun kelas aktualnya, jatuh di kolom Continuation. Di uji, 94% event
  Reversal dan 90% event Netral ditebak Continuation.
- Diagonal yang benar-benar "bekerja" hanya Continuation (benar karena selalu ditebak) dan sedikit
  Netral (6–23 event).
- Di OOF, 14 tebakan Reversal hanya 6 yang benar. Di 2024 dan uji tidak ada tebakan Reversal sama
  sekali.

## 4. Metrik keseluruhan

![Metrik keseluruhan](klasifikasi/k06_metrik_keseluruhan.png)

| Metrik | OOF [IK 95%] | 2024 [IK 95%] | Uji [IK 95%] | Selalu Continuation (OOF / 2024 / Uji) |
|---|---|---|---|---|
| Akurasi | 0,580 [0,553; 0,606] | 0,551 [0,491; 0,610] | 0,636 [0,581; 0,690] | 0,584 / 0,551 / 0,639 |
| Balanced accuracy | 0,359 [0,344; 0,375] | 0,379 [0,339; 0,422] | 0,355 [0,329; 0,386] | 0,333 |
| Macro-F1 | 0,312 [0,289; 0,337] | 0,325 [0,272; 0,375] | 0,311 [0,267; 0,357] | 0,246 / 0,237 / 0,260 |
| Weighted-F1 | 0,468 | 0,434 | 0,525 | 0,431 / 0,391 / 0,499 |
| Cohen's kappa | 0,049 [0,019; 0,080] | 0,062 [−0,005; 0,129] | 0,052 [−0,005; 0,119] | 0 |
| MCC | 0,080 [0,032; 0,132] | 0,101 [−0,008; 0,195] | 0,090 [−0,008; 0,183] | 0 |

Penjelasan tiap metrik:

- **Akurasi** = porsi event yang tebakannya benar. Model A **tidak lebih baik** daripada selalu menebak
  Continuation: di OOF bahkan sedikit di bawah (0,580 lawan 0,584), di 2024 sama, dan di uji 0,636
  lawan 0,639. Akurasi menyesatkan di data tidak seimbang. Akurasi 64% di uji kelihatan tinggi, tetapi
  itu hanya cerminan porsi Continuation (64%).
- **Balanced accuracy** = rata-rata recall ketiga kelas. Nilai 1/3 = setara menebak satu kelas saja.
  Model A 0,36–0,38, hanya sedikit di atas 0,333. Kenaikan kecil ini datang dari recall Netral
  (10–20%), bukan dari Reversal.
- **Macro-F1** = rata-rata F1 ketiga kelas, sehingga setiap kelas berbobot sama. Model A 0,31–0,33,
  lebih tinggi daripada selalu-Continuation (0,24–0,26), karena F1 Netral tidak nol.
- **Weighted-F1** = rata-rata F1 yang dibobot jumlah event. Didominasi Continuation, jadi nilainya
  dekat dengan F1 Continuation dan hanya sedikit di atas selalu-Continuation.
- **Cohen's kappa** = kesesuaian tebakan dengan label setelah dikurangi kesesuaian yang terjadi
  karena kebetulan. 0 = setara kebetulan, 1 = sempurna. Model A 0,05–0,06, masuk kategori
  terendah ("slight", 0–0,20) pada skala Landis–Koch. IK di 2024 dan uji memuat 0.
- **MCC (Matthews correlation coefficient)** = korelasi antara tebakan dan label, versi multikelas.
  Dianggap paling jujur untuk data tidak seimbang. 0 = tidak lebih baik dari kebetulan. Model A
  0,08–0,10. IK di 2024 dan uji memuat 0.

**Kesimpulan bagian ini:** setelah ketidakseimbangan kelas diperhitungkan (balanced accuracy, kappa,
MCC), model A hanya sedikit di atas kebetulan, dan di luar sampel (2024, uji) bedanya tidak dapat
dibedakan dari nol.

## 5. Metrik per kelas

![Per kelas](klasifikasi/k05_metrik_per_kelas.png)

| Set | Kelas | Aktual | Ditebak | Presisi | Recall | Spesifisitas | F1 |
|---|---|---|---|---|---|---|---|
| OOF | Reversal | 258 | 14 | 0,43 | 0,02 | 0,99 | 0,04 |
| | Continuation | 673 | 1.075 | 0,59 | 0,95 | 0,09 | 0,73 |
| | Netral | 221 | 63 | 0,37 | 0,10 | 0,96 | 0,16 |
| 2024 | Reversal | 62 | 0 | – | 0,00 | 1,00 | 0,00 |
| | Continuation | 125 | 209 | 0,56 | 0,94 | 0,10 | 0,70 |
| | Netral | 40 | 18 | 0,44 | 0,20 | 0,95 | 0,28 |
| Uji | Reversal | 62 | 0 | – | 0,00 | 1,00 | 0,00 |
| | Continuation | 218 | 324 | 0,65 | 0,97 | 0,08 | 0,78 |
| | Netral | 61 | 17 | 0,35 | 0,10 | 0,96 | 0,15 |

Penjelasan tiap metrik:

- **Presisi** = dari yang ditebak kelas k, berapa yang benar k.
- **Recall (sensitivitas)** = dari yang aktualnya k, berapa yang tertebak.
- **Spesifisitas** = dari yang aktualnya bukan k, berapa yang tidak ditebak k.
- **F1** = rata-rata harmonik presisi dan recall.

Bacaan per kelas:

- **Reversal:** recall 0–2% dan F1 hampir 0. Model hampir tidak pernah menebak Reversal, sehingga
  spesifisitasnya sempurna (0,99–1,00). Spesifisitas tinggi di sini **bukan** prestasi, tetapi
  akibat model tidak pernah mencoba. Presisi 0,43 di OOF hanya dari 14 tebakan.
- **Continuation:** recall 0,94–0,97 karena hampir semua ditebak Continuation. Presisinya
  (0,56–0,65) praktis sama dengan porsi Continuation di set itu (0,55–0,64). Jadi tebakan
  Continuation tidak lebih tepat daripada menebak acak dengan proporsi kelas. Spesifisitas
  0,08–0,10 berarti hampir semua event yang bukan Continuation ikut ditebak Continuation.
- **Netral:** satu-satunya kelas di luar mayoritas yang tertebak benar. Presisinya 0,35–0,44, dua
  kali porsi Netral (0,18–0,19). Recall-nya rendah (10–20%) karena model hanya berani menebak Netral
  pada sedikit event.

## 6. ROC-AUC dan PR-AUC per kelas

ROC-AUC dan PR-AUC menilai **urutan peluang**, tidak bergantung pada ambang argmax. Jadi metrik ini
memperlihatkan apakah model bisa membedakan kelas walaupun argmax-nya selalu Continuation.

![ROC](klasifikasi/k07_roc_per_kelas.png)

![PR](klasifikasi/k08_pr_per_kelas.png)

| Set | ROC-AUC Rev | ROC-AUC Cont | ROC-AUC Net | ROC-AUC makro | PR-AUC Rev (prevalensi) | PR-AUC Cont (prev.) | PR-AUC Net (prev.) |
|---|---|---|---|---|---|---|---|
| OOF | 0,574 | 0,576 | **0,746** | 0,632 | 0,261 (0,22) | 0,648 (0,58) | 0,375 (0,19) |
| 2024 | 0,633 | 0,563 | **0,735** | 0,644 | 0,405 (0,27) | 0,592 (0,55) | 0,390 (0,18) |
| Uji | 0,520 | 0,568 | **0,712** | 0,600 | 0,209 (0,18) | 0,685 (0,64) | 0,376 (0,18) |

Penjelasan:

- **ROC-AUC** = peluang bahwa event acak dari kelas k mendapat skor kelas k lebih tinggi daripada
  event acak dari kelas lain. 0,5 = acak, 1 = sempurna. Netral stabil di 0,71–0,75; Reversal dan
  Continuation hanya 0,52–0,63. ROC-AUC Reversal turun dari 0,63 (2024) ke 0,52 (uji).
- **ROC-AUC makro** = rata-rata ketiga kelas (0,60–0,64). Nilainya terangkat oleh Netral.
- **PR-AUC (average precision)** = rata-rata presisi di sepanjang kurva presisi–recall. Pembandingnya
  adalah **prevalensi** kelas, yaitu nilai PR-AUC untuk tebakan acak. PR-AUC Netral sekitar dua kali
  prevalensinya di semua set. Reversal di uji hanya 0,21 lawan prevalensi 0,18, dan Continuation
  hanya sedikit di atas prevalensinya.

## 7. AUC arah: Reversal vs Continuation

Pertanyaan inti penelitian adalah arah: apakah harga berbalik atau menembus. Metrik ini hanya memakai
event Reversal dan Continuation, dengan skor p_rev / (p_rev + p_cont).

![ROC arah](klasifikasi/k09_roc_arah.png)

| Set | AUC arah |
|---|---|
| OOF 2019–2023 | 0,528 |
| Validasi 2024 | 0,592 |
| Uji 2025–Jul 2026 | 0,482 |

**Penjelasan.** AUC arah dekat 0,5 di OOF dan **di bawah 0,5 di uji**. Model tidak bisa mengurutkan
event Reversal di atas event Continuation. Nilai 0,59 di 2024 adalah kekhususan tahun itu. Tuning,
seleksi fitur, dan model lain (lihat [diagnosis_kapasitas/README.md](../diagnosis_kapasitas/README.md))
juga tidak menghasilkan AUC arah yang stabil di atas 0,55.

## 8. Matriks konfusi setelah koreksi prior

Peluang tiap kelas dibagi frekuensi kelas di data latih 2016–2023 (Reversal 22,5%, Continuation
56,6%, Netral 20,9%), lalu diambil argmax-nya. Cara ini menunjukkan apa yang terjadi kalau model
"dipaksa" adil terhadap kelas minoritas.

![Konfusi koreksi prior](klasifikasi/k03_konfusi_koreksi_prior.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 87 (34%) | 92 (36%) | 79 (31%) | 29 (47%) | 16 (26%) | 17 (27%) | 17 (27%) | 14 (23%) | 31 (50%) |
| Cont | 208 (31%) | 211 (31%) | 254 (38%) | 49 (39%) | 32 (26%) | 44 (35%) | 70 (32%) | 44 (20%) | 104 (48%) |
| Net | 29 (13%) | 31 (14%) | 161 (73%) | 3 (8%) | 7 (18%) | 30 (75%) | 7 (11%) | 5 (8%) | 49 (80%) |

| Metrik | OOF | 2024 | Uji |
|---|---|---|---|
| Akurasi | 0,398 | 0,401 | 0,323 |
| Balanced accuracy | 0,460 | 0,491 | 0,426 |
| Macro-F1 | 0,389 | 0,406 | 0,310 |
| Kappa | 0,122 | 0,142 | 0,079 |
| MCC | 0,137 | 0,160 | 0,103 |

**Penjelasan.**

- **Baris Netral jelas berbeda:** 73–80% event Netral tertebak Netral. Model memang menangkap "harga
  tidak akan bergerak jauh".
- **Baris Reversal dan Continuation hampir sama.** Di uji, event Reversal ditebak Rev/Cont/Net =
  27/23/50%, dan event Continuation 32/20/48%. Artinya model memperlakukan keduanya dengan pola yang
  serupa, yaitu tidak bisa membedakannya. Di OOF polanya sama (34/36/31% lawan 31/31/38%). Di 2024
  sedikit lebih baik (47% lawan 39%).
- Balanced accuracy dan kappa naik dibanding argmax biasa, tetapi kenaikannya hampir seluruhnya dari
  Netral. Akurasi turun jauh karena model berhenti menebak Continuation untuk semua event.

## 9. Konfusi aturan keputusan (cara model dipakai)

Aturan keputusan memilih **Reversal** atau **Continuation** bila nilai harapannya ≥ 0,1R, dan
**Abstain** bila tidak.

![Konfusi aturan](klasifikasi/k04_konfusi_aturan_keputusan.png)

| Aktual \ Aksi | OOF: Rev | Cont | Abstain | 2024: Rev | Cont | Abstain | Uji: Rev | Cont | Abstain |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 71 (28%) | 38 (15%) | 149 (58%) | 21 (34%) | 5 (8%) | 36 (58%) | 24 (39%) | 4 (6%) | 34 (55%) |
| Cont | 198 (29%) | 118 (18%) | 357 (53%) | 27 (22%) | 12 (10%) | 86 (69%) | 85 (39%) | 13 (6%) | 120 (55%) |
| Net | 87 (39%) | 19 (9%) | 115 (52%) | 14 (35%) | 5 (12%) | 21 (52%) | 20 (33%) | 4 (7%) | 37 (61%) |

| Set | Transaksi Reversal | Tepat (aktual Reversal) | Presisi | Titik impas |
|---|---|---|---|---|
| OOF | 356 | 71 | 19,9% | 33,3% |
| 2024 | 62 | 21 | 33,9% | 33,3% |
| Uji | 129 | 24 | 18,6% | 33,3% |

**Penjelasan.**

- **Aturan keputusan justru paling sering memilih Reversal**, kebalikan dari argmax. Ini karena nilai
  harapan Reversal memakai rasio hasil 2:1, ditambah kontribusi event Netral.
- **Di uji, event Reversal dan event Continuation dipilih sebagai Reversal dengan porsi yang persis
  sama (39%).** Ini bentuk paling jelas dari "tidak ada daya beda arah": aturan memilih Reversal tanpa
  memandang apakah harga benar-benar akan berbalik.
- **Presisi transaksi Reversal di bawah titik impas** di OOF (19,9%) dan uji (18,6%). Hanya 2024 yang
  tepat di titik impas (33,9%).
- Baris Netral paling sering dipilih Reversal (33–39%), sesuai temuan bahwa sebagian besar pilihan
  Reversal didorong peluang Netral yang tinggi.

## 10. Temuan

1. **Secara klasifikasi argmax, model A setara dengan "selalu menebak Continuation".** Akurasinya sama
   di ketiga set, dan Reversal hampir tidak pernah ditebak.
2. **Metrik yang tahan ketidakseimbangan menunjukkan kemampuan sangat kecil.** Balanced accuracy
   0,36–0,38, kappa 0,05–0,06, MCC 0,08–0,10, dan di luar sampel IK-nya memuat 0.
3. **Kemampuan yang nyata hanya pada kelas Netral.** ROC-AUC 0,71–0,75, PR-AUC dua kali prevalensi,
   dan 73–80% Netral tertebak setelah koreksi prior. Hasil ini stabil di ketiga set.
4. **Reversal dan Continuation tidak dapat dibedakan.** AUC arah 0,53 / 0,59 / 0,48, baris konfusi
   keduanya hampir identik setelah koreksi prior, dan aturan keputusan memilih Reversal dengan porsi
   yang sama untuk keduanya di uji.
5. **Masalahnya bukan ambang atau ketidakseimbangan kelas.** Koreksi prior mengubah sebaran tebakan,
   tetapi tidak membuat Reversal terpisah dari Continuation. Batasnya ada pada informasi arah dalam
   fitur, sesuai diagnosis di [diagnosis_kapasitas/README.md](../diagnosis_kapasitas/README.md).

Semua angka ini **eksploratif**.

## Lampiran: cara membuat ulang

Skrip `skrip/klasifikasi.py` membaca baris per event dari `hitung.py` lalu menulis `klasifikasi.json`
dan gambar k01–k09 di folder [klasifikasi/](klasifikasi/). Jalankan dengan venv `Pemodelan PDH-PDL`:

```bash
"../Pemodelan PDH-PDL/.venv/bin/python" docs/evaluasi_model_a_218/skrip/klasifikasi.py runs/tesis/model/eksplorasi_fvg/evaluasi_model_a docs/evaluasi_model_a_218/klasifikasi
```

Angka akurasi, macro-F1, ROC-AUC, dan PR-AUC sama dengan dokumen evaluasi model A Bagian 4.
