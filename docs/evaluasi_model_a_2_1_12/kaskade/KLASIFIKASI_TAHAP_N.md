# Metrik Klasifikasi Tahap N: Netral vs Bukan-Netral (Kaskade 2/1/12)

**Sifat:** EKSPLORATIF, pasca-hoc. Desain kaskade dikunci di RENCANA_EKSPLORASI_FVG Bagian 11 (commit
`9c3f4ff`). **Data:** OOF walk-forward 2019–2023 (1.100 event) dan validasi 2024 (216 event). **Data
uji tidak dibuka.** Dokumen pasangan: KLASIFIKASI_TAHAP_D.

## 0. Ringkasan

| Metrik utama | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| Porsi Netral (prevalensi) | 9,9% (109 event) | 9,3% (20 event) |
| ROC-AUC [IK 95%] | **0,691** [0,634; 0,738] | **0,765** [0,648; 0,870] |
| PR-AUC [IK 95%] (dasar) | 0,218 [0,159; 0,292] (0,099) | 0,248 [0,139; 0,430] (0,093) |
| Log loss (prior) | **0,3023** (0,3237) | **0,2736** (0,3101) |
| Brier skill score [IK 95%] | +0,049 [0,012; 0,082] | +0,084 [0,000; 0,153] |
| Slope kalibrasi (ideal 1) | 1,01 | 1,37 |
| Balanced accuracy, ambang prior [IK 95%] | 0,637 [0,587; 0,685] | 0,702 [0,590; 0,796] |
| MCC, ambang prior [IK 95%] | 0,166 [0,102; 0,224] | 0,240 [0,111; 0,364] |

**Kesimpulan singkat:**

- Tahap N **membedakan Netral secara nyata dan stabil**. AUC 0,66–0,80 di setiap tahun, dan peluangnya
  lebih baik daripada prior (IK selisih log loss dan Brier skill score tidak memuat nol).
- Kalibrasinya baik di OOF.
- Presisinya rendah (0,16–0,18), karena Netral hanya sekitar 10% data.
- Pada ambang 0,5, model tidak pernah menebak Netral.

## 1. Model dan data

| Hal | Isi |
|---|---|
| Peran dalam kaskade | Tahap pertama: peluang sebuah sentuhan berakhir **Netral**, yaitu tidak menyentuh target 2 ATR maupun stop 1 ATR dalam 12 candle H1. Hasilnya menjadi p_net, dan sisanya (1 − p_N) dibagi tahap D ke Reversal/Continuation |
| Fitur | 17 fitur blok A, sama dengan model A |
| Algoritma | LightGBM biner, learning rate 0,05, seed dan parameter teknis Kunci-1 |
| Data latih | Semua event dev. Walk-forward 2019–2023 dilatih pada semua tahun sebelumnya dengan purging. Model untuk 2024 dilatih pada seluruh dev 2016–2023 |
| Pemilihan konfigurasi | Log loss biner OOF terkecil (toleransi seri, lalu paling sederhana) |
| Kalibrasi tambahan (τ) | Tidak ada |

Log loss biner OOF tiap konfigurasi grid:

| Konfigurasi | d2_n100_m20 | **d2_n100_m50** | d2_n300_m20 | d2_n300_m50 | d3_n100_m20 | d3_n100_m50 | d3_n300_m20 | d3_n300_m50 |
|---|---|---|---|---|---|---|---|---|
| Log loss | 0,3045 | **0,3023** | 0,3148 | 0,3092 | 0,3037 | 0,3028 | 0,3257 | 0,3170 |

Model sederhana (kedalaman 2, 100 pohon) terbaik. Lebih banyak pohon memperburuk hasil (overfitting).

## 2. Cara membaca

- **Kelas positif = Netral.** "Recall" berarti porsi event Netral yang tertangkap. "Presisi" berarti
  porsi tebakan Netral yang benar.
- **Dua ambang:**
  - **0,5**: tebak Netral bila p_N ≥ 0,5.
  - **Prior**: tebak Netral bila p_N ≥ 0,110, yaitu porsi Netral di dev 2016–2023.

  Ambang prior **bukan aturan keputusan transaksi**. Ini hanya konvensi untuk menilai kemampuan model
  ketika kelas positifnya kecil. Ambang ini setara dengan argmax terkoreksi prior di laporan tiga kelas.
- **Pembanding:** tebakan mayoritas (selalu bukan-Netral) untuk metrik berambang, dan peluang konstan =
  prior (0,110) untuk log loss dan Brier.
- **IK 95%:** bootstrap klaster mingguan, 1.000 ulangan.

| Metrik | Arti | Nilai acak / pembanding |
|---|---|---|
| ROC-AUC | Peluang event Netral mendapat skor lebih tinggi daripada event bukan-Netral | 0,5 |
| PR-AUC (average precision) | Presisi rata-rata sepanjang recall | Porsi Netral |
| Log loss | Rata-rata −log peluang kelas yang benar. Menghukum keyakinan yang salah | Log loss prior |
| Brier / Brier skill score | Rata-rata (p − y)². BSS = 1 − Brier/Brier prior | BSS 0 |
| ECE | Selisih rata-rata peluang dan kejadian per kelompok peluang | 0 = terkalibrasi |
| Intercept / slope kalibrasi | Regresi logistik y terhadap logit p | 0 dan 1 |
| Akurasi | Porsi tebakan benar | Akurasi mayoritas |
| Balanced accuracy | (recall + spesifisitas)/2 | 0,5 |
| Presisi (PPV) / NPV | Benar di antara tebakan positif / tebakan negatif | Prevalensi / 1 − prevalensi |
| Recall (TPR) / FNR | Positif yang tertangkap / terlewat | |
| Spesifisitas (TNR) / FPR | Negatif yang benar ditolak / salah ditebak positif | |
| F1 | Rata-rata harmonik presisi dan recall | |
| Youden J | Recall + spesifisitas − 1 | 0 |
| LR+ / LR− | Rasio kemungkinan positif (recall/FPR) dan negatif (FNR/spesifisitas) | 1 |
| Markedness | Presisi + NPV − 1 | 0 |
| Cohen's kappa / MCC | Kesesuaian di atas kebetulan / korelasi tebakan–aktual | 0 |

## 3. Sebaran peluang

![Sebaran peluang Netral per kelas](gambar/n1_sebaran_skor.png)

Peluang Netral jarang melebihi 0,4. Event yang benar-benar Netral (hijau) bergeser ke kanan dibanding
event bukan-Netral (abu-abu), tetapi masih banyak tumpang tindih.

## 4. Metrik tanpa ambang

| Metrik | OOF 2019–2023 | Validasi 2024 |
|---|---|---|
| ROC-AUC [IK] | **0,691** [0,634; 0,738] | **0,765** [0,648; 0,870] |
| PR-AUC [IK] | 0,218 [0,159; 0,292] | 0,248 [0,139; 0,430] |
| Dasar PR-AUC (prevalensi) | 0,099 | 0,093 |
| Log loss | 0,3023 | 0,2736 |
| Log loss prior | 0,3237 | 0,3101 |
| Selisih log loss − prior [IK] | **−0,021** [−0,034; −0,008] | **−0,037** [−0,064; −0,009] |
| Brier (prior) | 0,0850 (0,0894) | 0,0772 (0,0843) |
| Brier skill score [IK] | **+0,049** [0,012; 0,082] | +0,084 [0,000; 0,153] |
| ECE | 0,024 | 0,048 |
| Rata-rata peluang vs porsi aktual | 0,116 vs 0,099 | 0,112 vs 0,093 |
| Intercept; slope kalibrasi | −0,17; **1,01** | 0,43; 1,37 |

![Kurva ROC dan presisi–recall](gambar/n2_roc_pr.png)

![Diagram reliabilitas](gambar/n3_reliabilitas.png)

**Bacaan:**

- **ROC-AUC 0,69–0,77**: kemampuan mengurutkan sedang, jelas di atas acak.
- **PR-AUC 2,2–2,7 kali dasarnya.** Di antara event yang paling "Netral" menurut model, porsi Netral
  sekitar dua kali rata-rata.
- **Lebih baik daripada prior** di log loss dan Brier, dengan IK yang tidak memuat nol di OOF dan 2024.
- **Kalibrasi OOF sangat baik** (slope 1,01, ECE 0,024). Model sedikit melebih-lebihkan Netral (rata-rata
  peluang 0,116 vs aktual 0,099). Di 2024 slope 1,37, tetapi hanya dari 20 event Netral.

## 5. Metrik dengan ambang

| Metrik | OOF ambang 0,5 | OOF ambang prior [IK] | OOF mayoritas | 2024 ambang 0,5 | 2024 ambang prior [IK] | 2024 mayoritas |
|---|---|---|---|---|---|---|
| TP / FP / FN / TN | 0 / 0 / 109 / 991 | 72 / 383 / 37 / 608 | 0 / 0 / 109 / 991 | 0 / 0 / 20 / 196 | 15 / 68 / 5 / 128 | 0 / 0 / 20 / 196 |
| Porsi ditebak Netral | 0% | 41,4% | 0% | 0% | 38,4% | 0% |
| Akurasi | 0,901 | 0,618 [0,590; 0,646] | 0,901 | 0,907 | 0,662 [0,587; 0,730] | 0,907 |
| Balanced accuracy | 0,500 | **0,637** [0,587; 0,685] | 0,500 | 0,500 | **0,702** [0,590; 0,796] | 0,500 |
| Presisi (PPV) | – | 0,158 [0,125; 0,193] | – | – | 0,181 [0,106; 0,259] | – |
| NPV | 0,901 | 0,943 [0,925; 0,961] | 0,901 | 0,907 | 0,962 [0,925; 0,992] | 0,907 |
| Recall (TPR) | 0,000 | **0,661** [0,565; 0,750] | 0,000 | 0,000 | **0,750** [0,550; 0,923] | 0,000 |
| FNR | 1,000 | 0,339 | 1,000 | 1,000 | 0,250 | 1,000 |
| Spesifisitas (TNR) | 1,000 | 0,614 [0,582; 0,645] | 1,000 | 1,000 | 0,653 [0,577; 0,725] | 1,000 |
| FPR | 0,000 | 0,386 | 0,000 | 0,000 | 0,347 | 0,000 |
| F1 | 0,000 | 0,255 [0,207; 0,301] | 0,000 | 0,000 | 0,291 [0,182; 0,396] | 0,000 |
| Youden J | 0,000 | 0,274 [0,174; 0,370] | 0,000 | 0,000 | 0,403 [0,181; 0,591] | 0,000 |
| LR+ / LR− | – / 1,00 | 1,71 / 0,55 | – / 1,00 | – / 1,00 | 2,16 / 0,38 | – / 1,00 |
| Markedness | – | 0,101 | – | – | 0,143 | – |
| Cohen's kappa | 0,000 | 0,114 [0,069; 0,156] | 0,000 | 0,000 | 0,167 [0,069; 0,273] | 0,000 |
| MCC | 0,000 | **0,166** [0,102; 0,224] | 0,000 | 0,000 | **0,240** [0,111; 0,364] | 0,000 |

![Matriks konfusi](gambar/n4_konfusi.png)

**Bacaan:**

- **Ambang 0,5 tidak berguna.** Tidak ada event dengan p_N ≥ 0,5, sehingga model sama dengan "selalu
  bukan-Netral". Akurasi 0,90 hanya mencerminkan bahwa 90% data memang bukan Netral.
- **Ambang prior menangkap dua pertiga sampai tiga perempat event Netral** (recall 0,66 dan 0,75),
  dengan menebak Netral pada sekitar 40% event.
  - Presisinya 0,16–0,18, jadi sekitar 1 dari 6 tebakan Netral benar. Itu 1,6–2 kali porsi dasar.
  - NPV 0,94–0,96: kalau model bilang "bukan Netral", 94–96% benar (dasar 90–91%).
- **LR+ 1,7–2,2 dan LR− 0,4–0,6.** Tebakan Netral menaikkan peluang Netral kira-kira dua kali lipat,
  dan tebakan bukan-Netral menurunkannya hampir separuh. Ini informasi yang nyata tetapi sedang.
- **Youden J, kappa, dan MCC positif dengan IK jauh dari nol**, di OOF maupun 2024.

## 6. Metrik menurut ambang

![Metrik menurut ambang, OOF](gambar/n5_metrik_ambang.png)

Makin tinggi ambang, presisi naik tetapi recall turun cepat. Di atas 0,4 hampir tidak ada event yang
ditebak Netral. Balanced accuracy tertinggi berada di sekitar ambang prior. Ambang ini tidak dipilih
dari kurva, karena memilih dari kurva sama dengan tuning pasca-hoc.

## 7. Konsistensi per tahun (OOF) dan 2024

| Tahun | n | Netral | ROC-AUC | PR-AUC | Log loss (prior) | Balanced acc. (prior) | MCC (prior) | Presisi | Recall |
|---|---|---|---|---|---|---|---|---|---|
| 2019 | 219 | 24 | 0,676 | 0,219 | 0,3255 (0,3457) | 0,587 | 0,109 | 0,149 | 0,583 |
| 2020 | 215 | 26 | 0,663 | 0,270 | 0,3491 (0,3694) | 0,636 | 0,181 | 0,191 | 0,654 |
| 2021 | 227 | 22 | 0,655 | 0,208 | 0,3047 (0,3191) | 0,617 | 0,143 | 0,151 | 0,591 |
| 2022 | 227 | 23 | 0,695 | 0,221 | 0,3085 (0,3283) | 0,642 | 0,173 | 0,160 | 0,696 |
| 2023 | 212 | 14 | 0,803 | 0,332 | 0,2215 (0,2544) | 0,742 | 0,244 | 0,140 | 0,857 |
| 2024 | 216 | 20 | 0,765 | 0,248 | 0,2736 (0,3101) | 0,702 | 0,240 | 0,181 | 0,750 |

![ROC-AUC per tahun](gambar/n6_auc_tahun.png)

**Tahap N lebih baik daripada prior di setiap tahun**, baik dari log loss maupun AUC. Tidak ada tahun
yang berbalik. Ini berbeda dengan pola arah, yang selama ini berganti dari tahun ke tahun.

## 8. Kesimpulan

1. Tahap N punya **kemampuan nyata dan stabil** untuk menebak apakah harga akan menyentuh salah satu
   barrier dalam 12 jam. AUC sekitar 0,69–0,77, peluangnya lebih baik daripada prior, dan
   kalibrasinya baik.
2. Kemampuannya **sedang, belum optimal.** Presisi 0,16–0,18 berarti sebagian besar tebakan Netral
   salah. Fitur blok A dirancang untuk arah, bukan untuk besar gerakan, sehingga fitur volatilitas dan
   jadwal berita berpotensi meningkatkan tahap ini.
3. Ambang 0,5 tidak cocok untuk kelas sekecil ini. Ambang prior di dokumen ini adalah konvensi
   penilaian. Pemakaian tahap N dalam transaksi tetap melalui aturan nilai harapan. Di label 2/1/12,
   event Netral rata-rata justru menguntungkan posisi reversal (m_rev +0,56R).

## Lampiran: berkas

- Peluang: `kaskade_oof.csv` dan `kaskade_calib.csv` (kolom k_p_net = p_N).
- Skrip: `skrip/kaskade.py` (pelatihan) dan `skrip/metrik_tahap.py` (metrik dan gambar).
- Angka: `metrik_tahap.json`.
- Ambang prior memakai porsi Netral seluruh dev untuk OOF dan 2024.
