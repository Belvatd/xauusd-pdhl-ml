# Metrik Evaluasi Model A, Label 2/1/8 (EKSPLORATIF)

Model A adalah model Gradient Boosting (LightGBM) eksplorasi FVG yang hanya memakai blok fitur A
(17 kolom, tanpa fitur FVG). Labelnya triple-barrier 2/1/8: target 2 ATR, stop 1 ATR, batas waktu
8 bar H1. Spesifikasinya ada di [RENCANA_EKSPLORASI_FVG.md](../RENCANA_EKSPLORASI_FVG.md), dan hasil
ablation serta ujinya ada di [HASIL_EKSPLORASI_FVG.md](../HASIL_EKSPLORASI_FVG.md).

Dokumen ini mengumpulkan semua metrik evaluasi model A pada tiga set data. Setiap metrik punya satu
gambar. Semua angka dihitung ulang dengan fungsi evaluasi yang dipakai saat data uji dibuka, lalu
dicocokkan dengan angka yang sudah tercatat (lihat Bagian 7).

## 0. Ringkasan

| | OOF 2019–2023 | Validasi 2024 | Uji 2025–Jul 2026 |
|---|---|---|---|
| Jumlah event | 1152 | 227 | 341 |
| Log loss model A | 0,9189 | 0,9386 | 0,8955 |
| Log loss B0 / B1 | 0,9698 / 0,9678 | 0,9967 / 1,0013 | 0,9151 / 0,9116 |
| Selisih A − B0 [IK 95%] | −0,0509 [−0,0662; −0,0352] | −0,0581 [−0,0959; −0,0197] | −0,0196 [−0,0524; +0,0125] |
| RQ1 (A lebih baik dari B0 dan B1) | didukung | didukung | **tidak didukung** |
| Skor Brier A / B0 | 0,5517 / 0,5742 | 0,5691 / 0,5948 | 0,5288 / 0,5344 |
| AUC arah (Reversal vs Continuation) | 0,528 | 0,592 | 0,482 |
| Transaksi SM (δ = 0,1) | 531 (46,1%) | 84 (37,0%) | 150 (44,0%) |
| ΣR SM, spread 0 | +15,1 | +22,1 | −25,2 |
| RQ2 (SM lebih baik dari S0 dan S1) | tidak didukung | tidak didukung | **tidak didukung** |

Ringkasnya, di data pengembangan (OOF dan 2024) model A memberi peluang yang lebih baik daripada
pembanding sederhana. Di data uji keunggulan itu mengecil dan IK-nya memuat 0. Kemampuan membedakan
arah (Reversal lawan Continuation) hampir acak di semua set. Keunggulan peluang model A terutama
datang dari kelas Netral.

## 1. Tiga set data dan cara membacanya

| Set | Isi | Peluang yang dinilai | Catatan |
|---|---|---|---|
| **OOF 2019–2023** | Lima lipatan walk-forward. Tiap tahun validasi diprediksi oleh model yang dilatih dari 2016 sampai sebelum tahun itu (dengan purging). | Mentah, tanpa kalibrasi (τ = 1). | Konfigurasi model (`d2_n100_m50`) dipilih dari 8 kandidat memakai OOF ini, jadi angka OOF sedikit optimistis. |
| **Validasi 2024** | Model akhir A dilatih pada 2016–2023 lalu memprediksi 2024. | Sesudah temperature scaling (τ = 1,051). | τ dicari di set ini juga. Hanya satu parameter dan efeknya kecil (Bagian 3.9), tetapi 2024 bukan validasi yang sepenuhnya bersih. |
| **Uji 2025–Jul 2026** | Model akhir A yang sama memprediksi data uji. | Sesudah τ. | Model A dinilai di data uji sekali, pada 30 Nov 2026 (folder `uji/20261130-154649`). Dokumen ini hanya membaca berkas prediksi yang tersimpan; data uji **tidak** dibuka ulang. |

Pembanding yang dipakai di semua set:

- **B0**: peluang tetap sama dengan frekuensi kelas di data latih.
- **B1**: frekuensi kelas yang dihitung terpisah untuk event yang memenuhi dan yang tidak memenuhi
  syarat wick penolakan (f13 ≥ θ = 0,667).
- Di OOF, B0 dan B1 dihitung walk-forward seperti model. Di 2024 dan uji, B0/B1 dihitung dari seluruh
  data pengembangan.

Strategi pembanding untuk aturan keputusan:

- **SM**: aturan keputusan model A. Ambil aksi dengan nilai harapan E tertinggi bila E ≥ δ = 0,1R;
  kalau tidak, abstain.
- **S0**: selalu Reversal.
- **S1**: Reversal hanya bila syarat wick B1 terpenuhi.
- **S2**: selalu Continuation. S2 bukan bagian dari aturan RQ2 Kunci-1; ditampilkan sebagai acuan
  deskriptif karena Continuation adalah kelas terbanyak.

Nilai m_rev = +0,563 dan m_cont = −0,281 (R rata-rata event Netral) diambil dari Netral data
pengembangan 2016–2023, jadi untuk OOF nilai ini sedikit in-sample.

IK 95% memakai bootstrap klaster mingguan: 2000 ulangan, seed 20261117, klaster = minggu dari
`session_date` (OOF 261 minggu, 2024 53 minggu, uji 83 minggu).

## 2. Distribusi kelas

![Distribusi kelas](gambar/g01_distribusi_kelas.png)

| Set | Reversal | Continuation | Netral |
|---|---|---|---|
| OOF 2019–2023 | 258 (22,4%) | 673 (58,4%) | 221 (19,2%) |
| Validasi 2024 | 62 (27,3%) | 125 (55,1%) | 40 (17,6%) |
| Uji 2025–Jul 2026 | 62 (18,2%) | 218 (63,9%) | 61 (17,9%) |

Continuation selalu mayoritas. Porsi Reversal paling tinggi di 2024 dan paling rendah di uji. Pergeseran
ini penting untuk membaca Bagian 5: strategi yang condong ke Reversal diuntungkan di 2024 dan dirugikan
di uji.

## 3. Metrik peluang (RQ1)

### 3.1 Log loss

Log loss adalah rata-rata −log(peluang yang diberikan ke kelas aktual). Lebih kecil lebih baik. Ini
metrik utama RQ1.

![Log loss](gambar/g02_log_loss.png)

| Set | Model A | B0 | B1 |
|---|---|---|---|
| OOF 2019–2023 | **0,9189** | 0,9698 | 0,9678 |
| Validasi 2024 | **0,9386** | 0,9967 | 1,0013 |
| Uji 2025–Jul 2026 | **0,8955** | 0,9151 | 0,9116 |

### 3.2 Log loss per tahun

![Log loss per tahun](gambar/g03_log_loss_per_tahun.png)

| Tahun | n | Model A | B0 | B1 |
|---|---|---|---|---|
| 2019 | 227 | 0,8933 | 0,9563 | 0,9563 |
| 2020 | 227 | 0,9657 | 1,0035 | 1,0007 |
| 2021 | 236 | 0,9051 | 0,9764 | 0,9712 |
| 2022 | 236 | 0,9122 | 0,9452 | 0,9391 |
| 2023 | 226 | 0,9188 | 0,9683 | 0,9726 |
| 2024 | 227 | 0,9386 | 0,9967 | 1,0013 |
| 2025 | 217 | 0,8986 | 0,9232 | 0,9178 |
| 2026 (s.d. Juli) | 124 | 0,8901 | 0,9010 | 0,9009 |

Model A lebih rendah dari B0 dan B1 di setiap tahun. Jaraknya 0,03–0,07 di 2019–2024, lalu menyempit
menjadi 0,02 di 2025 dan 0,01 di 2026.

### 3.3 Selisih log loss dengan IK 95%

Selisih dihitung per event (log loss A − log loss pembanding), lalu dirata-rata. Negatif berarti model A
lebih baik. RQ1 didukung bila batas atas IK 95% di bawah 0 terhadap B0 **dan** B1.

![Selisih log loss](gambar/g04_selisih_log_loss.png)

| Set | A − B0 [IK 95%] | A − B1 [IK 95%] | RQ1 | Sensitivitas IK 97,5% |
|---|---|---|---|---|
| OOF 2019–2023 | −0,0509 [−0,0662; −0,0352] | −0,0489 [−0,0641; −0,0332] | didukung | didukung |
| Validasi 2024 | −0,0581 [−0,0959; −0,0197] | −0,0627 [−0,1001; −0,0257] | didukung | didukung |
| Uji 2025–Jul 2026 | −0,0196 [−0,0524; +0,0125] | −0,0161 [−0,0478; +0,0146] | **tidak didukung** | tidak didukung |

Di uji, rata-ratanya masih negatif. 86,5% ulangan bootstrap terhadap B0 dan 82,3% terhadap B1 berada
di bawah 0, tetapi IK-nya memuat 0. Jadi keunggulan model A di data uji tidak dapat disimpulkan.

### 3.4 Skor Brier

Skor Brier multikelas = jumlah kuadrat selisih peluang dan label one-hot, dirata-rata per event
(rentang 0–2). Lebih kecil lebih baik.

![Skor Brier](gambar/g05_brier.png)

| Set | Model A | B0 | B1 |
|---|---|---|---|
| OOF 2019–2023 | **0,5517** | 0,5742 | 0,5728 |
| Validasi 2024 | **0,5691** | 0,5948 | 0,5985 |
| Uji 2025–Jul 2026 | **0,5288** | 0,5344 | 0,5323 |

Polanya sama dengan log loss: unggul jelas di OOF dan 2024, tipis di uji.

### 3.5 Diagram reliabilitas

Peluang tiap kelas dibagi ke 10 bin selebar 0,1. Tiap titik membandingkan peluang rata-rata di bin
dengan frekuensi kelas itu yang benar-benar terjadi. Model yang terkalibrasi baik berada dekat garis
diagonal.

![Diagram reliabilitas](gambar/g06_reliabilitas.png)

Peluang model A terkumpul di rentang sempit. Untuk 90% event di tengah (persentil 5–95 OOF), p(Reversal)
berada di 0,11–0,35, p(Continuation) di 0,39–0,72, dan p(Netral) di 0,07–0,42. Di OOF titik-titiknya dekat diagonal. Di uji, peluang Continuation cenderung terlalu
rendah (frekuensi aktual di atas diagonal), sesuai dengan naiknya porsi Continuation menjadi 63,9%.

### 3.6 Expected calibration error (ECE)

ECE = rata-rata tertimbang |peluang rata-rata − frekuensi aktual| di 10 bin, dihitung per kelas.

![ECE](gambar/g07_ece.png)

| Set | Model | Reversal | Continuation | Netral |
|---|---|---|---|---|
| OOF 2019–2023 | A | 0,031 | 0,041 | 0,041 |
| | B0 | 0,002 | 0,033 | 0,035 |
| | B1 | 0,002 | 0,033 | 0,035 |
| Validasi 2024 | A | 0,046 | 0,050 | 0,053 |
| | B0 | 0,048 | 0,015 | 0,033 |
| | B1 | 0,048 | 0,050 | 0,033 |
| Uji 2025–Jul 2026 | A | 0,064 | 0,105 | 0,065 |
| | B0 | 0,043 | 0,073 | 0,030 |
| | B1 | 0,043 | 0,075 | 0,031 |

ECE model A lebih tinggi daripada B0 di hampir semua sel. Ini wajar: B0 hanya punya satu nilai peluang
per kelas, jadi kesalahan kalibrasinya hanya berasal dari perubahan frekuensi kelas antar periode.
Model A menyebar peluangnya, sehingga punya lebih banyak ruang untuk meleset per bin. Jadi ECE saja
tidak cukup; log loss dan Brier menilai kalibrasi dan daya beda sekaligus. ECE Continuation 0,105 di
uji adalah nilai tertinggi dan berasal dari pergeseran porsi Continuation.

### 3.7 Sebaran peluang menurut kelas aktual

Gambar ini memperlihatkan daya beda secara langsung. Kalau model membedakan kelas, kotak p(k) untuk
event yang aktualnya k akan lebih tinggi daripada kotak lain di panel yang sama.

![Sebaran peluang](gambar/g08_sebaran_peluang.png)

- **p(Netral)** adalah satu-satunya yang jelas bergeser: median 0,31 untuk event Netral lawan 0,16–0,18
  untuk lainnya di OOF. Pola ini bertahan di 2024 dan uji.
- **p(Reversal)** dan **p(Continuation)** hampir tidak berbeda antar kelas aktual. Di uji, median
  p(Reversal) 0,22 untuk event Reversal dan 0,22 untuk event Continuation.

### 3.8 Log loss per jenis level

![Log loss per level](gambar/g09_log_loss_per_level.png)

| Set | Level | n | Model A | B0 | B1 |
|---|---|---|---|---|---|
| OOF 2019–2023 | PDH | 612 | 0,9056 | 0,9638 | 0,9627 |
| | PDL | 540 | 0,9339 | 0,9766 | 0,9735 |
| Validasi 2024 | PDH | 129 | 0,9054 | 0,9608 | 0,9616 |
| | PDL | 98 | 0,9823 | 1,0440 | 1,0536 |
| Uji 2025–Jul 2026 | PDH | 195 | 0,8998 | 0,9241 | 0,9176 |
| | PDL | 146 | 0,8899 | 0,9030 | 0,9037 |

Model A lebih rendah dari pembanding di kedua level dan di ketiga set. Di uji, selisih di PDL hanya
0,013.

### 3.9 Efek temperature scaling (Validasi 2024)

τ dicari dengan meminimalkan log loss di 2024. Nilainya 1,051, sedikit di atas 1, yang berarti peluang
sedikit diratakan.

![Temperature scaling](gambar/g10_temperature_scaling.png)

| | Sebelum τ | Sesudah τ = 1,051 |
|---|---|---|
| Log loss | 0,9390 | 0,9386 |
| Brier | 0,5698 | 0,5691 |
| ECE Reversal / Continuation / Netral | 0,052 / 0,047 / 0,048 | 0,046 / 0,050 / 0,053 |

Perubahannya sangat kecil (log loss turun 0,0004). Model akhir hampir tidak perlu dikalibrasi ulang.
Karena itu angka 2024 bisa dibaca hampir seperti hasil di luar sampel, walaupun secara formal τ dicari
di set yang sama.

## 4. Metrik klasifikasi

Metrik di bagian ini memakai prediksi argmax (kelas berpeluang tertinggi). Model ini tidak dipakai
dengan cara argmax; keputusan transaksinya memakai nilai harapan (Bagian 5). Bagian ini tetap
dilaporkan untuk melengkapi gambaran.

### 4.1 Matriks konfusi

![Matriks konfusi](gambar/g11_matriks_konfusi.png)

Hampir semua event diprediksi Continuation:

- OOF: 1075 dari 1152 event.
- 2024: 209 dari 227.
- Uji: 324 dari 341.

Reversal hanya diprediksi 14 kali di OOF, dan tidak pernah sekali pun di 2024 dan uji. Sebabnya,
peluang Reversal hampir tidak pernah melewati peluang Continuation.

### 4.2 Akurasi dan macro-F1

![Akurasi dan macro-F1](gambar/g12_akurasi_macro_f1.png)

| Set | Akurasi A | Akurasi B0 | Macro-F1 A | Macro-F1 B0 |
|---|---|---|---|---|
| OOF 2019–2023 | 0,580 | 0,584 | 0,312 | 0,246 |
| Validasi 2024 | 0,551 | 0,551 | 0,325 | 0,237 |
| Uji 2025–Jul 2026 | 0,636 | 0,639 | 0,311 | 0,260 |

Akurasi model A sama dengan, atau sedikit di bawah, akurasi B0 yang selalu menebak Continuation.
Macro-F1 lebih tinggi hanya karena model sesekali menebak Netral dengan benar.

### 4.3 Presisi, recall, dan F1 per kelas

![Presisi, recall, F1](gambar/g13_presisi_recall_f1.png)

| Set | Kelas | Diprediksi | Presisi | Recall | F1 |
|---|---|---|---|---|---|
| OOF 2019–2023 | Reversal | 14 | 0,43 | 0,02 | 0,04 |
| | Continuation | 1075 | 0,59 | 0,95 | 0,73 |
| | Netral | 63 | 0,37 | 0,10 | 0,16 |
| Validasi 2024 | Reversal | 0 | – | 0,00 | 0,00 |
| | Continuation | 209 | 0,56 | 0,94 | 0,70 |
| | Netral | 18 | 0,44 | 0,20 | 0,28 |
| Uji 2025–Jul 2026 | Reversal | 0 | – | 0,00 | 0,00 |
| | Continuation | 324 | 0,65 | 0,97 | 0,78 |
| | Netral | 17 | 0,35 | 0,10 | 0,15 |

### 4.4 Kurva ROC per kelas (satu lawan lainnya)

AUC adalah peluang bahwa event acak dari kelas k mendapat p(k) lebih tinggi daripada event acak dari
kelas lain. Nilai 0,5 berarti acak. AUC B0 selalu 0,5 karena peluangnya sama untuk semua event.

![Kurva ROC](gambar/g14_roc_per_kelas.png)

| Set | Model | Reversal | Continuation | Netral |
|---|---|---|---|---|
| OOF 2019–2023 | A | 0,574 | 0,576 | **0,746** |
| | B1 | 0,477 | 0,521 | 0,554 |
| Validasi 2024 | A | 0,633 | 0,563 | **0,735** |
| | B1 | 0,475 | 0,479 | 0,499 |
| Uji 2025–Jul 2026 | A | 0,520 | 0,568 | **0,712** |
| | B1 | 0,493 | 0,523 | 0,544 |

Netral adalah satu-satunya kelas dengan AUC yang stabil di atas 0,7. AUC Reversal turun dari 0,63 di
2024 ke 0,52 di uji.

### 4.5 PR-AUC per kelas

PR-AUC (luas di bawah kurva presisi-recall) dibandingkan dengan prevalensi kelas, yaitu nilai PR-AUC
untuk tebakan acak.

![PR-AUC](gambar/g15_pr_auc.png)

| Set | Reversal (prevalensi) | Continuation (prevalensi) | Netral (prevalensi) |
|---|---|---|---|
| OOF 2019–2023 | 0,26 (0,22) | 0,65 (0,58) | 0,38 (0,19) |
| Validasi 2024 | 0,41 (0,27) | 0,59 (0,55) | 0,39 (0,18) |
| Uji 2025–Jul 2026 | 0,21 (0,18) | 0,69 (0,64) | 0,38 (0,18) |

Netral kira-kira dua kali prevalensinya di semua set. Reversal dan Continuation hanya sedikit di atas
prevalensi.

### 4.6 AUC arah

AUC arah hanya memakai event Reversal dan Continuation. Skornya p_rev / (p_rev + p_cont). Ini menjawab
pertanyaan inti: apakah model bisa membedakan harga akan berbalik atau menembus level.

![AUC arah](gambar/g16_auc_arah.png)

| Set | Model A | B1 |
|---|---|---|
| OOF 2019–2023 | 0,528 | 0,488 |
| Validasi 2024 | 0,592 | 0,472 |
| Uji 2025–Jul 2026 | 0,482 | 0,503 |

Di uji, AUC arah model A di bawah 0,5. Ini sejalan dengan temuan di HASIL_EKSPLORASI_FVG.md: arah
tidak dapat diprediksi dari fitur yang ada.

## 5. Aturan keputusan dan R (RQ2)

R dihitung dalam satuan stop (1R = 1 ATR):

- Transaksi Reversal: +2R bila target kena, −1R bila stop kena.
- Transaksi Continuation: +0,5R bila menang, −1R bila kalah.
- Netral: R mengikuti harga penutupan bar ke-8.

Ketepatan impas tanpa biaya adalah 33,3% untuk Reversal dan 66,7% untuk Continuation. Biaya spread
diubah ke R memakai ATR tiap event.

### 5.1 Komposisi aksi menurut δ

![Komposisi aksi](gambar/g17_komposisi_aksi_per_delta.png)

| Set | δ | Reversal | Continuation | Abstain | Cakupan |
|---|---|---|---|---|---|
| OOF 2019–2023 | 0 | 568 | 584 | 0 | 100% |
| | **0,1** | **356** | **175** | **621** | **46,1%** |
| | 0,2 | 186 | 18 | 948 | 17,7% |
| | 0,3 | 91 | 0 | 1061 | 7,9% |
| Validasi 2024 | 0 | 121 | 106 | 0 | 100% |
| | **0,1** | **62** | **22** | **143** | **37,0%** |
| | 0,2 | 28 | 2 | 197 | 13,2% |
| | 0,3 | 12 | 0 | 215 | 5,3% |
| Uji 2025–Jul 2026 | 0 | 203 | 138 | 0 | 100% |
| | **0,1** | **129** | **21** | **191** | **44,0%** |
| | 0,2 | 52 | 0 | 289 | 15,2% |
| | 0,3 | 23 | 0 | 318 | 6,7% |

Makin besar δ, makin sedikit transaksi, dan transaksi yang tersisa hampir semuanya Reversal. Ini
terjadi karena E Reversal memakai pengali a/b = 2, sehingga lebih mudah melewati ambang daripada E
Continuation (pengali b/a = 0,5).

### 5.2 Ketepatan transaksi per aksi (δ = 0,1)

![Ketepatan transaksi](gambar/g18_ketepatan_transaksi.png)

| Set | Aksi | Transaksi | Tepat | Ketepatan | Impas |
|---|---|---|---|---|---|
| OOF 2019–2023 | Reversal | 356 | 71 | 19,9% | 33,3% |
| | Continuation | 175 | 118 | 67,4% | 66,7% |
| Validasi 2024 | Reversal | 62 | 21 | 33,9% | 33,3% |
| | Continuation | 22 | 12 | 54,5% | 66,7% |
| Uji 2025–Jul 2026 | Reversal | 129 | 24 | 18,6% | 33,3% |
| | Continuation | 21 | 13 | 61,9% | 66,7% |

Transaksi Reversal jauh di bawah titik impas di OOF dan uji. Titik impas 33,3% mengabaikan Netral,
padahal event Netral pada transaksi Reversal rata-rata memberi R positif: +0,63R di OOF (87 event,
total +54,4R) dan +0,50R di uji (20 event, total +10,0R). Bantuan inilah yang membuat SM masih untung di
OOF. Di uji, bantuan itu tidak cukup. 2024 adalah satu-satunya set dengan ketepatan Reversal tepat di titik impas.

### 5.3 R bersih per event menurut spread

![R per event](gambar/g19_r_per_event_spread.png)

| Set | Spread (USD) | SM | S0 | S1 | S2 |
|---|---|---|---|---|---|
| OOF 2019–2023 | 0 | +0,013 | −0,027 | +0,013 | +0,013 |
| | 0,25 | −0,013 | −0,093 | +0,007 | −0,020 |
| | 1,00 | −0,090 | −0,291 | −0,013 | −0,119 |
| Validasi 2024 | 0 | +0,098 | +0,082 | −0,024 | −0,041 |
| | 0,25 | +0,083 | +0,036 | −0,028 | −0,064 |
| | 1,00 | +0,041 | −0,101 | −0,042 | −0,132 |
| Uji 2025–Jul 2026 | 0 | −0,074 | −0,198 | −0,007 | **+0,099** |
| | 0,25 | −0,082 | −0,219 | −0,009 | +0,088 |
| | 1,00 | −0,108 | −0,283 | −0,017 | +0,057 |

Urutan strategi berubah dari satu set ke set lain. Di 2024 SM paling baik; di uji S2 (selalu
Continuation) paling baik dan SM rugi. Spread 0,15, 0,35, dan 0,50 ada di gambar dan di berkas metrik.

### 5.4 Selisih R SM terhadap S0 dan S1 dengan IK 95%

RQ2 didukung pada suatu spread bila SM lebih baik daripada S0 **dan** S1, artinya batas bawah IK 95%
kedua selisih di atas 0.

![Selisih R](gambar/g20_selisih_r_ik.png)

| Set | Spread | SM − S0 [IK 95%] | SM − S1 [IK 95%] |
|---|---|---|---|
| OOF 2019–2023 | 0 | +0,040 [−0,025; +0,103] | +0,000 [−0,041; +0,041] |
| | 0,25 | +0,080 [+0,014; +0,143] | −0,019 [−0,061; +0,021] |
| | 1,00 | +0,201 [+0,134; +0,264] | −0,078 [−0,122; −0,036] |
| Validasi 2024 | 0 | +0,016 [−0,170; +0,185] | +0,121 [+0,016; +0,220] |
| | 0,25 | +0,047 [−0,135; +0,216] | +0,112 [+0,008; +0,211] |
| | 1,00 | +0,141 [−0,035; +0,306] | +0,083 [−0,021; +0,184] |
| Uji 2025–Jul 2026 | 0 | +0,124 [+0,026; +0,229] | −0,067 [−0,145; +0,015] |
| | 0,25 | +0,137 [+0,039; +0,242] | −0,073 [−0,151; +0,010] |
| | 1,00 | +0,175 [+0,078; +0,279] | −0,091 [−0,171; −0,007] |

RQ2 tidak didukung di spread mana pun, di ketiga set. SM hanya pasti lebih baik daripada S0 (selalu
Reversal), dan itu bukan pencapaian besar karena S0 rugi di OOF dan uji. Terhadap S1, SM lebih baik
hanya di 2024, dan lebih buruk di spread 1,00 pada OOF dan uji.

### 5.5 R kumulatif

![R kumulatif](gambar/g21_r_kumulatif.png)

| Set | SM | S0 | S1 | S2 |
|---|---|---|---|---|
| OOF 2019–2023 | +15,1 | −30,6 | +15,0 | +15,3 |
| Validasi 2024 | +22,1 | +18,6 | −5,4 | −9,3 |
| Uji 2025–Jul 2026 | −25,2 | −67,5 | −2,2 | +33,8 |

ΣR tanpa biaya. Di OOF, SM, S1, dan S2 berakhir di angka yang hampir sama (+15R dalam lima tahun),
tetapi jalannya berbeda. SM sempat berada di −16,7R pada 2019–2020 sebelum naik. Di uji, SM turun hampir
terus sepanjang periode sampai titik terendah −29,0R.

### 5.6 Maksimum drawdown

![Maksimum drawdown](gambar/g22_maks_drawdown.png)

| Set | SM | S0 | S1 | S2 |
|---|---|---|---|---|
| OOF 2019–2023 | 18,3 | 45,6 | 7,0 | 19,9 |
| Validasi 2024 | 9,6 | 13,2 | 7,4 | 11,4 |
| Uji 2025–Jul 2026 | 30,4 | 70,2 | 7,2 | 7,0 |

Dalam R, spread 0. Drawdown S1 kecil karena S1 hanya bertransaksi pada sekitar 10% event.

### 5.7 Spread impas

Spread impas adalah biaya per transaksi (USD) yang membuat ΣR bersih tepat 0.

![Spread impas](gambar/g23_spread_impas.png)

| Set | SM | S0 | S1 |
|---|---|---|---|
| OOF 2019–2023 | 0,13 | rugi sejak spread 0 | 0,51 |
| Validasi 2024 | 1,72 | 0,45 | rugi sejak spread 0 |
| Uji 2025–Jul 2026 | rugi sejak spread 0 | rugi sejak spread 0 | rugi sejak spread 0 |

Di OOF, SM hanya tahan sampai spread 0,13 USD, lebih kecil dari spread terkecil di grid (0,15 USD).
Angka 1,72 di 2024 tidak bertahan di uji.

### 5.8 Sensitivitas terhadap δ

![Kurva δ](gambar/g24_kurva_delta.png)

| Set | δ | Transaksi | R per transaksi | R per event |
|---|---|---|---|---|
| OOF 2019–2023 | 0 | 1152 | +0,026 | +0,026 |
| | 0,1 | 531 | +0,028 | +0,013 |
| | 0,2 | 204 | −0,008 | −0,001 |
| | 0,3 | 91 | −0,022 | −0,002 |
| Validasi 2024 | 0 | 227 | +0,063 | +0,063 |
| | 0,1 | 84 | +0,264 | +0,098 |
| | 0,2 | 30 | +0,498 | +0,066 |
| | 0,3 | 12 | +0,350 | +0,019 |
| Uji 2025–Jul 2026 | 0 | 341 | −0,139 | −0,139 |
| | 0,1 | 150 | −0,168 | −0,074 |
| | 0,2 | 52 | −0,297 | −0,045 |
| | 0,3 | 23 | +0,113 | +0,008 |

Spread 0. Menaikkan δ tidak membuat R per transaksi naik secara konsisten di OOF dan uji. Artinya E
yang lebih tinggi tidak berarti transaksi yang lebih baik. Kenaikan di uji pada δ = 0,3 hanya dari 23
transaksi.

### 5.9 Aturan keputusan per tahun

![SM per tahun](gambar/g25_sm_per_tahun.png)

| Tahun | Transaksi | Tepat | Ketepatan | ΣR (spread 0) |
|---|---|---|---|---|
| 2019 | 121 | 44 | 36,4% | −5,0 |
| 2020 | 127 | 44 | 34,6% | +10,6 |
| 2021 | 123 | 40 | 32,5% | +3,4 |
| 2022 | 88 | 27 | 30,7% | −7,5 |
| 2023 | 72 | 34 | 47,2% | +13,6 |
| 2024 | 84 | 33 | 39,3% | +22,1 |
| 2025 | 95 | 18 | 18,9% | −27,5 |
| 2026 (s.d. Juli) | 55 | 19 | 34,5% | +2,3 |

Hasil per tahun berfluktuasi antara −27,5R dan +22,1R. Satu tahun yang bagus (2024) tidak menjamin
tahun berikutnya. Tahun 2025 menyumbang hampir seluruh kerugian uji.

### 5.10 Sensitivitas terhadap m_rev (PASCA-HOC)

Bagian ini ditambahkan sesudah data uji dibuka, jadi sifatnya **pasca-hoc dan deskriptif**. Isinya
bukan usulan untuk mengganti m_rev.

m_rev adalah rata-rata R posisi reversal pada event Netral di data pengembangan 2016–2023
(385 event). Nilai ini masuk ke E_rev = 2·p_rev − p_cont + m_rev·p_net. Makin besar m_rev, makin besar
peluang Netral yang ikut dihitung sebagai alasan untuk transaksi Reversal. m_cont selalu −m_rev/2,
mengikuti hubungan R Netral. Peluang model tidak berubah; yang dihitung ulang hanya E dan aturan
keputusan (δ = 0,1).

Rata-rata R reversal event Netral di tiap set adalah:

| Set | Event Netral | Rata-rata R reversal |
|---|---|---|
| Dev 2016–2023 (dipakai) | 385 | 0,563 |
| OOF 2019–2023 (per tahun) | 32–51 | 0,54–0,64 |
| Validasi 2024 | 40 | 0,49 |
| Uji 2025–Jul 2026 | 61 | 0,43 |

![Sensitivitas m_rev](gambar/g26_sensitivitas_m_rev.png)

| m_rev | OOF: Rev / Cont | OOF ΣR (0 / 0,25) | 2024: Rev / Cont | 2024 ΣR (0 / 0,25) | Uji: Rev / Cont | Uji ΣR (0 / 0,25) |
|---|---|---|---|---|---|---|
| 0 | 136 / 407 | +22,9 / +0,3 | 19 / 51 | +6,0 / +3,9 | 30 / 81 | −5,6 / −7,0 |
| 0,1 | 169 / 357 | +30,9 / +7,6 | 23 / 46 | +9,7 / +7,5 | 46 / 66 | −7,0 / −8,6 |
| 0,2 | 202 / 303 | +23,7 / −0,0 | 29 / 40 | +15,0 / +12,7 | 53 / 48 | −10,5 / −12,0 |
| 0,3 | 238 / 254 | +13,9 / −10,7 | 37 / 38 | +18,5 / +15,9 | 66 / 39 | −15,7 / −17,4 |
| 0,4 | 283 / 223 | +25,2 / −1,3 | 45 / 31 | +19,6 / +16,9 | 87 / 33 | −8,9 / −11,0 |
| 0,5 | 331 / 189 | +14,4 / −14,3 | 53 / 28 | +18,9 / +15,9 | 110 / 22 | −17,0 / −19,5 |
| **0,563** | **356 / 175** | **+15,1 / −14,7** | **62 / 22** | **+22,1 / +18,9** | **129 / 21** | **−25,2 / −28,1** |
| 0,7 | 425 / 150 | +24,5 / −8,6 | 83 / 19 | +23,9 / +19,9 | 158 / 16 | −31,2 / −34,7 |
| 0,9 | 515 / 120 | +8,1 / −29,3 | 101 / 17 | +13,3 / +8,6 | 188 / 9 | −45,9 / −50,0 |
| 1,0 | 563 / 108 | +11,9 / −28,3 | 119 / 13 | +10,8 / +5,5 | 205 / 7 | −49,9 / −54,3 |

Pembanding: S2 (selalu Continuation) menghasilkan ΣR +15,3 di OOF, −9,3 di 2024, dan +33,8 di uji
(spread 0). Nilai 0,6 dan 0,8 ada di gambar.

Cara membacanya:

1. **m_rev mengatur campuran aksi, bukan kualitas aksi.** Dari m_rev = 0 ke 1, transaksi Reversal di
   uji naik dari 30 menjadi 205, sedangkan Continuation turun dari 81 menjadi 7. Ketepatan transaksi
   Reversal tetap rendah di semua nilai: 17–23% di uji, padahal titik impasnya 33,3%.
2. **Ketiga set menunjuk ke arah yang berbeda.**
    - **OOF:** ΣR naik-turun tanpa pola. Puncaknya ada di 0,1 (+30,9R), tetapi di 0,3 hanya
      +13,9R.
    - **2024:** lebih suka nilai menengah sampai tinggi; puncaknya di 0,563–0,7.
    - **Uji:** hampir menurun terus. Makin kecil m_rev, makin kecil kerugiannya.
3. **m_rev = 0 paling ringan kerugiannya di uji (−5,6R), tetapi tetap rugi dan jauh di bawah S2
   (+33,8R).** Nilai 0 juga tidak didukung data: R reversal event Netral rata-rata positif di setiap
   periode, 0,43–0,64. Memilih 0 karena hasil uji sama dengan menyetel model memakai data uji.
4. **Sumber kerugian adalah tebakan arah, bukan nilai m_rev.** Event Netral yang ikut ditransaksikan
   sebagai Reversal tetap memberi R positif (Bagian 5.2). Yang rugi adalah transaksi Reversal yang
   ternyata berakhir Continuation.

Kalau m_rev ingin diganti untuk penelitian berikutnya, nilainya harus ditetapkan dengan alasan yang
ditulis sebelum melihat data baru (misalnya rata-rata Netral 2016–2024), lalu diuji di data sesudah
Juli 2026.

## 6. Temuan

1. **Peluang model A lebih baik daripada pembanding di data pengembangan, tetapi tidak dapat disimpulkan
   di data uji.** Log loss dan Brier model A lebih rendah di semua set dan semua tahun. Selisihnya
   bermakna di OOF dan 2024, tetapi IK di uji memuat 0.
2. **Keunggulan itu hampir seluruhnya dari kelas Netral.** AUC Netral 0,71–0,75 dan PR-AUC Netral dua
   kali prevalensi, stabil di ketiga set. AUC Reversal dan Continuation hanya 0,52–0,63.
3. **Arah tidak dapat diprediksi.** AUC arah 0,53 (OOF), 0,59 (2024), dan 0,48 (uji). Tanpa daya beda
   arah, aturan keputusan tidak punya dasar untuk memilih Reversal atau Continuation.
4. **Aturan keputusan condong ke Reversal, dan ketepatan Reversal di bawah titik impas.** Di uji, 129
   dari 150 transaksi adalah Reversal, dengan ketepatan 18,6% (impas 33,3%).
5. **Hasil 2024 adalah pengecualian, bukan pola.** 2024 punya porsi Reversal tertinggi (27,3%), dan di
   tahun itu SM paling baik. Di uji porsi Reversal 18,2% dan selalu-Continuation (S2) yang paling baik.
6. **RQ2 tidak didukung di set mana pun.** SM tidak pernah sekaligus lebih baik daripada S0 dan S1.
7. **Mengubah m_rev tidak memperbaiki hasil** (pasca-hoc). Nilai m_rev hanya menggeser campuran
   Reversal dan Continuation. Di uji, nilai terbaik (0) tetap rugi dan kalah dari selalu-Continuation.

Semua angka ini **eksploratif**. Model A adalah bagian dari eksplorasi FVG pasca-tesis; data uji sudah
pernah dibuka untuk tesis sebelum eksplorasi ini.

## 7. Pemeriksaan dan cara membuat ulang

Angka dihitung ulang dari berkas yang sudah ada, lalu dicocokkan dengan acuan (toleransi 10⁻⁹):

| Angka | Hitung ulang | Acuan |
|---|---|---|
| Log loss OOF | 0,918864 | `output/ablation_rekonsiliasi.json` (A, ll_oof) |
| Log loss 2024 sesudah τ | 0,938616 | `model_akhir/param_model_akhir.json` (calib.sesudah) |
| Log loss dan Brier uji | 0,895536 / 0,528837 | `uji/20261130-154649/metrik.json` |
| ΔR SM−S0 dan SM−S1 uji, 6 spread | sama persis | `uji/20261130-154649/metrik.json` |

Skrip ada di [skrip/](skrip/):

- `hitung.py`: menyusun baris per event untuk ketiga set dan menilainya dengan
  `evaluasi_satu.evaluasi`, ditambah AUC, metrik per tahun, S2, dan sensitivitas m_rev. Keluarannya
  `runs/tesis/model/eksplorasi_fvg/evaluasi_model_a/` (`metrik_model_a.json` dan `baris_*.csv`).
- `gambar.py`: membuat 26 gambar di [gambar/](gambar/) dari `metrik_model_a.json`.

Keduanya hanya membaca keluaran yang sudah ada. Tidak ada model yang dilatih ulang, dan `kunci_uji/`
tidak dibaca. Jalankan dari akar repo dengan Python venv `Pemodelan PDH-PDL` (LightGBM dan matplotlib):

```bash
PYTHONPATH=src "../Pemodelan PDH-PDL/.venv/bin/python" docs/evaluasi_model_a_218/skrip/hitung.py runs
```

```bash
"../Pemodelan PDH-PDL/.venv/bin/python" docs/evaluasi_model_a_218/skrip/gambar.py runs docs/evaluasi_model_a_218/gambar
```
