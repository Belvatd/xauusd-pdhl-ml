# Laporan Metrik Klasifikasi Model A, Label 1/1/12 (EKSPLORATIF)

Model A adalah model Gradient Boosting (LightGBM) eksplorasi FVG dengan 17 fitur blok A. Laporan ini
membahas versi **label 1/1/12**: target 1 ATR, stop 1 ATR, batas waktu 12 bar H1. Labelnya tiga kelas:
**Reversal**, **Continuation**, dan **Netral**.

Pengembangan dan pengujian model ini sudah dilakukan pada 30 November 2026, lalu dicatat di
[HASIL_EKSPLORASI_FVG.md](../HASIL_EKSPLORASI_FVG.md) Bagian 9 dan 10:

- run `runs/fvg_1_1_12/`, data pengembangan 2016–2023;
- konfigurasi terpilih `d2_n100_m20`;
- τ = 1,093;
- data uji dibuka sekali di `uji/20261130-161021`.

Laporan ini **tidak melatih ulang** model dan **tidak membuka data uji lagi**. Semua angka dihitung dari
prediksi yang tersimpan. Strukturnya sama dengan laporan model A label 2/1/8
([../evaluasi_model_a_218/KLASIFIKASI_MODEL_A_2_1_8.md](../evaluasi_model_a_218/KLASIFIKASI_MODEL_A_2_1_8.md)),
ditambah satu bagian khusus untuk metrik biner (Bagian 8).

## 0. Ringkasan

| | OOF 2019–2023 | Validasi 2024 | Uji 2025–Jul 2026 |
|---|---|---|---|
| Jumlah event (Rev / Cont / Net) | 1.100 (511 / 569 / 20) | 216 (104 / 109 / 3) | 330 (137 / 191 / 2) |
| Akurasi model A (3 kelas) | 0,512 | 0,519 | 0,530 |
| Akurasi "selalu Continuation" | 0,517 | 0,505 | 0,579 |
| Akurasi biner Rev vs Cont [IK 95%] | 0,521 [0,490; 0,554] | 0,526 [0,454; 0,593] | 0,534 [0,474; 0,597] |
| Balanced accuracy biner | 0,517 | 0,523 | 0,516 |
| MCC biner [IK 95%] | 0,035 [−0,026; 0,101] | 0,047 [−0,097; 0,183] | 0,032 [−0,083; 0,160] |
| AUC arah | 0,538 | 0,500 | 0,501 |
| Ketepatan transaksi aturan keputusan (δ = 0,1) | 52,7% (657 transaksi) | 46,7% (90) | 51,1% (139) |

**Inti temuan:**

1. **Label 1/1/12 praktis biner.** Netral hanya 0,6–1,8% event, sehingga yang dinilai pada dasarnya
   tebakan arah.
2. **Berbeda dengan label 2/1/8, model A 1/1/12 sering menebak Reversal** (467 / 82 / 129 kali),
   karena kedua kelas hampir seimbang. Tetapi tebakannya **tidak lebih tepat daripada lempar koin**:
   akurasi biner 0,52–0,53, MCC 0,03–0,05, dan IK semua metrik memuat titik kebetulan.
3. **Di uji, akurasi model (0,530) di bawah selalu-Continuation (0,579).** Porsi Continuation naik ke
   58% di 2025–2026, dan model tidak mengikutinya.
4. **AUC arah 0,54 / 0,50 / 0,50.** Model tidak bisa mengurutkan event Reversal di atas event
   Continuation.
5. **Aturan keputusan memilih aksi tanpa daya beda.** Di uji, event yang aktualnya Reversal dan
   Continuation diperlakukan hampir sama, dan ketepatan transaksinya (51,1%) hanya di sekitar titik
   impas 50%.

## 1. Data dan cara membaca

| Set | Isi | Peluang yang dinilai |
|---|---|---|
| **OOF 2019–2023** | Lima lipatan walk-forward: tiap tahun diprediksi model yang dilatih dari 2016 sampai tahun sebelumnya | Mentah (tanpa kalibrasi) |
| **Validasi 2024** | Model akhir (latih 2016–2023) memprediksi 2024. Log loss yang dihitung ulang (0,757368) sama dengan catatan model akhir | Sesudah temperature scaling (τ = 1,093, dicari di 2024) |
| **Uji 2025–Jul 2026** | Model akhir yang sama, berkas prediksi dari pembukaan 30 Nov. Akurasi (0,530) dan macro-F1 (0,343) sama dengan catatan pembukaan | Sesudah τ |

Ada empat cara mengubah peluang menjadi kelas:

- **Argmax 3 kelas** (Bagian 3–6): kelas dengan peluang tertinggi.
- **Argmax setelah koreksi prior** (Bagian 9): peluang dibagi frekuensi kelas data latih 2016–2023
  (Reversal 46,8%, Continuation 51,5%, Netral 1,7%).
- **Biner Reversal vs Continuation** (Bagian 8): Netral dikeluarkan, tebakan Reversal bila
  p_rev > p_cont. Ini bacaan paling sesuai untuk label yang praktis biner.
- **Aturan keputusan** (Bagian 10): aksi Reversal/Continuation/Abstain berdasarkan nilai harapan dengan
  ambang δ = 0,1R. Untuk 1/1/12 (a = b = 1), titik impas kedua aksi 50%.

IK 95% memakai bootstrap klaster mingguan, 1.000 ulangan.

## 2. Distribusi kelas aktual dan kelas tebakan

![Distribusi](klasifikasi/k01_distribusi_aktual_prediksi.png)

| Set | Aktual Rev / Cont / Net | Tebakan argmax Rev / Cont / Net |
|---|---|---|
| OOF | 511 / 569 / 20 (46 / 52 / 2%) | 467 / 633 / 0 (42 / 58 / 0%) |
| 2024 | 104 / 109 / 3 (48 / 50 / 1%) | 82 / 134 / 0 (38 / 62 / 0%) |
| Uji | 137 / 191 / 2 (42 / 58 / 1%) | 129 / 201 / 0 (39 / 61 / 0%) |

**Penjelasan.**

- Reversal dan Continuation hampir seimbang, dan Netral sangat jarang. Model tidak pernah menebak
  Netral: p_net tertinggi hanya 0,16–0,23.
- Sebaran tebakan Reversal/Continuation (38–42% / 58–62%) mirip dengan sebaran aktual. Jadi model
  tidak "terkunci" di satu kelas seperti pada label 2/1/8.
- Peluang Reversal berada di rentang yang sempit di sekitar 0,5: persentil 5–95 sebesar 0,32–0,64 di
  OOF dan 0,37–0,59 di uji. Model hampir tidak pernah yakin.

## 3. Matriks konfusi argmax (3 kelas)

![Konfusi argmax](klasifikasi/k02_konfusi_argmax.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 225 (44%) | 286 (56%) | 0 | 42 (40%) | 62 (60%) | 0 | 56 (41%) | 81 (59%) | 0 |
| Cont | 231 (41%) | 338 (59%) | 0 | 39 (36%) | 70 (64%) | 0 | 72 (38%) | 119 (62%) | 0 |
| Net | 11 (55%) | 9 (45%) | 0 | 1 (33%) | 2 (67%) | 0 | 1 (50%) | 1 (50%) | 0 |

**Penjelasan.**

- Ini bukti paling langsung bahwa model tidak membedakan arah. **Baris Reversal dan baris Continuation
  hampir sama.** Di uji, event Reversal ditebak Reversal 41% dan event Continuation ditebak Reversal
  38%, hanya beda 3 poin persen. Di OOF bedanya 44% lawan 41%.
- Kalau model punya daya beda, baris Reversal akan lebih banyak jatuh di kolom Reversal, dan baris
  Continuation di kolom Continuation.

## 4. Metrik keseluruhan (3 kelas)

![Metrik keseluruhan](klasifikasi/k06_metrik_keseluruhan.png)

| Metrik | OOF [IK 95%] | 2024 [IK 95%] | Uji [IK 95%] | Selalu Continuation (OOF / 2024 / Uji) |
|---|---|---|---|---|
| Akurasi | 0,512 [0,481; 0,544] | 0,519 [0,446; 0,585] | 0,530 [0,471; 0,592] | 0,517 / 0,505 / 0,579 |
| Balanced accuracy | 0,345 [0,325; 0,367] | 0,349 | 0,344 | 0,333 |
| Macro-F1 | 0,341 [0,320; 0,363] | 0,343 [0,294; 0,386] | 0,343 [0,303; 0,383] | 0,227 / 0,224 / 0,244 |
| Weighted-F1 | 0,505 | 0,508 | 0,526 | 0,353 / 0,338 / 0,424 |
| Cohen's kappa | 0,034 [−0,025; 0,098] | 0,045 [−0,094; 0,172] | 0,032 [−0,082; 0,155] | 0 |
| MCC | 0,034 [−0,025; 0,098] | 0,046 [−0,094; 0,181] | 0,032 [−0,082; 0,156] | 0 |

Penjelasan tiap metrik:

- **Akurasi** = porsi tebakan yang benar. Model A sedikit di bawah selalu-Continuation di OOF, sedikit
  di atas di 2024, dan **jelas di bawah di uji** (0,530 lawan 0,579). Di uji porsi Continuation naik ke
  58%, sedangkan model tetap menebak Reversal di sekitar 39% event.
- **Balanced accuracy** = rata-rata recall ketiga kelas. Karena Netral tidak pernah ditebak, nilai
  maksimalnya praktis 2/3. Nilai 0,34–0,35 setara dengan rata-rata recall Rev/Cont sekitar 0,52, yaitu
  hampir lempar koin. Di 2024 dan uji, IK-nya tidak dilaporkan: dengan hanya 2–3 event Netral, banyak
  ulangan bootstrap tidak memuat Netral sama sekali, sehingga IK-nya tidak bermakna.
- **Macro-F1** 0,34 lebih tinggi daripada selalu-Continuation (0,22–0,24) karena model menebak dua
  kelas, bukan karena tebakannya lebih tepat.
- **Weighted-F1** juga lebih tinggi daripada selalu-Continuation karena alasan yang sama.
- **Kappa dan MCC** = kesesuaian dan korelasi tebakan dengan label setelah faktor kebetulan
  dikeluarkan. Nilainya 0,03–0,05, dan **IK di ketiga set memuat 0**. Model tidak terbedakan dari
  kebetulan.

## 5. Metrik per kelas

![Per kelas](klasifikasi/k05_metrik_per_kelas.png)

| Set | Kelas | Aktual | Ditebak | Presisi | Recall | Spesifisitas | F1 |
|---|---|---|---|---|---|---|---|
| OOF | Reversal | 511 | 467 | 0,48 | 0,44 | 0,59 | 0,46 |
| | Continuation | 569 | 633 | 0,53 | 0,59 | 0,44 | 0,56 |
| | Netral | 20 | 0 | – | 0,00 | 1,00 | 0,00 |
| 2024 | Reversal | 104 | 82 | 0,51 | 0,40 | 0,64 | 0,45 |
| | Continuation | 109 | 134 | 0,52 | 0,64 | 0,40 | 0,58 |
| | Netral | 3 | 0 | – | 0,00 | 1,00 | 0,00 |
| Uji | Reversal | 137 | 129 | 0,43 | 0,41 | 0,62 | 0,42 |
| | Continuation | 191 | 201 | 0,59 | 0,62 | 0,41 | 0,61 |
| | Netral | 2 | 0 | – | 0,00 | 1,00 | 0,00 |

Penjelasan:

- **Presisi** = dari yang ditebak kelas k, berapa yang benar k.
- **Recall** = dari yang aktualnya k, berapa yang tertebak.
- **Spesifisitas** = dari yang aktualnya bukan k, berapa yang tidak ditebak k.

Bacaan:

- **Presisi tiap kelas praktis sama dengan porsi kelas itu.** Presisi Reversal 0,48 / 0,51 / 0,43
  lawan porsi Reversal 0,46 / 0,48 / 0,42. Presisi Continuation 0,53 / 0,52 / 0,59 lawan porsi
  0,52 / 0,50 / 0,58. Artinya tebakan model tidak lebih tepat daripada menebak acak dengan proporsi
  kelas yang sama.
- **Recall dan spesifisitas saling mencerminkan.** Recall Reversal 0,41 dan spesifisitas Reversal 0,62
  di uji. Jumlah keduanya sekitar 1, yang merupakan ciri tebakan tanpa daya beda.
- **Netral** tidak pernah ditebak. Dengan hanya 2–20 event, metrik kelas ini tidak bisa dibaca.

## 6. ROC-AUC dan PR-AUC per kelas

![ROC](klasifikasi/k07_roc_per_kelas.png)

![PR](klasifikasi/k08_pr_per_kelas.png)

| Set | ROC-AUC Rev | ROC-AUC Cont | ROC-AUC Net | PR-AUC Rev (prevalensi) | PR-AUC Cont (prev.) | PR-AUC Net (prev.) |
|---|---|---|---|---|---|---|
| OOF | 0,534 | 0,539 | 0,663 | 0,497 (0,46) | 0,561 (0,52) | 0,045 (0,02) |
| 2024 | 0,502 | 0,501 | 0,878 | 0,495 (0,48) | 0,523 (0,50) | 0,111 (0,01) |
| Uji | 0,495 | 0,511 | 0,694 | 0,416 (0,42) | 0,595 (0,58) | 0,068 (0,01) |

Penjelasan:

- **ROC-AUC Reversal dan Continuation 0,50–0,54.** Urutan peluang model hampir acak untuk kedua kelas
  inti.
- **PR-AUC Reversal dan Continuation hampir sama dengan prevalensinya.** Di uji, PR-AUC Reversal 0,416
  lawan prevalensi 0,42.
- **ROC-AUC Netral (0,66–0,88) terlihat tinggi**, tetapi hanya dihitung dari 20 / 3 / 2 event. Nilai
  0,88 di 2024 berasal dari 3 event dan tidak bisa dipercaya. Netral di label ini juga tidak relevan
  untuk keputusan.

## 7. AUC arah: Reversal vs Continuation

![ROC arah](klasifikasi/k09_roc_arah.png)

| Set | AUC arah |
|---|---|
| OOF 2019–2023 | 0,538 |
| Validasi 2024 | 0,500 |
| Uji 2025–Jul 2026 | 0,501 |

**Penjelasan.** Untuk label 1/1/12, AUC arah adalah metrik paling penting, karena hampir semua event
adalah Reversal atau Continuation. Nilainya 0,54 di OOF dan **tepat 0,50** di 2024 dan uji. Di data yang
tidak dipakai melatih, model sama sekali tidak bisa mengurutkan event menurut arahnya.

## 8. Metrik biner Reversal vs Continuation

Karena label praktis biner, bagian ini menilai model sebagai pengklasifikasi dua kelas: Netral
dikeluarkan, dan tebakan Reversal diberikan bila p_rev > p_cont.

![Konfusi biner](klasifikasi/k10_konfusi_biner.png)

| Metrik | OOF [IK 95%] | 2024 [IK 95%] | Uji [IK 95%] | Selalu Continuation (OOF / 2024 / Uji) |
|---|---|---|---|---|
| Akurasi | 0,521 [0,490; 0,554] | 0,526 [0,454; 0,593] | 0,534 [0,474; 0,597] | 0,527 / 0,512 / 0,582 |
| Balanced accuracy | 0,517 [0,487; 0,550] | 0,523 [0,452; 0,590] | 0,516 [0,458; 0,578] | 0,500 |
| Cohen's kappa | 0,035 [−0,026; 0,101] | 0,046 [−0,096; 0,179] | 0,032 [−0,083; 0,159] | 0 |
| MCC | 0,035 [−0,026; 0,101] | 0,047 [−0,097; 0,183] | 0,032 [−0,083; 0,160] | 0 |
| Presisi / recall Reversal | 0,49 / 0,44 | 0,52 / 0,40 | 0,44 / 0,41 | – |
| Presisi / recall Continuation | 0,54 / 0,59 | 0,53 / 0,64 | 0,60 / 0,62 | – |

Penjelasan:

- **Balanced accuracy biner** adalah ukuran yang paling adil di sini: 0,50 berarti lempar koin. Model A
  0,52 di ketiga set, dan **IK semuanya memuat 0,50**.
- **Akurasi biner di uji (0,534) di bawah selalu-Continuation (0,582).** Dengan porsi Continuation 58%
  di uji, menebak Continuation untuk semua event lebih tepat daripada model.
- **Kappa dan MCC 0,03–0,05 dengan IK memuat 0.** Tidak ada bukti bahwa tebakan arah model lebih baik
  daripada kebetulan, termasuk di OOF.
- Ini menjawab pertanyaan "apakah model bisa di atas 50%" yang pernah diajukan peneliti. Di data yang
  belum dipakai melatih, akurasi arah sekitar 52–53%, tetapi IK-nya (sekitar 45–60%) terlalu lebar
  untuk dibedakan dari 50%. Secara titik juga tidak mencapai 55%.

## 9. Matriks konfusi setelah koreksi prior

![Konfusi koreksi prior](klasifikasi/k03_konfusi_koreksi_prior.png)

| Aktual \ Tebakan | OOF: Rev | Cont | Net | 2024: Rev | Cont | Net | Uji: Rev | Cont | Net |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 219 (43%) | 199 (39%) | 93 (18%) | 40 (38%) | 34 (33%) | 30 (29%) | 53 (39%) | 40 (29%) | 44 (32%) |
| Cont | 244 (43%) | 229 (40%) | 96 (17%) | 45 (41%) | 35 (32%) | 29 (27%) | 82 (43%) | 54 (28%) | 55 (29%) |
| Net | 5 (25%) | 4 (20%) | 11 (55%) | 1 (33%) | 0 | 2 (67%) | 1 (50%) | 0 | 1 (50%) |

**Penjelasan.**

- Pada label 1/1/12, koreksi prior **tidak berguna**. Prior Netral hanya 1,7%, sehingga membagi p_net
  dengan 0,017 melambungkan Netral. Sekitar 17–32% event Reversal dan Continuation lalu ditebak Netral.
  Akibatnya akurasi turun ke 0,33–0,42, dan kappa/MCC mendekati 0 atau negatif.
- Polanya tetap: **baris Reversal dan Continuation hampir identik** (di uji 39/29/32% lawan 43/28/29%).
- Untuk label ini, bacaan biner di Bagian 8 lebih tepat daripada koreksi prior.

## 10. Konfusi aturan keputusan (cara model dipakai)

Aturan keputusan memilih Reversal atau Continuation bila nilai harapannya ≥ 0,1R, dan Abstain bila
tidak. Dengan a = b = 1, nilai harapan Reversal ≈ p_rev − p_cont, sehingga aksi hanya diambil bila
selisih peluang ≥ 0,1.

![Konfusi aturan](klasifikasi/k04_konfusi_aturan_keputusan.png)

| Aktual \ Aksi | OOF: Rev | Cont | Abstain | 2024: Rev | Cont | Abstain | Uji: Rev | Cont | Abstain |
|---|---|---|---|---|---|---|---|---|---|
| Rev | 129 (25%) | 176 (34%) | 206 (40%) | 12 (12%) | 35 (34%) | 57 (55%) | 18 (13%) | 39 (28%) | 80 (58%) |
| Cont | 120 (21%) | 217 (38%) | 232 (41%) | 12 (11%) | 30 (28%) | 67 (61%) | 29 (15%) | 53 (28%) | 109 (57%) |
| Net | 8 (40%) | 7 (35%) | 5 (25%) | 1 (33%) | 0 | 2 (67%) | 0 | 0 | 2 (100%) |

| Set | Transaksi Rev (tepat) | Transaksi Cont (tepat) | Total transaksi | Ketepatan | Cakupan | Titik impas |
|---|---|---|---|---|---|---|
| OOF | 257 (129; 50,2%) | 400 (217; 54,3%) | 657 | 52,7% | 59,7% | 50% |
| 2024 | 25 (12; 48,0%) | 65 (30; 46,2%) | 90 | 46,7% | 41,7% | 50% |
| Uji | 47 (18; 38,3%) | 92 (53; 57,6%) | 139 | 51,1% | 42,1% | 50% |

**Penjelasan.**

- **Di uji, aturan keputusan memperlakukan event Reversal dan Continuation hampir sama.**
  - Event Reversal: Rev 13% / Cont 28% / Abstain 58%.
  - Event Continuation: Rev 15% / Cont 28% / Abstain 57%.

  Pilihan aksi tidak bergantung pada arah yang sebenarnya.
- **Ketepatan transaksi berada di sekitar titik impas 50%:** 52,7% di OOF, 46,7% di 2024, dan 51,1% di
  uji. Sesudah biaya spread, hasilnya hampir nol. Ini sudah dicatat saat pembukaan uji:
  - 139 transaksi menghasilkan ΣR +3,0;
  - strategi selalu-Continuation (S2) menghasilkan ketepatan 57,9% dan ΣR +54,1;
  - S2 lebih baik di spread 0–0,5.
- Ketepatan transaksi Continuation di uji (57,6%) lebih tinggi daripada Reversal (38,3%). Ini cerminan
  porsi Continuation yang naik di 2025–2026, bukan kemampuan model. Di 2024 polanya terbalik.

## 11. Temuan

1. **Label 1/1/12 menghilangkan masalah "selalu menebak Continuation"**, karena kelas Reversal dan
   Continuation hampir seimbang. Model A menebak keduanya dengan proporsi yang wajar.
2. **Tebakannya tidak lebih tepat daripada kebetulan.** Akurasi biner 0,52–0,53, balanced accuracy
   0,52, kappa dan MCC 0,03–0,05, dan IK semuanya memuat titik kebetulan di ketiga set. Presisi tiap
   kelas sama dengan porsi kelas itu.
3. **AUC arah 0,50 di 2024 dan uji.** Di data yang tidak dipakai melatih, model tidak punya daya beda
   arah sama sekali.
4. **Di uji, model kalah dari selalu-Continuation** (akurasi 0,530 lawan 0,579; ΣR +3,0 lawan +54,1).
   Penyebabnya, porsi Continuation naik di 2025–2026 sementara model tetap menebak dengan prior
   pengembangan.
5. **Masalahnya sama dengan label 2/1/8.** Pada 2/1/8, kurangnya daya beda arah tersembunyi di balik
   tebakan "selalu Continuation". Pada 1/1/12 hal itu tampak langsung sebagai tebakan setara lempar
   koin. Mengganti label tidak menambah informasi arah dalam fitur.

Semua angka **eksploratif**. Data uji 1/1/12 sudah dibuka sekali pada 30 November 2026; laporan ini
hanya membaca berkas prediksi yang tersimpan.

## Lampiran: cara membuat ulang

Skrip di folder `skrip/`:

| Skrip | Isi |
|---|---|
| `baris_1_1_12.py` | Merakit baris per event: OOF dari `oof_A.csv`, 2024 dengan memprediksi ulang memakai model akhir (log loss dicek), uji dari berkas pembukaan |
| `docs/evaluasi_model_a_218/skrip/klasifikasi.py` (awalan `m_`, prior `819,902,30`) | Metrik 3 kelas dan gambar k01–k09 |
| `biner.py` | Metrik biner dan gambar k10 |

Angka tersimpan di `klasifikasi/klasifikasi.json` dan `klasifikasi/biner.json`.
