"""Paragraf bacaan per model untuk tulis_laporan.py. Angka di sini disalin dari klasifikasi.json."""

CATATAN = {
"gb": {
"ringkasan": """1. **Akurasi GB tidak lebih baik daripada selalu menebak Continuation.** Di OOF dan uji GB bahkan
   sedikit di bawahnya (0,574 lawan 0,584; 0,622 lawan 0,639). Reversal hampir tidak pernah ditebak:
   15 kali di OOF, nol di 2024 dan uji.
2. **Metrik tahan ketidakseimbangan menunjukkan kemampuan sangat kecil.** Kappa 0,04 / 0,05 / 0,01 dan
   MCC 0,06 / 0,10 / 0,02. Di uji keduanya praktis nol.
3. **Kemampuan nyata hanya di kelas Netral** (ROC-AUC 0,73 / 0,75 / 0,68).
4. **Reversal tidak terbedakan dari Continuation.** AUC arah 0,514 / 0,581 / 0,499, dan di uji aturan
   keputusan memilih Reversal pada porsi yang hampir sama untuk event yang aktualnya Reversal (37%) dan
   Continuation (34%).""",
"distribusi": """**Penjelasan.** Continuation adalah kelas mayoritas (55–64%), dan tebakan GB jauh lebih timpang
(93–95% Continuation). Peluang Reversal GB tidak pernah cukup tinggi untuk menang argmax: p_rev tertinggi
0,55 di OOF dan sekitar 0,38–0,40 di 2024 dan uji, sedangkan p_cont hampir selalu di atas 0,38. Ini
gabungan ketidakseimbangan kelas dan lemahnya sinyal arah.""",
"konfusi": """**Penjelasan.** Hampir semua event, apa pun kelas aktualnya, jatuh di kolom Continuation. Di uji,
97% event Reversal dan 93% event Netral ditebak Continuation. Dari 15 tebakan Reversal di OOF, hanya 4
yang benar. Diagonal Netral kecil (4–26 event).""",
"keseluruhan": """**Bacaan.**

- **Akurasi** GB sama dengan atau sedikit di bawah selalu-Continuation di ketiga set. Akurasi 62% di
  uji hanya cerminan porsi Continuation (64%).
- **Balanced accuracy** 0,34–0,36, hanya sedikit di atas 1/3. Kenaikannya datang dari recall Netral.
- **Macro-F1** 0,29–0,31, di atas selalu-Continuation (0,24–0,26) karena F1 Netral tidak nol.
- **Kappa dan MCC** di OOF kecil tetapi di atas 0 (IK tidak memuat 0). Di 2024 dan uji IK-nya memuat
  0, dan di uji nilainya praktis nol (kappa 0,010, MCC 0,018).

Setelah ketidakseimbangan kelas diperhitungkan, GB hanya sedikit di atas kebetulan di data
pengembangan, dan tidak terbedakan dari kebetulan di data uji.""",
"per_kelas": """**Bacaan per kelas.**

- **Reversal:** recall 0–2% dan F1 hampir 0. Spesifisitas 0,99–1,00 bukan prestasi, melainkan akibat
  model hampir tidak pernah menebak Reversal.
- **Continuation:** recall 0,94–0,97 karena hampir semua ditebak Continuation. Presisinya (0,56–0,64)
  praktis sama dengan porsi Continuation di set itu. Spesifisitas 0,05–0,09 berarti hampir semua event
  yang bukan Continuation ikut ditebak Continuation.
- **Netral:** presisi 0,38 (OOF) dan 0,42 (2024), sekitar dua kali porsi Netral. Di uji presisinya
  turun ke 0,25 dengan recall 7%.""",
"roc": """**Bacaan.** Netral satu-satunya kelas dengan ROC-AUC jelas di atas 0,5 (0,68–0,75) dan PR-AUC di
atas prevalensinya (0,28–0,36 lawan 0,18–0,19). ROC-AUC Reversal 0,52–0,62 dan Continuation 0,56–0,57.
ROC-AUC Netral turun dari 0,75 (2024) ke 0,68 (uji).""",
"arah": """**Bacaan.** AUC arah 0,514 (OOF), 0,581 (2024), dan 0,499 (uji). GB tidak bisa mengurutkan event
Reversal di atas event Continuation. Nilai 2024 yang lebih tinggi tidak bertahan di uji.""",
"prior": """**Bacaan.**

- **Baris Netral jelas berbeda:** 71–77% event Netral tertebak Netral.
- **Baris Reversal dan Continuation hampir sama.** Di OOF event Reversal ditebak Rev/Cont/Net =
  32/36/32%, dan event Continuation 31/33/37%. Di uji 24/24/52% lawan 31/22/47%. GB memperlakukan
  kedua kelas dengan pola yang sama.
- Balanced accuracy dan kappa naik dibanding argmax biasa, tetapi kenaikannya dari Netral.""",
"aturan": """**Bacaan.**

- Aturan keputusan paling sering memilih Reversal, kebalikan dari argmax. Ini karena nilai harapan
  Reversal memakai rasio hasil 2:1 ditambah kontribusi event Netral.
- **Di uji, event Reversal dipilih sebagai Reversal 37% dan event Continuation 34%**, praktis sama.
  Aturan memilih Reversal tanpa memandang apakah harga benar-benar berbalik.
- Presisi transaksi Reversal 19,6% (OOF), 30,0% (2024), dan 19,8% (uji), semuanya di bawah titik
  impas 33,3%.""",
"temuan": """1. Secara argmax, GB tesis setara dengan "selalu menebak Continuation", dan Reversal hampir tidak
   pernah ditebak.
2. Kappa dan MCC kecil di data pengembangan dan praktis nol di data uji.
3. Kemampuan yang nyata hanya pada kelas Netral (ROC-AUC 0,68–0,75; 71–77% Netral tertebak setelah
   koreksi prior). Kemampuan ini sedikit melemah di uji.
4. Reversal dan Continuation tidak dapat dibedakan: AUC arah sekitar 0,5 di OOF dan uji, baris konfusi
   keduanya hampir identik setelah koreksi prior, dan aturan keputusan memilih Reversal dengan porsi
   yang sama untuk keduanya.
5. Masalahnya bukan pada ambang atau ketidakseimbangan kelas, tetapi pada informasi arah dalam fitur.""",
},
"lstm": {
"ringkasan": """1. **Akurasi LSTM setara dengan selalu menebak Continuation.** Di OOF sedikit di atas (0,590 lawan 0,584,
   IK memuat keduanya); di uji sedikit di bawah (0,622 lawan 0,639). **Reversal tidak pernah ditebak**
   di ketiga set.
2. **Metrik tahan ketidakseimbangan menunjukkan kemampuan kecil.** Kappa 0,06 / 0,09 / 0,06 dan MCC
   0,11 / 0,14 / 0,08. IK di OOF dan 2024 tidak memuat 0; di uji memuat 0.
3. **Kemampuan nyata terutama di kelas Netral** (ROC-AUC 0,73 / 0,69 / 0,64), dengan presisi Netral
   tertinggi 0,52 di 2024.
4. **Reversal tidak terbedakan dari Continuation.** AUC arah 0,513 / 0,520 / 0,469, dan di uji aturan
   keputusan memilih Reversal pada porsi yang sama (48%) untuk event yang aktualnya Reversal maupun
   Continuation.""",
"distribusi": """**Penjelasan.** Continuation adalah kelas mayoritas (55–64%), dan tebakan LSTM jauh lebih timpang
(91–94% Continuation). LSTM sama sekali tidak menebak Reversal: p_rev tertinggi hanya 0,40 di OOF, 0,45
di 2024, dan 0,37 di uji, sedangkan p_cont jarang di bawah 0,35–0,41. Porsi tebakan Netral lebih besar
di 2024 dan uji (9%) daripada di OOF (6%).""",
"konfusi": """**Penjelasan.** Hampir semua event jatuh di kolom Continuation. Di uji, 95% event Reversal dan 82%
event Netral ditebak Continuation. Kolom Reversal kosong di ketiga set. Diagonal Netral 11–30 event.""",
"keseluruhan": """**Bacaan.**

- **Akurasi** LSTM berada di sekitar selalu-Continuation: sedikit di atas di OOF dan 2024, sedikit di
  bawah di uji. Akurasi 62% di uji hanya cerminan porsi Continuation (64%).
- **Balanced accuracy** 0,37–0,40. Kenaikan dari 1/3 seluruhnya dari recall Netral, karena recall
  Reversal nol.
- **Macro-F1** 0,32–0,35, di atas selalu-Continuation (0,24–0,26) berkat F1 Netral.
- **Kappa dan MCC** kecil (kategori "slight"). IK di OOF dan 2024 tidak memuat 0; di uji memuat 0.

Setelah ketidakseimbangan kelas diperhitungkan, LSTM sedikit di atas kebetulan di data pengembangan,
dan di data uji tidak terbedakan dari kebetulan pada IK 95%.""",
"per_kelas": """**Bacaan per kelas.**

- **Reversal:** tidak pernah ditebak, sehingga recall dan F1 nol dan presisi tidak terdefinisi.
  Spesifisitas 1,00 adalah akibat model tidak pernah mencoba.
- **Continuation:** recall 0,92–0,97. Presisinya (0,56–0,65) praktis sama dengan porsi Continuation di
  set itu. Spesifisitas 0,09–0,12.
- **Netral:** presisi 0,47 (OOF) dan 0,52 (2024), lebih dari dua kali porsi Netral. Di uji presisinya
  0,35 dengan recall 18%.""",
"roc": """**Bacaan.** Netral satu-satunya kelas dengan ROC-AUC jelas di atas 0,5 (0,64–0,73) dan PR-AUC di atas
prevalensinya (0,29–0,40 lawan 0,18–0,19). ROC-AUC Reversal 0,50–0,60 dan Continuation 0,52–0,59.
ROC-AUC Netral turun bertahap dari 0,73 (OOF) ke 0,69 (2024) dan 0,64 (uji).""",
"arah": """**Bacaan.** AUC arah 0,513 (OOF), 0,520 (2024), dan 0,469 (uji). LSTM tidak bisa mengurutkan event
Reversal di atas event Continuation di set mana pun; di uji nilainya di bawah 0,5.""",
"prior": """**Bacaan.**

- **Baris Netral jelas berbeda:** 63–74% event Netral tertebak Netral.
- **Baris Reversal dan Continuation hampir sama.** Di OOF event Reversal ditebak Rev/Cont/Net =
  40/25/36%, dan event Continuation 37/26/37%. Di uji 32/8/60% lawan 34/11/55%.
- Pada LSTM, koreksi prior hampir mengosongkan kolom Continuation di 2024 dan uji. Peluang LSTM sesudah
  τ (1,238) lebih rata, sehingga pembagian dengan prior menggeser hampir semua tebakan ke Reversal dan
  Netral. Akibatnya akurasi turun tajam (0,30 dan 0,26), tetapi pola "Reversal = Continuation" tetap.""",
"aturan": """**Bacaan.**

- Aturan keputusan hampir hanya memilih Reversal atau Abstain. Continuation hanya dipilih 35 kali di
  OOF, nol di 2024, dan 7 kali di uji.
- **Di uji, event Reversal dan event Continuation sama-sama dipilih sebagai Reversal pada porsi 48%.**
  Aturan memilih Reversal tanpa memandang apakah harga benar-benar berbalik.
- Presisi transaksi Reversal 18,6% (OOF), 26,2% (2024), dan 18,6% (uji), semuanya di bawah titik impas
  33,3%.""",
"temuan": """1. Secara argmax, LSTM tesis setara dengan "selalu menebak Continuation", dan Reversal tidak pernah
   ditebak di set mana pun.
2. Kappa dan MCC kecil; di data pengembangan sedikit di atas 0, di data uji IK-nya memuat 0.
3. Kemampuan yang nyata terutama pada kelas Netral (ROC-AUC 0,64–0,73, presisi Netral sampai 0,52),
   dan kemampuan ini melemah dari OOF ke uji.
4. Reversal dan Continuation tidak dapat dibedakan: AUC arah 0,47–0,52, baris konfusi keduanya hampir
   identik setelah koreksi prior, dan aturan keputusan memilih Reversal dengan porsi sama (48%) untuk
   keduanya di uji.
5. Masalahnya bukan pada ambang atau ketidakseimbangan kelas, tetapi pada informasi arah dalam input
   model.""",
},
}
