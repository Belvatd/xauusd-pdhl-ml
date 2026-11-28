"""Eksekusi tunggal data uji 2025–2026 dan evaluasi RQ1/RQ2 (Gradient Boosting dan LSTM).

Modul:
    protokol         rantai verifikasi arsip Kunci-1, Kunci-2, kunci uji; penerbit izin buka
    data_uji         satu-satunya pembaca `kunci_uji/` + pelabelan event uji (aturan Kunci-1)
    pekerja          menjalankan pekerja prediksi per interpreter (GB: lightgbm, LSTM: torch)
    beku             log pembukaan, berkas prediksi beku hanya-baca, aturan sekali jalan
    bootstrap        bootstrap klaster mingguan
    metrik_peluang   log loss, Brier, ECE, reliabilitas, metrik klasifikasi
    metrik_strategi  R bersih, biaya spread, spread impas, drawdown
    evaluasi         seluruh tabel RQ1/RQ2 dari berkas beku
    gladi            gladi pada kalibrasi 2024: alur yang sama, dicocokkan dengan artefak tersimpan
    laporan, gambar  laporan Markdown dan PNG

Orkestrator hanya memakai pustaka standar. Data uji hanya terbaca lewat `data_uji.muat_terkunci`
dengan izin dari `protokol.terbitkan_izin`, yang hanya terbit bila `--buka-data-uji` diberikan dan
seluruh segel cocok.
"""
