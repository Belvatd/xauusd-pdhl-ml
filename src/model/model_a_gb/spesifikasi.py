"""Parameter terkunci dan daftar fitur model A (`docs/RENCANA_EKSPLORASI_FVG.md`, commit 47e4de1).

Mengubah nilai di sini sesudah fitur dihitung harus dicatat sebagai adendum.
"""
from model.gradient_boosting.fitur import HARI, SESI

MOMENTUM_LAG = 6           # f07
VOL_N = 120                # f06
TREN_SESI = 5              # a1

BLOK_A = ["f01_jenis_level", "c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan",
          "f10_penetrasi", "f09_posisi_close", "f03_jarak_level_open_sesi",
          "f06_rezim_volatilitas", "f07_momentum_pendekatan", "d1_body_d1", "d2_wick_d1",
          "f02_rentang_hari_sebelumnya", "a1_tren_harian_5", "a6_seberang_tersentuh",
          "f04_sesi", "f05_hari", "f08_waktu_sejak_open_sesi"]
FITUR = BLOK_A
KATEGORI = {"f04_sesi": SESI, "f05_hari": HARI}
HIMPUNAN = {"A": BLOK_A}
