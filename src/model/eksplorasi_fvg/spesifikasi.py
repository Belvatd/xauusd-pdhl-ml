"""Parameter terkunci eksplorasi FVG (`docs/RENCANA_EKSPLORASI_FVG.md`, commit 47e4de1).

Mengubah nilai di sini sesudah fitur dihitung harus dicatat sebagai adendum.
"""
from model.gradient_boosting.fitur import HARI, SESI

LABEL = {"a": 2.0, "b": 1.0, "T": 8, "k": 0}     # skema tesis 2/1/8

FVG_MIN_ATR = 0.2          # ukuran minimum zona, kali ATR14 timeframe sendiri pada candle ke-3
LOOKBACK_H1 = 120          # candle H1
LOOKBACK_D = 20            # sesi
JEDA_MAKS_JAM = 2          # FVG H1 dibuang bila hours_since_prev candle ke-2/ke-3 > 2 (akhir pekan)
K_ATR = 5.57               # batas cari F1/F2, ATR H1: median ATR harian/ATR H1 event dev 2016-2023
STOP_ATR = LABEL["b"]      # batas stop (continuation) dalam ATR H1
MOMENTUM_LAG = 6           # f07
VOL_N = 120                # f06
TREN_SESI = 5              # a1

BLOK_A = ["f01_jenis_level", "c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan",
          "f10_penetrasi", "f09_posisi_close", "f03_jarak_level_open_sesi",
          "f06_rezim_volatilitas", "f07_momentum_pendekatan", "d1_body_d1", "d2_wick_d1",
          "f02_rentang_hari_sebelumnya", "a1_tren_harian_5", "a6_seberang_tersentuh",
          "f04_sesi", "f05_hari", "f08_waktu_sejak_open_sesi"]
BLOK_F = ["F1_fvg_reversal", "F2_fvg_cont_luar_stop", "F3_kedalaman_isi", "F4_posisi_close_zona",
          "F5_level_dalam_fvg_h1", "F6_level_dalam_fvg_d"]
FITUR = BLOK_A + BLOK_F
BOLEH_KOSONG = frozenset(BLOK_F[:4])           # kosong = tidak ada FVG yang memenuhi
KATEGORI = {"f04_sesi": SESI, "f05_hari": HARI}
HIMPUNAN = {"A": BLOK_A, "A+F": BLOK_A + BLOK_F}

# Aturan ablation (ditetapkan sebelum walk-forward): setiap himpunan memilih konfigurasinya sendiri
# dengan aturan GB tesis; blok F "membantu" bila log loss OOF A+F < A pada >= 3 dari 5 lipatan.
MIN_LIPATAN_MEMBANTU = 3
