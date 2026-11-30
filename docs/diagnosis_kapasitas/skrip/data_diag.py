"""Data bersama diagnosis kapasitas: fitur blok A (model A) + label dev 2016–2023. Hanya csv + numpy."""
import csv
from pathlib import Path

import numpy as np

KATEGORI = {"f04_sesi": ("Asia", "London", "NewYork"),
            "f05_hari": ("Senin", "Selasa", "Rabu", "Kamis", "Jumat")}
BLOK_A = ["f01_jenis_level", "c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan",
          "f10_penetrasi", "f09_posisi_close", "f03_jarak_level_open_sesi", "f06_rezim_volatilitas",
          "f07_momentum_pendekatan", "d1_body_d1", "d2_wick_d1", "f02_rentang_hari_sebelumnya",
          "a1_tren_harian_5", "a6_seberang_tersentuh", "f04_sesi", "f05_hari",
          "f08_waktu_sejak_open_sesi"]
TAHUN_VAL = (2019, 2020, 2021, 2022, 2023)


def muat(runs):
    runs = Path(runs)
    with open(runs / "model/eksplorasi_ms/data/fitur_ms_dev.csv", encoding="utf-8") as f:
        F = list(csv.DictReader(f))
    with open(runs / "data/labels_dev.csv", encoding="utf-8") as f:
        L = {r["event_id"]: r["label"] for r in csv.DictReader(f)}
    X, nama = [], []
    for c in BLOK_A:
        nama += [f"{c}={v}" for v in KATEGORI[c]] if c in KATEGORI else [c]
    for r in F:
        baris = []
        for c in BLOK_A:
            if c in KATEGORI:
                if r[c] not in KATEGORI[c]:
                    raise ValueError(f"{r['event_id']}: {c}={r[c]!r}")
                baris += [float(r[c] == v) for v in KATEGORI[c]]
            else:
                baris.append(float(r[c]))
        X.append(baris)
    X = np.array(X)
    lab = np.array([L[r["event_id"]] for r in F])
    tahun = np.array([int(r["session_date"][:4]) for r in F])
    if not np.isfinite(X).all():
        raise ValueError("ada nilai tidak berhingga di blok A")
    return X, lab, tahun, nama


def lipatan(tahun):
    """(tahun validasi, indeks latih, indeks validasi): latih = semua tahun sebelum tahun validasi."""
    for y in TAHUN_VAL:
        yield y, np.where(tahun < y)[0], np.where(tahun == y)[0]


def auc(skor, pos):
    skor, pos = np.asarray(skor, float), np.asarray(pos, bool)
    o = np.argsort(skor, kind="mergesort")
    s = skor[o]
    r = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    p = pos[o]
    n1 = p.sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(p) - n1)))
