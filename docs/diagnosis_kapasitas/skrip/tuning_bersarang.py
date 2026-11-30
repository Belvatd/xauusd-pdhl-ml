"""Tuning bersarang LightGBM biner untuk arah (README Bagian 4). Dev 2016–2023 + 2024; data uji tidak dibaca.

    PYTHONPATH=src python tuning_bersarang.py <runs/tesis> <keluaran.json>
"""
import csv
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

from data_diag import auc
from pdhl_data import common

RUNS, KELUAR = Path(sys.argv[1]), sys.argv[2]
KATEGORI = {"f04_sesi": ("Asia", "London", "NewYork"),
            "f05_hari": ("Senin", "Selasa", "Rabu", "Kamis", "Jumat"),
            "MS7_break_saat_sentuh": ("tidak", "BOS", "CHoCH")}
BLOK_A = ["f01_jenis_level", "c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan",
          "f10_penetrasi", "f09_posisi_close", "f03_jarak_level_open_sesi", "f06_rezim_volatilitas",
          "f07_momentum_pendekatan", "d1_body_d1", "d2_wick_d1", "f02_rentang_hari_sebelumnya",
          "a1_tren_harian_5", "a6_seberang_tersentuh", "f04_sesi", "f05_hari", "f08_waktu_sejak_open_sesi"]
GRUP = ("ab", "lk", "vo", "ap", "mt", "wf")
DALAM, LUAR = (2019, 2020, 2021), (2022, 2023)
N_KONF, N_ACAK = 40, 5


def muat(split):
    F = {r["event_id"]: dict(r) for r in common.load_model_csv(RUNS / f"model/eksplorasi_ms/data/fitur_ms_{split}.csv")}
    for g in GRUP:
        with open(RUNS / f"model/fitur_arah_baru/{g}_{split}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                F[r.pop("event_id")].update(r)
    L = {r["event_id"]: r["label"] for r in common.load_model_csv(RUNS / f"data/labels_{split}.csv")}
    ids = [i for i in F if L[i] != "Netral"]
    return F, ids, np.array([L[i] == "Reversal" for i in ids]), np.array([int(F[i]["session_date"][:4]) for i in ids])


def encode(F, ids, cols):
    X = []
    for i in ids:
        b = []
        for c in cols:
            v = F[i][c]
            if c in KATEGORI:
                b += [float(v == k) for k in KATEGORI[c]]
            else:
                b.append(math.nan if v == "" else float(v))
        X.append(b)
    return np.array(X)


def konfigurasi():
    rng = np.random.default_rng(7)
    out = [dict(num_leaves=4, max_depth=2, learning_rate=0.05, n=100, min_data_in_leaf=50,
                feature_fraction=1.0, lambda_l2=0.0, nama="model A")]
    for k in range(N_KONF):
        out.append(dict(num_leaves=int(rng.integers(4, 64)), max_depth=-1,
                        learning_rate=float(10 ** rng.uniform(-2, -1)), n=int(rng.integers(100, 801)),
                        min_data_in_leaf=int(rng.integers(10, 201)), feature_fraction=float(rng.uniform(.5, 1)),
                        lambda_l2=float(rng.uniform(0, 10)), nama=f"acak{k}"))
    return out


def latih(X, y, p):
    q = {k: v for k, v in p.items() if k not in ("n", "nama")}
    m = lgb.train({**q, "objective": "binary", "verbose": -1, "seed": 1, "deterministic": True,
                   "force_row_wise": True, "num_threads": 4}, lgb.Dataset(X, label=y.astype(int)),
                  num_boost_round=p["n"])
    return m.predict


def auc_tahun(X, y, th, p, tahun):
    return [auc(latih(X[th < t], y[th < t], p)(X[th == t]), y[th == t]) for t in tahun]


def luar(X, y, th, X24, y24, p):
    sk, yy = [], []
    for t in LUAR:
        sk += list(latih(X[th < t], y[th < t], p)(X[th == t]))
        yy += list(y[th == t])
    return auc(sk, yy), auc(latih(X, y, p)(X24), y24)


def main():
    F, ids, y, th = muat("dev")
    F24, ids24, y24, _ = muat("calib")
    with open(RUNS / "model/eksplorasi_ms/output/seleksi_rekonsiliasi.json", encoding="utf-8") as f:
        s_bintang = json.load(f)["terpilih"]
    calon = [c for c in F[ids[0]] if c[:2] in ("AB", "LK", "VO", "AP", "MT", "WF") or c.startswith("MS")]
    himp = {"A": BLOK_A, "S*": s_bintang, "SEMUA": BLOK_A + calon}
    konf = konfigurasi()
    hasil = {}
    for nama, cols in himp.items():
        X, X24 = encode(F, ids, cols), encode(F24, ids24, cols)
        dalam = [(float(np.mean(auc_tahun(X, y, th, p, DALAM))), p) for p in konf]
        terbaik = max(dalam[1:], key=lambda d: d[0])
        a_luar, a_24 = luar(X, y, th, X24, y24, terbaik[1])
        b_luar, b_24 = luar(X, y, th, X24, y24, konf[0])
        hasil[nama] = {"n_kolom": len(cols), "auc_dalam_terbaik": terbaik[0], "konfigurasi": terbaik[1],
                       "auc_dalam_model_A": dalam[0][0], "auc_luar_2022_2023": a_luar, "auc_2024": a_24,
                       "model_A_luar_2022_2023": b_luar, "model_A_2024": b_24,
                       "lolos": a_luar > .55 and a_24 > .55 and a_luar > b_luar and a_24 > b_24}
        print(nama, json.dumps({k: v for k, v in hasil[nama].items() if k != "konfigurasi"}), flush=True)
    X = encode(F, ids, himp["SEMUA"])
    rng = np.random.default_rng(99)
    acak = []
    for _ in range(N_ACAK):
        ya = rng.permutation(y)
        acak.append(max(float(np.mean(auc_tahun(X, ya, th, p, DALAM))) for p in konf[1:]))
    hasil["null_auc_dalam_terbaik_SEMUA"] = acak
    print("null (label acak) AUC dalam terbaik, SEMUA:", [round(a, 3) for a in acak])
    with open(KELUAR, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
