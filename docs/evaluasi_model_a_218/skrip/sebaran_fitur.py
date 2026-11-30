"""Sebaran fitur per kelas di data pengembangan 2016–2023 (deskriptif, label dev).

Gambar 1: densitas tiap fitur menurut kelas aktual, dengan AUC arah (Reversal vs Continuation) dan
AUC Netral univariat di judul panel.
Gambar 2: porsi Reversal di antara Reversal + Continuation per kuintil fitur, dengan IK Wilson 95%
dan garis 1/3 (nilai yang diharapkan pada harga acak dengan barrier 2:1).

    python sebaran_fitur.py <runs/tesis> <folder keluaran>
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
KELAS = ("Reversal", "Continuation", "Netral")
WARNA = dict(zip(KELAS, ("#2a78d6", "#eb6834", "#1baf7a")))
FITUR = [
    ("f13_wick_penolakan", "f13 wick penolakan"),
    ("f10_penetrasi", "f10 penetrasi (ATR)"),
    ("f09_posisi_close", "f09 posisi close"),
    ("c1_body_sentuhan", "c1 body candle sentuhan"),
    ("f07_momentum_pendekatan", "f07 momentum pendekatan"),
    ("a1_tren_harian_5", "a1 tren harian 5 hari"),
    ("f06_rezim_volatilitas", "f06 rezim volatilitas"),
    ("f02_rentang_hari_sebelumnya", "f02 rentang hari sebelumnya"),
    ("f08_waktu_sejak_open_sesi", "f08 jam sejak open sesi"),
    ("f03_jarak_level_open_sesi", "f03 jarak level–open sesi"),
    ("MS5_jarak_swing_terus", "MS5 jarak swing di luar level"),
    ("MS6_jarak_swing_balik", "MS6 jarak swing sisi balik"),
]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 8.5, "axes.titlesize": 9})

with open(RUN / "model/eksplorasi_ms/data/fitur_ms_dev.csv", encoding="utf-8") as f:
    F = {r["event_id"]: r for r in csv.DictReader(f)}
with open(RUN / "data/labels_dev.csv", encoding="utf-8") as f:
    L = {r["event_id"]: r["label"] for r in csv.DictReader(f)}
ids = [i for i in F if i in L]


def auc(skor, pos):
    o = np.argsort(skor, kind="mergesort")
    s, p = np.asarray(skor)[o], np.asarray(pos)[o]
    r = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    n1 = p.sum()
    return (r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(p) - n1))


def nilai(c):
    return [(float(F[i][c]), L[i]) for i in ids if F[i][c] != ""]


def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kotak(ax):
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- gambar 1
fig, axs = plt.subplots(3, 4, figsize=(13, 8.6))
for ax, (c, nama) in zip(axs.flat, FITUR):
    v = nilai(c)
    x = np.array([a for a, _ in v])
    lo, hi = np.percentile(x, [1, 99])
    diskret = len(set(x)) <= 25
    bins = (np.arange(min(x) - .5, max(x) + 1.5) if diskret else np.linspace(lo, hi, 26))
    for k in KELAS:
        xs = np.clip([a for a, y in v if y == k], bins[0], bins[-1])
        ax.hist(xs, bins=bins, density=True, histtype="step", lw=1.6, color=WARNA[k],
                label=f"{k} ({len(xs)})")
    arah = [(a, y == "Reversal") for a, y in v if y != "Netral"]
    a_arah = auc([a for a, _ in arah], [y for _, y in arah])
    a_net = auc([a for a, _ in v], [y == "Netral" for _, y in v])
    ax.set_title(f"{nama}\nAUC arah {a_arah:.3f} · AUC Netral {a_net:.3f}", loc="left")
    ax.set_yticks([])
    kotak(ax)
axs[0, 0].legend(fontsize=7.5, frameon=False)
fig.suptitle("Sebaran fitur menurut kelas aktual (dev 2016–2023, 1.841 event)", x=.01, ha="left",
             fontsize=12, fontweight="bold")
fig.text(.01, .005, "Densitas per kelas (garis bertangga); nilai di luar persentil 1–99 dipotong ke "
         "tepi. AUC 0,5 = tidak membedakan; arah = Reversal vs Continuation, positif = Reversal.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .96))
fig.savefig(OUT / "sebaran_fitur_per_kelas.png", dpi=150)

# ---------------------------------------------------------------- gambar 2
fig, axs = plt.subplots(3, 4, figsize=(13, 8.6), sharey=True)
for ax, (c, nama) in zip(axs.flat, FITUR):
    v = [(a, y) for a, y in nilai(c) if y != "Netral"]
    x = np.array([a for a, _ in v])
    y = np.array([b == "Reversal" for _, b in v])
    tepi = np.unique(np.percentile(x, [0, 20, 40, 60, 80, 100]))
    idx = np.clip(np.searchsorted(tepi, x, side="right") - 1, 0, len(tepi) - 2)
    xs, ps, los, his, ns = [], [], [], [], []
    for b in range(len(tepi) - 1):
        m = idx == b
        if m.sum() < 20:
            continue
        k, n = int(y[m].sum()), int(m.sum())
        lo, hi = wilson(k, n)
        xs.append(b + 1)
        ps.append(k / n)
        los.append(k / n - lo)
        his.append(hi - k / n)
        ns.append(n)
    ax.errorbar(xs, ps, yerr=[los, his], fmt="o-", color="#2a78d6", ms=4, lw=1.4, capsize=2)
    ax.axhline(1 / 3, color=INK2, lw=1, ls="--")
    ax.axhline(y.mean(), color="#eb6834", lw=1, ls=":")
    ax.set_title(nama, loc="left")
    ax.set_xticks(xs, [f"Q{q}" for q in xs])
    ax.set_ylim(0, .55)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    kotak(ax)
fig.suptitle("Porsi Reversal (di antara Reversal + Continuation) per kuintil fitur, dev 2016–2023",
             x=.01, ha="left", fontsize=12, fontweight="bold")
fig.text(.01, .005, "Titik = porsi Reversal, batang = IK Wilson 95%. Garis putus = 1/3 (harga acak, "
         "barrier 2:1); titik-titik oranye = rata-rata dev. Fitur pembeda arah akan menghasilkan garis "
         "yang naik atau turun jelas.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .96))
fig.savefig(OUT / "porsi_reversal_per_kuintil.png", dpi=150)
print("ok")
