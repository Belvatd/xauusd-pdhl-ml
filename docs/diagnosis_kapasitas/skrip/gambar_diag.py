"""Gambar diagnosis kapasitas dan proyeksi.

    python gambar_diag.py <folder hasil> <proyeksi.csv> <folder keluaran>
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HASIL, PROY, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
SURF, INK2, GRID = "#fcfcfb", "#52514e", "#e4e3df"
BIRU, ORANYE, AQUA, ABU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 8.5})

H = {**json.loads((HASIL / "kapasitas_lgbm.json").read_text()),
     **json.loads((HASIL / "kapasitas_rf.json").read_text())}
URUT = ["LGBM model A", "LGBM sedang", "RF teregularisasi", "LGBM sangat fleksibel", "RF penuh"]


def singkat(k):
    for u in URUT:
        if k.startswith(u.replace("RF", "Random Forest")):
            return u
    return k


fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, tugas in zip(axs, ("Reversal vs Continuation", "Netral vs lainnya (kontrol positif)")):
    rows = {singkat(k.split(" | ")[1]): v for k, v in H.items() if k.startswith(tugas)}
    x = np.arange(len(URUT))
    w = .2
    for i, (kunci, warna, nm) in enumerate((("auc_latih", BIRU, "latih, label asli"),
                                            ("acak_auc_latih", ABU, "latih, label diacak"),
                                            ("auc_validasi", ORANYE, "validasi, label asli"),
                                            ("acak_auc_validasi", "#e6c2b3", "validasi, label diacak"))):
        v = [rows[u][kunci] for u in URUT]
        ax.bar(x + (i - 1.5) * w, v, w * .92, color=warna, label=nm)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1.5) * w, vi + .01, f"{vi:.2f}", ha="center", fontsize=6.5, color=INK2,
                    rotation=90)
    ax.axhline(.5, color=INK2, lw=1, ls="--")
    ax.set_xticks(x, [u.replace(" ", "\n", 1) for u in URUT], fontsize=7.5)
    ax.set_ylim(.4, 1.12)
    ax.set_title(tugas, loc="left", fontsize=10, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=.6)
axs[0].set_ylabel("AUC")
axs[0].legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
fig.text(.01, -.02, "Model makin fleksibel dari kiri ke kanan. Latih = AUC in-sample rata-rata 5 lipatan; "
         "validasi = AUC gabungan 2019–2023. Label diacak = rata-rata 5 pengacakan label latih.",
         fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "kapasitas_latih_vs_validasi.png", dpi=150, bbox_inches="tight")

with open(PROY, encoding="utf-8") as f:
    R = list(csv.DictReader(f))
lab = np.array([r["label"] for r in R])
get = lambda c: np.array([float(r[c]) for r in R])  # noqa: E731
pc1, pc2, t1, t2, la, ln = (get(c) for c in ("pc1", "pc2", "tsne1", "tsne2", "lda_arah", "lda_netral"))
ring = json.loads((HASIL / "proyeksi_ringkas.json").read_text())

fig, axs = plt.subplots(2, 3, figsize=(13, 8.4))
m = lab != "Netral"
for baris, (judul, kelas) in enumerate((
        ("Reversal (biru) vs Continuation (oranye)", [("Continuation", ORANYE), ("Reversal", BIRU)]),
        ("Netral (hijau) vs lainnya (abu-abu)", [("lain", ABU), ("Netral", AQUA)]))):
    for kol, (x, y, nm) in enumerate(((pc1, pc2, "PCA"), (t1, t2, "t-SNE"))):
        ax = axs[baris, kol]
        for k, w in kelas:
            sel = (lab == k) if k != "lain" else (lab != "Netral")
            if baris == 0:
                sel = sel & m
            ax.scatter(x[sel], y[sel], s=5, color=w, alpha=.55, lw=0, label=k)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{nm}: {judul}", loc="left", fontsize=9)
    ax = axs[baris, 2]
    d = la if baris == 0 else ln
    bins = np.linspace(np.percentile(d, 1), np.percentile(d, 99), 40)
    for k, w in kelas:
        sel = (lab == k) if k != "lain" else (lab != "Netral")
        if baris == 0:
            sel = sel & m
        ax.hist(np.clip(d[sel], bins[0], bins[-1]), bins=bins, density=True, histtype="stepfilled",
                alpha=.45, color=w, label=k)
    a = ring["lda_auc_arah_insample"] if baris == 0 else ring["lda_auc_netral_insample"]
    ax.set_title(f"LDA 1D (pemisah linier terbaik, in-sample)\nAUC {a:.3f}", loc="left", fontsize=9)
    ax.set_yticks([])
    ax.legend(fontsize=7.5, frameon=False)
fig.suptitle("Proyeksi fitur blok A (dev 2016–2023, fitur distandarkan)", x=.01, ha="left",
             fontsize=12, fontweight="bold")
fig.text(.01, .005, f"PCA 2 komponen menjelaskan {sum(ring['pca_varians']):.0%} varians. t-SNE perplexity 30. "
         f"AUC kNN (25 tetangga, ruang fitur asli): arah {ring['knn_auc_arah']:.3f}, Netral "
         f"{ring['knn_auc_netral']:.3f}.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .96))
fig.savefig(OUT / "proyeksi_pca_tsne_lda.png", dpi=150)
print("ok")
