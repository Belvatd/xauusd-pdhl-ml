"""UMAP 2D fitur blok A (dev 2016–2023), diwarnai per kelas. Butuh umap-learn, scikit-learn, matplotlib.

Dua versi: semua kolom blok A (termasuk one-hot sesi dan hari) dan kolom numerik saja, karena kolom
kategori cenderung membentuk gugus sendiri. AUC kNN (25 tetangga) dihitung di ruang UMAP 2D.

    python umap_diag.py <runs/tesis> <gambar.png> <ringkasan.json>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import umap  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from data_diag import auc, muat  # noqa: E402

runs, keluar, ringkas = sys.argv[1:4]
X, lab, _, nama = muat(runs)
SURF, INK2 = "#fcfcfb", "#52514e"
BIRU, ORANYE, AQUA, ABU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"


def knn_auc(E, y, k=25):
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)
    return auc(y[idx[:, 1:]].mean(1), y)


versi = {"semua kolom blok A": np.ones(len(nama), bool),
         "kolom numerik saja (tanpa sesi/hari)": np.array(["=" not in n for n in nama])}
fig, axs = plt.subplots(2, 2, figsize=(12, 11), facecolor=SURF)
hasil = {}
m = lab != "Netral"
for baris, (judul, kol) in enumerate(versi.items()):
    Z = X[:, kol]
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    E = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=1).fit_transform(Z)
    hasil[judul] = {"knn_auc_arah": knn_auc(E[m], (lab[m] == "Reversal").astype(float)),
                    "knn_auc_netral": knn_auc(E, (lab == "Netral").astype(float))}
    for kol_ax, (sub, kelas, kunci) in enumerate((
            ("Reversal (biru) vs Continuation (oranye)",
             [("Continuation", ORANYE), ("Reversal", BIRU)], "knn_auc_arah"),
            ("Netral (hijau) vs lainnya (abu-abu)", [("lain", ABU), ("Netral", AQUA)], "knn_auc_netral"))):
        ax = axs[baris, kol_ax]
        for k, w in kelas:
            sel = (lab == k) if k != "lain" else (lab != "Netral")
            if kol_ax == 0:
                sel = sel & m
            ax.scatter(E[sel, 0], E[sel, 1], s=5, color=w, alpha=.55, lw=0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(SURF)
        ax.set_title(f"UMAP, {judul}\n{sub} · AUC kNN {hasil[judul][kunci]:.3f}", loc="left",
                     fontsize=9.5)
fig.suptitle("UMAP fitur blok A (dev 2016–2023, fitur distandarkan)", x=.01, ha="left",
             fontsize=12, fontweight="bold")
fig.text(.01, .005, "n_neighbors 30, min_dist 0,1. AUC kNN = 25 tetangga terdekat di ruang UMAP 2D "
         "(0,5 = kelas bercampur rata).", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .96))
fig.savefig(keluar, dpi=150)
with open(ringkas, "w", encoding="utf-8") as f:
    json.dump(hasil, f, indent=1, ensure_ascii=False)
print(json.dumps(hasil, indent=1, ensure_ascii=False))
