"""Proyeksi 2D (PCA, t-SNE) dan 1D (LDA) fitur blok A, plus AUC kNN leave-one-out. Butuh scikit-learn.

Fitur distandarkan (z-score) di seluruh dev 2016–2023. LDA dan PCA dipasang di seluruh data (in-sample:
pemisahan terbaik yang mungkin secara linier). AUC kNN memakai 25 tetangga di ruang fitur asli,
tanpa menghitung titik itu sendiri.

    python proyeksi.py <runs/tesis> <keluaran.csv> <ringkasan.json>
"""
import csv
import json
import sys

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from data_diag import auc, muat

runs, keluar, ringkas = sys.argv[1:4]
X, lab, tahun, nama = muat(runs)
Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)

pca = PCA(n_components=2, random_state=1).fit(Z)
P = pca.transform(Z)
T = TSNE(n_components=2, perplexity=30, init="pca", random_state=1).fit_transform(Z)
m = lab != "Netral"
lda_arah = LinearDiscriminantAnalysis().fit(Z[m], lab[m] == "Reversal")
lda_net = LinearDiscriminantAnalysis().fit(Z, lab == "Netral")
D_arah = lda_arah.decision_function(Z)
D_net = lda_net.decision_function(Z)


def knn_auc(Zs, y, k=25):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Zs)
    _, idx = nn.kneighbors(Zs)
    skor = y[idx[:, 1:]].mean(1)
    return auc(skor, y)


hasil = {
    "pca_varians": [float(v) for v in pca.explained_variance_ratio_],
    "lda_auc_arah_insample": auc(D_arah[m], lab[m] == "Reversal"),
    "lda_auc_netral_insample": auc(D_net, lab == "Netral"),
    "knn_auc_arah": knn_auc(Z[m], (lab[m] == "Reversal").astype(float)),
    "knn_auc_netral": knn_auc(Z, (lab == "Netral").astype(float)),
}
print(json.dumps(hasil, indent=1))
with open(ringkas, "w", encoding="utf-8") as f:
    json.dump(hasil, f, indent=1)
with open(keluar, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["label", "tahun", "pc1", "pc2", "tsne1", "tsne2", "lda_arah", "lda_netral"])
    for i in range(len(lab)):
        w.writerow([lab[i], tahun[i], P[i, 0], P[i, 1], T[i, 0], T[i, 1], D_arah[i], D_net[i]])
