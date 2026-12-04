"""Hubungan antar-fitur model A: (1) di data, (2) di struktur pohon, (3) interaksi SHAP. EKSPLORATIF.

Deskriptif: hanya data dev 2016-2023 dan model akhir tersegel (`model_A.txt`). Kalibrasi 2024 dan data
uji tidak dibaca. Tidak ada yang dilatih ulang dan tidak ada berkas run yang diubah.

1. Data      : kekuatan hubungan tiap pasangan fitur + pengelompokan hierarkis.
               numerik-numerik = korelasi Spearman; kategori-numerik = rasio korelasi (eta);
               kategori-kategori = Cramer's V.
2. Pohon     : pasangan fitur induk-anak di dalam pohon yang sama, ditimbang gain pemisahan anak.
3. SHAP      : nilai interaksi SHAP (Shapley interaction index, sama dengan TreeSHAP
               "tree_path_dependent"), dihitung langsung dari struktur pohon. Dicek: nilai SHAP per
               kolom dari perhitungan ini harus sama dengan `pred_contrib` bawaan LightGBM.

    PYTHONPATH=src python hubungan_fitur.py <runs/fvg_2_1_12> <folder keluaran>
"""
import itertools
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model.model_a_gb import ablation  # noqa: E402
from model.model_a_gb.spesifikasi import BLOK_A, KATEGORI  # noqa: E402
from pdhl_data import common  # noqa: E402

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
E = RUN / "model" / "eksplorasi_fvg"
OUT.mkdir(parents=True, exist_ok=True)
NAMA = {f: f.replace("_", " ", 1).replace("_", " ") for f in BLOK_A}
KOLOM = ablation.kolom(BLOK_A)
FITUR_KOLOM = [next(f for f in BLOK_A if c == f or c.startswith(f + "=")) for c in KOLOM]
IDX = {f: i for i, f in enumerate(BLOK_A)}
N = len(BLOK_A)

rows = common.load_model_csv(E / "data" / "fitur_dev.csv")
X = np.asarray([ablation.encode(r, BLOK_A) for r in rows], float)


# ---------------------------------------------------------------- 1. hubungan di data
def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def eta(kat, num):
    """Rasio korelasi: akar porsi ragam `num` (peringkat) yang dijelaskan kategori."""
    r = rankdata(num)
    tot = ((r - r.mean()) ** 2).sum()
    antar = sum(len(r[kat == k]) * (r[kat == k].mean() - r.mean()) ** 2 for k in np.unique(kat))
    return float(math.sqrt(antar / tot)) if tot else 0.0


def cramers_v(a, b):
    ka, kb = np.unique(a), np.unique(b)
    t = np.array([[np.sum((a == x) & (b == y)) for y in kb] for x in ka], float)
    harap = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    chi = ((t - harap) ** 2 / harap).sum()
    return float(math.sqrt(chi / (t.sum() * (min(len(ka), len(kb)) - 1))))


nilai = {f: (np.array([r[f] for r in rows]) if f in KATEGORI
             else np.array([float(r[f]) for r in rows])) for f in BLOK_A}
A = np.eye(N)                                   # bertanda untuk numerik-numerik, 0..1 untuk kategori
for i, j in itertools.combinations(range(N), 2):
    a, b = BLOK_A[i], BLOK_A[j]
    ka, kb = a in KATEGORI, b in KATEGORI
    v = cramers_v(nilai[a], nilai[b]) if ka and kb else eta(nilai[a], nilai[b]) if ka else \
        eta(nilai[b], nilai[a]) if kb else spearman(nilai[a], nilai[b])
    A[i, j] = A[j, i] = v
jarak = 1 - np.abs(A)
np.fill_diagonal(jarak, 0)
Z = hierarchy.linkage(squareform(jarak, checks=False), method="average")
urut = hierarchy.leaves_list(Z)
klaster = hierarchy.fcluster(Z, t=0.5, criterion="distance")       # |hubungan| rata-rata >= 0,5


# ---------------------------------------------------------------- 2. pasangan di dalam pohon
model = lgb.Booster(model_file=str(E / "model_akhir" / "model_A.txt"))
if model.feature_name() != [f"Column_{i}" for i in range(len(KOLOM))] and model.feature_name() != KOLOM:
    print("nama fitur model:", model.feature_name()[:5], "...")
pohon = model.dump_model()["tree_info"]
G_pasang = np.zeros((N, N))                      # [induk, anak] = gain pemisahan anak
G_akar = np.zeros(N)
n_pasang = np.zeros((N, N), int)


def telusuri(node, induk=None):
    if "split_feature" not in node:
        return
    f = IDX[FITUR_KOLOM[node["split_feature"]]]
    if induk is None:
        G_akar[f] += node["split_gain"]
    else:
        G_pasang[induk, f] += node["split_gain"]
        n_pasang[induk, f] += 1
    for k in ("left_child", "right_child"):
        telusuri(node[k], f)


for t in pohon:
    telusuri(t["tree_structure"])
gain_total = G_akar.sum() + G_pasang.sum()
P_sim = G_pasang + G_pasang.T                    # pasangan tanpa arah
np.fill_diagonal(P_sim, np.diag(G_pasang))       # induk dan anak fitur yang sama


# ---------------------------------------------------------------- 3. interaksi SHAP
def pemain(node, s=None):
    s = set() if s is None else s
    if "split_feature" in node:
        s.add(node["split_feature"])
        pemain(node["left_child"], s)
        pemain(node["right_child"], s)
    return sorted(s)


def cacah(node):
    return node["internal_count"] if "split_feature" in node else node["leaf_count"]


def harap(node, S):
    """E[pohon | kolom di S diketahui]; kolom lain dirata-ratakan menurut cacah data latih."""
    if "split_feature" not in node:
        return np.full(len(X), node["leaf_value"])
    kiri, kanan = harap(node["left_child"], S), harap(node["right_child"], S)
    c = node["split_feature"]
    if c in S:
        if node["decision_type"] != "<=":
            raise ValueError(f"jenis pemisahan tidak didukung: {node['decision_type']}")
        return np.where(X[:, c] <= node["threshold"], kiri, kanan)
    cl, cr = cacah(node["left_child"]), cacah(node["right_child"])
    return (cl * kiri + cr * kanan) / (cl + cr)


n_kelas = model.num_model_per_iteration()
phi = np.zeros((n_kelas, len(X), len(KOLOM)))                      # nilai SHAP per kolom
inter = np.zeros((n_kelas, len(X), N, N))                          # efek pasangan (Φij + Φji) per fitur
for t in pohon:
    k, akar = t["tree_index"] % n_kelas, t["tree_structure"]
    P = pemain(akar)
    M = len(P)
    v = {S: harap(akar, set(S)) for r in range(M + 1) for S in itertools.combinations(P, r)}
    for i in P:
        lain = [p for p in P if p != i]
        for r in range(M):
            w = math.factorial(r) * math.factorial(M - r - 1) / math.factorial(M)
            for S in itertools.combinations(lain, r):
                phi[k, :, i] += w * (v[tuple(sorted(S + (i,)))] - v[S])
    for i, j in itertools.combinations(P, 2):
        fi, fj = IDX[FITUR_KOLOM[i]], IDX[FITUR_KOLOM[j]]
        if fi == fj:
            continue
        lain = [p for p in P if p not in (i, j)]
        tot = np.zeros(len(X))
        for r in range(M - 1):
            w = math.factorial(r) * math.factorial(M - r - 2) / math.factorial(M - 1)   # = 2 x bobot Φij
            for S in itertools.combinations(lain, r):
                tot += w * (v[tuple(sorted(S + (i, j)))] - v[tuple(sorted(S + (i,)))]
                            - v[tuple(sorted(S + (j,)))] + v[S])
        inter[k, :, fi, fj] += tot
        inter[k, :, fj, fi] += tot

acuan = model.predict(X, pred_contrib=True).reshape(len(X), n_kelas, len(KOLOM) + 1)
beda = max(float(np.abs(phi[k] - acuan[:, k, :-1]).max()) for k in range(n_kelas))
if beda > 1e-6:
    sys.exit(f"nilai SHAP tidak cocok dengan LightGBM (beda maksimum {beda:.2e})")
print(f"nilai SHAP per kolom cocok dengan pred_contrib LightGBM (beda maksimum {beda:.1e})")

S_inter = np.abs(inter).mean(1).sum(0)                              # rata-rata |efek| per event, jumlah kelas
phi_fitur = np.zeros((n_kelas, len(X), N))
for c, f in enumerate(FITUR_KOLOM):
    phi_fitur[:, :, IDX[f]] += phi[:, :, c]
utama = phi_fitur - inter.sum(3) / 2                                # efek utama Φii
S_utama = np.abs(utama).mean(1).sum(0)
S_total = np.abs(phi_fitur).mean(1).sum(0)


# ---------------------------------------------------------------- keluaran angka
def pasangan(Mx, n=15, mutlak=True):
    ps = [(BLOK_A[i], BLOK_A[j], float(Mx[i, j])) for i, j in itertools.combinations(range(N), 2)]
    return sorted(ps, key=lambda p: -(abs(p[2]) if mutlak else p[2]))[:n]


hasil = {
    "n_event_dev": len(rows), "n_pohon": len(pohon), "beda_shap_vs_lightgbm": beda,
    "data": {"urutan": [BLOK_A[i] for i in urut],
             "klaster": {str(k): [BLOK_A[i] for i in range(N) if klaster[i] == k]
                         for k in sorted(set(klaster)) if (klaster == k).sum() > 1},
             "pasangan_teratas": pasangan(A),
             "matriks": {BLOK_A[i]: {BLOK_A[j]: float(A[i, j]) for j in range(N)} for i in range(N)}},
    "pohon": {"gain_total": float(gain_total), "porsi_gain_akar": float(G_akar.sum() / gain_total),
              "porsi_gain_anak": float(G_pasang.sum() / gain_total),
              "gain_akar": {BLOK_A[i]: float(G_akar[i] / gain_total) for i in range(N)},
              "pasangan_teratas": [(a, b, g / gain_total) for a, b, g in pasangan(P_sim)],
              "arah_teratas": sorted([(BLOK_A[i], BLOK_A[j], float(G_pasang[i, j] / gain_total),
                                       int(n_pasang[i, j])) for i in range(N) for j in range(N)
                                      if G_pasang[i, j] > 0], key=lambda p: -p[2])[:15]},
    "shap": {"satuan": "skor mentah (log-odds), rata-rata |efek| per event, dijumlah atas 3 kelas",
             "total_utama": float(S_utama.sum()), "total_interaksi": float(np.triu(S_inter, 1).sum()),
             "porsi_interaksi": float(np.triu(S_inter, 1).sum() / (S_utama.sum() + np.triu(S_inter, 1).sum())),
             "efek_total": {BLOK_A[i]: float(S_total[i]) for i in range(N)},
             "efek_utama": {BLOK_A[i]: float(S_utama[i]) for i in range(N)},
             "interaksi_per_fitur": {BLOK_A[i]: float(S_inter[i].sum() / 2) for i in range(N)},
             "pasangan_teratas": pasangan(S_inter)},
}
(OUT / "hubungan_fitur.json").write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- gambar
def label(i):
    f = BLOK_A[i]
    return NAMA[f] + (" *" if f in KATEGORI else "")


def peta(ax, Mx, idx, cmap, vmin, vmax, fmt, ambang, diag=True):
    D = Mx[np.ix_(idx, idx)].astype(float)
    if not diag:
        D = np.where(np.eye(N, dtype=bool), np.nan, D)
    im = ax.imshow(D, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(N), [label(i) for i in idx], rotation=90, fontsize=7.5)
    ax.set_yticks(range(N), [label(i) for i in idx], fontsize=7.5)
    for a in range(N):
        for b in range(N):
            if a != b and not np.isnan(D[a, b]) and abs(D[a, b]) >= ambang:
                gelap = abs(D[a, b]) > 0.6 * max(abs(vmin), abs(vmax))
                ax.text(b, a, fmt(D[a, b]), ha="center", va="center", fontsize=6,
                        color="white" if gelap else "black")
    ax.set_xticks(np.arange(-.5, N), minor=True)
    ax.set_yticks(np.arange(-.5, N), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    return im


# gambar 1
fig = plt.figure(figsize=(9.2, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 6], width_ratios=[30, 1], hspace=0.02, wspace=0.03)
axd = fig.add_subplot(gs[0, 0])
hierarchy.dendrogram(Z, ax=axd, no_labels=True, color_threshold=0.5, above_threshold_color="#888888")
axd.axhline(0.5, color="#b2182b", lw=0.8, ls="--")
axd.set_ylabel("1 − |hubungan|", fontsize=8)
axd.tick_params(labelsize=7)
for s in ("top", "right", "bottom"):
    axd.spines[s].set_visible(False)
axd.set_xticks([])
ax = fig.add_subplot(gs[1, 0])
im = peta(ax, A, list(urut), "RdBu_r", -1, 1, lambda v: f"{v:+.2f}".replace(".", ","), 0.3)
fig.colorbar(im, cax=fig.add_subplot(gs[1, 1])).ax.tick_params(labelsize=7)
fig.suptitle("Hubungan antar-fitur di data dev (1.751 event)\nSpearman untuk fitur angka; "
             "* fitur kategori: kekuatan hubungan 0–1 tanpa tanda. Angka ditulis bila |nilai| ≥ 0,3",
             fontsize=10, y=0.985)
fig.savefig(OUT / "h1_hubungan_data.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# gambar 2 dan 3 memakai urutan yang sama dengan gambar 1
for nama, Mx, judul, satuan in (
        ("h2_pasangan_pohon.png", P_sim / gain_total * 100,
         "Pasangan fitur di dalam pohon yang sama (300 pohon model akhir)\n"
         "% dari total gain model, dari pemisahan anak sesudah pemisahan induk. Angka ditulis bila ≥ 0,5%",
         "% gain"),
        ("h3_interaksi_shap.png", S_inter / np.triu(S_inter, 1).sum() * 100,
         "Interaksi SHAP antar-fitur (model akhir, data dev)\n"
         "% dari total interaksi; rata-rata |efek gabungan| per event. Angka ditulis bila ≥ 1%",
         "% interaksi")):
    fig, ax = plt.subplots(figsize=(9.2, 8.6))
    amb = 0.5 if "pohon" in nama else 1.0
    im = peta(ax, Mx, list(urut), "YlOrRd", 0, float(np.nanmax(np.where(np.eye(N, dtype=bool), 0, Mx))),
              lambda v: f"{v:.1f}".replace(".", ","), amb, diag=False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label=satuan).ax.tick_params(labelsize=7)
    ax.set_title(judul, fontsize=10)
    fig.savefig(OUT / nama, dpi=160, bbox_inches="tight")
    plt.close(fig)

print(json.dumps({k: hasil[k] for k in ("n_event_dev", "n_pohon")}))
print("klaster data:", hasil["data"]["klaster"])
print("pohon: akar", round(hasil["pohon"]["porsi_gain_akar"], 3), "anak", round(hasil["pohon"]["porsi_gain_anak"], 3))
for a, b, g in hasil["pohon"]["pasangan_teratas"][:10]:
    print(f"  pohon {a:28s} {b:28s} {g:.2%}")
print("shap porsi interaksi", round(hasil["shap"]["porsi_interaksi"], 3))
for a, b, g in hasil["shap"]["pasangan_teratas"][:10]:
    print(f"  shap  {a:28s} {b:28s} {g:.4f}  r_data {A[IDX[a], IDX[b]]:+.2f}")
