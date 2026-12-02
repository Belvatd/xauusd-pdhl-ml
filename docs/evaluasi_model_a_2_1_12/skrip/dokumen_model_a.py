"""Gambar dan angka tambahan untuk dokumen model A 2/1/12 sesuai docs/KETENTUAN_DOKUMEN_MODEL.md:
gain (bagian 3), sebaran fitur (4), metrik keseluruhan dengan weighted-F1 (8), metrik per kelas argmax dan
ambang prior (9), ROC/PR-AUC per kelas dengan IK (10). EKSPLORATIF; data uji tidak dibaca.

    python dokumen_model_a.py <runs/fvg_2_1_12> <folder dokumen>
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUN, DOC = Path(sys.argv[1]), Path(sys.argv[2])
E = RUN / "model" / "eksplorasi_fvg"; B = E / "evaluasi_klasifikasi"; G = DOC / "gambar"
K = ("Reversal", "Continuation", "Netral"); KS = ("Rev", "Cont", "Net")
N_BOOT, SEED = 1000, 20261117
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BIRU, ORANYE, AQUA, ABU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
WK = dict(zip(K, (BIRU, ORANYE, AQUA)))
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": ABU,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024"}
NUM = ["c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan", "f10_penetrasi", "f09_posisi_close",
       "f03_jarak_level_open_sesi", "f06_rezim_volatilitas", "f07_momentum_pendekatan", "d1_body_d1",
       "d2_wick_d1", "f02_rentang_hari_sebelumnya", "a1_tren_harian_5", "f08_waktu_sejak_open_sesi"]
KAT = {"f01_jenis_level": ["0", "1"], "a6_seberang_tersentuh": ["0", "1"],
       "f04_sesi": ["Asia", "London", "NewYork"], "f05_hari": ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]}
LK = {"f01_jenis_level": {"0": "PDL", "1": "PDH"}, "a6_seberang_tersentuh": {"0": "tidak", "1": "ya"}}
NAMA = {"f01_jenis_level": "f01 jenis level", "c1_body_sentuhan": "c1 body sentuhan", "c2_rentang_sentuhan": "c2 rentang sentuhan",
        "f13_wick_penolakan": "f13 wick penolakan", "f10_penetrasi": "f10 penetrasi", "f09_posisi_close": "f09 posisi close",
        "f03_jarak_level_open_sesi": "f03 jarak level–open sesi", "f06_rezim_volatilitas": "f06 rezim volatilitas",
        "f07_momentum_pendekatan": "f07 momentum pendekatan", "d1_body_d1": "d1 body D-1", "d2_wick_d1": "d2 wick D-1",
        "f02_rentang_hari_sebelumnya": "f02 rentang D-1", "a1_tren_harian_5": "a1 tren harian 5",
        "a6_seberang_tersentuh": "a6 seberang tersentuh", "f04_sesi": "f04 sesi", "f05_hari": "f05 hari",
        "f08_waktu_sejak_open_sesi": "f08 urutan candle sesi"}
PRIOR = np.array([482, 1077, 192]) / 1751


def baca(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def minggu(d):
    t = dt.date.fromisoformat(d)
    return (t - dt.timedelta(days=t.weekday())).isoformat()


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(s, y):
    o = np.argsort(-s, kind="mergesort"); yy = y[o]; tp = np.cumsum(yy)
    return float((tp / np.arange(1, len(yy) + 1))[yy].sum() / max(yy.sum(), 1))


def metrik(yt, yp):
    C = np.zeros((3, 3), int)
    for a, b in zip(yt, yp):
        C[a, b] += 1
    n = C.sum(); kel = {}
    for i, k in enumerate(K):
        tp = C[i, i]; fp = C[:, i].sum() - tp; fn = C[i].sum() - tp; tn = n - tp - fp - fn
        pre = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
        kel[k] = {"presisi": pre, "recall": rec, "spesifisitas": tn / (tn + fp) if tn + fp else float("nan"),
                  "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, "n": int(C[i].sum())}
    f1 = np.array([kel[k]["f1"] for k in K]); sup = np.array([kel[k]["n"] for k in K])
    return {"akurasi": np.trace(C) / n, "balanced_accuracy": float(np.nanmean([kel[k]["recall"] for k in K])),
            "macro_f1": float(f1.mean()), "weighted_f1": float((f1 * sup).sum() / sup.sum()), "per_kelas": kel}


def simpan(fig, nama):
    fig.savefig(G / nama, dpi=150, bbox_inches="tight"); plt.close(fig)


OUT = {}
# ---------- 3. gain
pm = json.loads((E / "model_akhir" / "param_model_akhir.json").read_text())["model"]["A"]
bst = lgb.Booster(model_file=str(E / "model_akhir" / pm["berkas"])); gn = bst.feature_importance("gain"); agg = {}
for n_, g in zip(bst.feature_name(), gn):
    agg[n_.split("=")[0]] = agg.get(n_.split("=")[0], 0) + 100 * g / gn.sum()
OUT["gain"] = dict(sorted(agg.items(), key=lambda t: -t[1]))
fig, ax = plt.subplots(figsize=(8, 5)); ur = list(OUT["gain"])
ax.barh(range(len(ur)), [agg[c] for c in ur], color=BIRU, height=.65)
for i, c in enumerate(ur):
    ax.text(agg[c] + .3, i, f"{agg[c]:.1f}%".replace(".", ","), va="center", fontsize=8)
ax.set_yticks(range(len(ur)), [NAMA[c] for c in ur]); ax.invert_yaxis(); ax.set_xlabel("% total gain")
ax.set_title("Kepentingan fitur model akhir A 2/1/12 (f04/f05 = jumlah kategorinya)", fontsize=10); ax.grid(axis="x", color=GRID)
simpan(fig, "s03_gain.png")
# ---------- 4. sebaran fitur
fd = {r["event_id"]: r for r in baca(E / "data" / "fitur_dev.csv")}
lab = baca(RUN / "data" / "labels_dev.csv")
ev = [(fd[r["event_id"]], r["label"]) for r in lab]; L = np.array([l for _, l in ev])
fig, axs = plt.subplots(4, 4, figsize=(13, 11)); axs = axs.ravel(); ua = {}
for ax, c in zip(axs, NUM):
    x = np.array([float(f[c]) for f, _ in ev]); lo, hi = np.quantile(x, [.02, .98]); xc = np.clip(x, lo, hi)
    bp = ax.boxplot([xc[L == k] for k in K], widths=.6, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
    for p_, k in zip(bp["boxes"], K):
        p_.set_facecolor(WK[k]); p_.set_alpha(.8)
    nn = L != "Netral"
    ua[c] = {"arah": auc(x[nn], L[nn] == "Reversal"), "netral": auc(x, L == "Netral")}
    ax.set_xticks([1, 2, 3], KS); ax.grid(axis="y", color=GRID)
    ax.set_title(f"{NAMA[c]}\nAUC arah {ua[c]['arah']:.3f} · Netral {ua[c]['netral']:.3f}".replace(".", ","), fontsize=8.6)
for ax in axs[len(NUM):]:
    ax.axis("off")
fig.suptitle(f"Sebaran 13 fitur numerik per kelas label 2/1/12 (dev 2016–2023, n {len(ev)}); ujung 2% dipotong", fontsize=10.5)
fig.tight_layout(); simpan(fig, "s04a_sebaran_fitur.png")
fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), gridspec_kw={"width_ratios": [2, 2, 3, 5]})
for ax, (c, ks) in zip(axs, KAT.items()):
    v_ = np.array([f[c] for f, _ in ev])
    for j, k in enumerate(ks):
        m_ = v_ == k; bawah = 0
        for kk in K:
            p_ = (L[m_] == kk).mean(); ax.bar(j, p_, bottom=bawah, color=WK[kk], width=.7, edgecolor=SURF, lw=1.5, label=kk if j == 0 else None)
            if p_ > .07:
                ax.text(j, bawah + p_ / 2, f"{p_:.0%}", ha="center", va="center", color="white", fontsize=8)
            bawah += p_
    ax.set_xticks(range(len(ks)), [f"{LK.get(c, {}).get(k, k)}\nn {(v_ == k).sum()}" for k in ks], fontsize=8)
    ax.set_title(NAMA[c], fontsize=9.5); ax.set_ylim(0, 1)
    if c in LK:
        xx = v_.astype(float); nn = L != "Netral"
        ua[c] = {"arah": auc(xx[nn], L[nn] == "Reversal"), "netral": auc(xx, L == "Netral")}
axs[0].set_ylabel("porsi kelas")
axs[-1].legend(frameon=False, fontsize=8, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.22))
simpan(fig, "s04b_fitur_kategori.png")
fig, ax = plt.subplots(figsize=(8.5, 5.4)); ur = sorted(ua, key=lambda c: -abs(ua[c]["netral"] - .5))
n_arah = min((L == "Reversal").sum(), (L == "Continuation").sum()); n_net = (L == "Netral").sum()
for i, c in enumerate(ur):
    for kk, col, dy, nn_ in (("arah", BIRU, -.15, n_arah), ("netral", AQUA, .15, n_net)):
        a_ = ua[c][kk]; se = math.sqrt(a_ * (1 - a_) / nn_)
        ax.plot([a_ - 1.96 * se, a_ + 1.96 * se], [i + dy] * 2, color=col, lw=1.5); ax.plot(a_, i + dy, "o", color=col, ms=6, mec="white")
ax.plot([], [], "o-", color=BIRU, label="AUC arah: Reversal vs Continuation"); ax.plot([], [], "o-", color=AQUA, label="AUC Netral: Netral vs lainnya")
ax.axvline(.5, color=INK, ls="--", lw=1); ax.set_yticks(range(len(ur)), [NAMA[c] for c in ur]); ax.invert_yaxis()
ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2); ax.grid(axis="x", color=GRID)
ax.set_xlabel("AUC satu fitur (garis = perkiraan IK 95%)")
simpan(fig, "s04c_auc_fitur.png")
OUT["auc_satu_fitur"] = ua
# ---------- 8–10
OUT["metrik"] = {}
for s in SET:
    R = baca(B / f"baris_{s}.csv")
    P = np.array([[float(r["m_p_rev"]), float(r["m_p_cont"]), float(r["m_p_net"])] for r in R])
    y = np.array([K.index(r["label"]) for r in R]); dts = [r["session_date"] for r in R]
    cara = {"argmax": P.argmax(1), "prior": (P / PRIOR).argmax(1), "mayoritas": np.full(len(y), 1)}
    H = {k: metrik(y, v) for k, v in cara.items()}
    H["roc_auc"] = {k: auc(P[:, i], y == i) for i, k in enumerate(K)}; H["pr_auc"] = {k: ap(P[:, i], y == i) for i, k in enumerate(K)}
    H["prevalensi"] = {k: float((y == i).mean()) for i, k in enumerate(K)}
    w = np.array([minggu(d) for d in dts]); u, inv = np.unique(w, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(u))]; rng = np.random.default_rng(SEED); bs = []
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))]); b_ = {}
        for k, v in cara.items():
            m_ = metrik(y[ii], v[ii])
            for mm in ("akurasi", "balanced_accuracy", "macro_f1", "weighted_f1"):
                b_[f"{k}:{mm}"] = m_[mm]
            if k != "mayoritas":
                for kk in K:
                    for mm in ("presisi", "recall", "spesifisitas", "f1"):
                        b_[f"{k}:{kk}:{mm}"] = m_["per_kelas"][kk][mm]
        for i, kk in enumerate(K):
            b_[f"roc:{kk}"] = auc(P[ii, i], y[ii] == i); b_[f"pr:{kk}"] = ap(P[ii, i], y[ii] == i)
        bs.append(b_)
    H["ik"] = {k: [float(np.nanpercentile([b[k] for b in bs], 2.5)), float(np.nanpercentile([b[k] for b in bs], 97.5))] for k in bs[0]}
    OUT["metrik"][s] = H
M = OUT["metrik"]
met = ("akurasi", "balanced_accuracy", "macro_f1", "weighted_f1"); nmm = ("Akurasi", "Balanced accuracy", "Macro-F1", "Weighted-F1")
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, mm, nm in zip(axs, met, nmm):
    x0 = 0
    for s in SET:
        for k, col, lb in (("argmax", ABU, "argmax"), ("prior", BIRU, "ambang prior"), ("mayoritas", INK2, "mayoritas")):
            v_ = M[s][k][mm]; e_ = M[s]["ik"][f"{k}:{mm}"]
            ax.bar(x0, v_, color=col, width=.8, label=lb if (s == "oof" and mm == "akurasi") else None)
            ax.errorbar(x0, v_, yerr=[[max(v_ - e_[0], 0)], [max(e_[1] - v_, 0)]], color=INK, capsize=2, lw=.9); x0 += 1
        x0 += .7
    ax.set_xticks([1, 4.7], ["OOF", "2024"]); ax.set_ylim(0, 1); ax.set_title(nm, fontsize=10); ax.grid(axis="y", color=GRID)
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.06))
simpan(fig, "s08_metrik_keseluruhan.png")
fig, axs = plt.subplots(2, 1, figsize=(13, 7.4), sharey=True)
for ax, s in zip(axs, SET):
    x0 = 0; xt = []
    for k in ("argmax", "prior"):
        for kk in K:
            pk = M[s][k]["per_kelas"][kk]
            for j, (mm, col) in enumerate((("presisi", BIRU), ("recall", ORANYE), ("spesifisitas", ABU), ("f1", INK))):
                v_ = 0 if math.isnan(pk[mm]) else pk[mm]; ax.bar(x0 + j * .2, v_, width=.2, color=col, label=mm if x0 == 0 else None)
            xt.append((x0 + .3, f"{kk}\n{'argmax' if k == 'argmax' else 'prior'}")); x0 += 1.1
        x0 += .4
    ax.set_xticks([a for a, _ in xt], [b for _, b in xt], fontsize=8); ax.set_ylim(0, 1); ax.set_title(SET[s], fontsize=10); ax.grid(axis="y", color=GRID)
axs[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper right")
fig.tight_layout(); simpan(fig, "s09_per_kelas.png")
(DOC / "dokumen_model_a.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
for s in SET:
    print(s, {k: {mm: round(M[s][k][mm], 3) for mm in met} for k in ("argmax", "prior", "mayoritas")})
    print("  wF1 ik", {k: [round(x, 3) for x in M[s]["ik"][f"{k}:weighted_f1"]] for k in ("argmax", "prior")})
    print("  roc", {k: (round(M[s]["roc_auc"][k], 3), [round(x, 3) for x in M[s]["ik"][f"roc:{k}"]]) for k in K})
    print("  pr", {k: (round(M[s]["pr_auc"][k], 3), [round(x, 3) for x in M[s]["ik"][f"pr:{k}"]], round(M[s]["prevalensi"][k], 3)) for k in K})
