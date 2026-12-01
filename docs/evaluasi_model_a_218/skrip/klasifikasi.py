"""Metrik klasifikasi lengkap model A (label 2/1/8) pada OOF 2019–2023, Validasi 2024, dan Uji.

Membaca baris per event dari `hitung.py` (`runs/tesis/model/eksplorasi_fvg/evaluasi_model_a/`):
peluang model A (OOF tanpa τ; 2024 dan uji dengan τ), label, dan aksi aturan keputusan δ = 0,1.
Tidak membuka data uji; berkas uji adalah keluaran pembukaan 30 Nov yang tersimpan.

Keluaran: `klasifikasi.json` dan gambar k01–k09 di folder keluaran.

    python klasifikasi.py <folder baris> <folder keluaran> [awalan kolom, bawaan gb_] [prior "rev,cont,net"]

Folder baris berisi `baris_{oof,calib,uji}.csv` dengan kolom `label`, `session_date`,
`<awalan>p_rev`, `<awalan>p_cont`, `<awalan>p_net`, dan `<awalan>rek_0.1`. Dipakai juga untuk model GB
dan LSTM tesis (awalan `m_`, berkas dari `docs/evaluasi_klasifikasi_tesis/skrip/baris_tesis.py`).
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
AW = sys.argv[3] if len(sys.argv) > 3 else "gb_"
K = ("Reversal", "Continuation", "Netral")
SK = {"Reversal": "Rev", "Continuation": "Cont", "Netral": "Net", "Abstain": "Abstain"}
SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024", "uji": "Uji 2025–Jul 2026"}
SET = {k: v for k, v in SET.items() if (SRC / f"baris_{k}.csv").is_file()}   # himpunan tanpa berkas dilewati
PRIOR_DEV = np.array([414, 1042, 385]) / 1841          # frekuensi kelas dev 2016–2023, label 2/1/8
if len(sys.argv) > 4:                                    # label lain: jumlah kelas dev Rev,Cont,Net
    _n = np.array([float(x) for x in sys.argv[4].split(",")])
    PRIOR_DEV = _n / _n.sum()
N_BOOT, SEED = 1000, 20261117
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BIRU, ORANYE, AQUA, ABU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
WK = dict(zip(K, (BIRU, ORANYE, AQUA)))
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 9})


def muat(s):
    with open(SRC / f"baris_{s}.csv", encoding="utf-8") as f:
        R = list(csv.DictReader(f))
    P = np.array([[float(r[f"{AW}p_rev"]), float(r[f"{AW}p_cont"]), float(r[f"{AW}p_net"])] for r in R])
    y = np.array([K.index(r["label"]) for r in R])
    aksi = [r[f"{AW}rek_0.1"] for r in R]
    tgl = [r["session_date"] for r in R]
    return P, y, aksi, tgl


def argmax(P):
    return np.array([max(range(3), key=lambda j: (p[j], -j)) for p in P])


def konfusi(y, yh, n=3):
    M = np.zeros((n, n), int)
    for a, b in zip(y, yh):
        M[a, b] += 1
    return M


def ringkas(M):
    n = M.sum()
    tp = np.diag(M)
    pred, akt = M.sum(0), M.sum(1)
    prec = np.where(pred > 0, tp / np.maximum(pred, 1), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = tp / akt                                  # kelas tanpa event aktual: nan
    spec = (n - pred - akt + tp) / (n - akt)
    f1 = np.where(pred + akt > 0, 2 * tp / np.maximum(pred + akt, 1), 0.0)
    acc = tp.sum() / n
    pe = (pred * akt).sum() / n ** 2
    kappa = (acc - pe) / (1 - pe)
    c, s = tp.sum(), n
    num = c * s - (pred * akt).sum()
    den = np.sqrt(s ** 2 - (pred ** 2).sum()) * np.sqrt(s ** 2 - (akt ** 2).sum())
    mcc = num / den if den > 0 else 0.0
    return {"akurasi": acc, "balanced_accuracy": float(np.nanmean(rec)), "macro_f1": f1.mean(),
            "weighted_f1": (f1 * akt).sum() / n, "kappa": kappa, "mcc": mcc,
            "per_kelas": {k: {"presisi": None if np.isnan(prec[j]) else float(prec[j]),
                              "recall": None if np.isnan(rec[j]) else float(rec[j]), "spesifisitas": float(spec[j]), "f1": float(f1[j]),
                              "n_aktual": int(akt[j]), "n_prediksi": int(pred[j])}
                          for j, k in enumerate(K)}}


def auc(s, pos):
    s, pos = np.asarray(s, float), np.asarray(pos, bool)
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    ss, i = s[o], 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = pos.sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(pos) - n1)))


def ap(s, pos):
    o = np.argsort(-np.asarray(s), kind="mergesort")
    y = np.asarray(pos)[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def kurva_roc(s, pos):
    o = np.argsort(-np.asarray(s), kind="mergesort")
    y = np.asarray(pos)[o]
    return (np.concatenate([[0], np.cumsum(~y) / (~y).sum()]),
            np.concatenate([[0], np.cumsum(y) / y.sum()]))


def kurva_pr(s, pos):
    o = np.argsort(-np.asarray(s), kind="mergesort")
    y = np.asarray(pos)[o]
    tp = np.cumsum(y)
    return tp / y.sum(), tp / np.arange(1, len(y) + 1)


def minggu(t):
    d = dt.date.fromisoformat(t)
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def bootstrap(y, yh, tgl, fungsi):
    """IK 95% bootstrap klaster mingguan untuk fungsi(M) dan selisihnya terhadap tebakan mayoritas."""
    grup = {}
    for i, t in enumerate(tgl):
        grup.setdefault(minggu(t), []).append(i)
    blok = list(grup.values())
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([blok[b] for b in rng.integers(0, len(blok), len(blok))])
        out.append(fungsi(konfusi(y[idx], yh[idx])))
    return np.percentile(out, [2.5, 97.5]).tolist()


def evaluasi(s):
    P, y, aksi, tgl = muat(s)
    yh = argmax(P)
    yb = np.array([max(range(3), key=lambda j: (p[j] / PRIOR_DEV[j], -j)) for p in P])
    ymaj = np.ones_like(y)                               # B0: selalu Continuation
    M, Mb, Mm = konfusi(y, yh), konfusi(y, yb), konfusi(y, ymaj)
    r, rb, rm = ringkas(M), ringkas(Mb), ringkas(Mm)
    ik = {m: bootstrap(y, yh, tgl, lambda X, m=m: ringkas(X)[m])
          for m in ("akurasi", "balanced_accuracy", "macro_f1", "kappa", "mcc")}
    ik_b = {m: bootstrap(y, yb, tgl, lambda X, m=m: ringkas(X)[m])
            for m in ("akurasi", "balanced_accuracy", "macro_f1", "kappa", "mcc")}
    roc = {k: auc(P[:, j], y == j) for j, k in enumerate(K)}
    prauc = {k: ap(P[:, j], y == j) for j, k in enumerate(K)}
    m = y != 2
    skor_arah = P[m, 0] / (P[m, 0] + P[m, 1])
    A = ["Reversal", "Continuation", "Abstain"]
    MA = np.zeros((3, 3), int)
    for a, b in zip(y, aksi):
        MA[a, A.index(b)] += 1
    return {"n": int(len(y)), "konfusi": M.tolist(), "konfusi_prior": Mb.tolist(),
            "konfusi_aturan": MA.tolist(), "argmax": r, "argmax_prior": rb, "mayoritas": rm,
            "ik_argmax": ik, "ik_prior": ik_b, "roc_auc": roc,
            "roc_auc_makro": float(np.mean(list(roc.values()))), "pr_auc": prauc,
            "prevalensi": {k: float((y == j).mean()) for j, k in enumerate(K)},
            "auc_arah": auc(skor_arah, y[m] == 0), "_P": P, "_y": y, "_arah": (skor_arah, y[m] == 0)}


def simpan(fig, nama, judul):
    fig.suptitle(judul, x=.01, y=1 + .3 / fig.get_figheight(), ha="left", fontsize=11.5,
                 fontweight="bold")
    fig.savefig(OUT / nama, dpi=160, bbox_inches="tight")
    plt.close(fig)


def heat(ax, M, baris, kolom, judul):
    R = M / M.sum(1, keepdims=True)
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]}\n{R[i, j] * 100:.0f}%".replace(".", ","), ha="center", va="center",
                    fontsize=8, color="white" if R[i, j] > .55 else INK)
    ax.set_xticks(range(M.shape[1]), kolom)
    ax.set_yticks(range(M.shape[0]), baris)
    ax.set_xlabel("prediksi")
    ax.set_ylabel("aktual")
    ax.set_title(judul, fontsize=9.5)
    ax.grid(False)


def gambar(H):
    S = list(SET)
    # k01 distribusi aktual vs prediksi
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y0 = 0
    labels = []
    for s in S:
        for nm, kunci in (("aktual", "n_aktual"), ("argmax", "n_prediksi")):
            pk = H[s]["argmax"]["per_kelas"]
            n = sum(pk[k][kunci] for k in K)
            kiri = 0
            for k in K:
                v = pk[k][kunci] / n
                ax.barh(y0, v, left=kiri, color=WK[k], height=.7, edgecolor=SURF,
                        label=k if y0 == 0 else None)
                if v > .04:
                    ax.text(kiri + v / 2, y0, f"{v * 100:.0f}%", ha="center", va="center", fontsize=7.5,
                            color="white" if k != "Netral" else INK)
                kiri += v
            labels.append(f"{SET[s]} · {nm}")
            y0 += 1
        y0 += .5
    ax.set_yticks([1.5 * (i // 2) + i % 2 + (i // 2) * 1.0 for i in range(len(labels))], labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False)
    simpan(fig, "k01_distribusi_aktual_prediksi.png", "Distribusi kelas aktual dan kelas tebakan (argmax)")
    # k02–k04 konfusi
    for nama, kunci, kol, judul in (
            ("k02_konfusi_argmax.png", "konfusi", ["Rev", "Cont", "Net"], "Matriks konfusi argmax"),
            ("k03_konfusi_koreksi_prior.png", "konfusi_prior", ["Rev", "Cont", "Net"],
             "Matriks konfusi argmax setelah peluang dibagi prior dev"),
            ("k04_konfusi_aturan_keputusan.png", "konfusi_aturan", ["Rev", "Cont", "Abstain"],
             "Aksi aturan keputusan (δ = 0,1) menurut kelas aktual")):
        fig, axs = plt.subplots(1, len(S), figsize=(11, 3.6))
        for ax, s in zip(axs, S):
            heat(ax, np.array(H[s][kunci]), ["Rev", "Cont", "Net"], kol, SET[s])
        fig.text(.01, -.03, "Angka = jumlah event; persen = proporsi per baris (dari kelas aktual).",
                 fontsize=8, color=INK2)
        simpan(fig, nama, judul)
    # k05 per kelas
    fig, axs = plt.subplots(1, len(S), figsize=(12, 3.6), sharey=True)
    W = {"presisi": BIRU, "recall": ORANYE, "f1": AQUA, "spesifisitas": ABU}
    for ax, s in zip(axs, S):
        pk = H[s]["argmax"]["per_kelas"]
        x = np.arange(3)
        for i, (m, w) in enumerate(W.items()):
            v = [np.nan if pk[k][m] is None else pk[k][m] for k in K]
            ax.bar(x - .3 + .2 * i, v, .19, color=w, label=m)
            for xi, vi in zip(x, v):
                if not np.isnan(vi) and vi > 0:
                    ax.text(xi - .3 + .2 * i, vi + .01, f"{vi:.2f}".replace(".", ","), ha="center",
                            fontsize=6.5, rotation=90, color=INK2)
        ax.set_xticks(x, [f"{k}\n(diprediksi {pk[k]['n_prediksi']})" for k in K], fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_title(SET[s], fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=.6)
    axs[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    simpan(fig, "k05_metrik_per_kelas.png", "Presisi, recall, F1, dan spesifisitas per kelas (argmax)")
    # k06 metrik keseluruhan + IK vs mayoritas
    metrik = [("akurasi", "Akurasi"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"),
              ("kappa", "Cohen's kappa"), ("mcc", "MCC")]
    fig, axs = plt.subplots(1, 5, figsize=(14, 3.6))
    for ax, (m, nm) in zip(axs, metrik):
        for i, s in enumerate(S):
            for j, (kunci, ikk, w, lab) in enumerate((("argmax", "ik_argmax", BIRU, "argmax"),
                                                       ("argmax_prior", "ik_prior", AQUA, "koreksi prior"))):
                v = H[s][kunci][m]
                lo, hi = H[s][ikk][m]
                xx = i + (j - .5) * .3
                ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt="o", color=w, capsize=3,
                            label=lab if i == 0 else None)
            ax.plot([i - .4, i + .4], [H[s]["mayoritas"][m]] * 2, color=ORANYE, lw=2,
                    label="selalu Continuation" if i == 0 else None)
        ax.set_xticks(range(3), ["OOF", "2024", "Uji"])
        ax.set_title(nm, fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=.6)
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.text(.01, -.04, "Titik = nilai, garis = IK 95% bootstrap klaster mingguan; garis oranye = tebakan "
             "mayoritas (selalu Continuation).", fontsize=8, color=INK2)
    fig.tight_layout()
    simpan(fig, "k06_metrik_keseluruhan.png", "Metrik klasifikasi keseluruhan")
    # k07 ROC, k08 PR
    for nama, judul, fungsi in (("k07_roc_per_kelas.png", "Kurva ROC satu-lawan-lainnya", kurva_roc),
                                ("k08_pr_per_kelas.png", "Kurva presisi–recall per kelas", kurva_pr)):
        fig, axs = plt.subplots(1, len(S), figsize=(12, 3.9), sharey=True)
        for ax, s in zip(axs, S):
            P, y = H[s]["_P"], H[s]["_y"]
            for j, k in enumerate(K):
                a, b = fungsi(P[:, j], y == j)
                lab = (f"{k} AUC {H[s]['roc_auc'][k]:.3f}" if fungsi is kurva_roc
                       else f"{k} AP {H[s]['pr_auc'][k]:.3f} (prev {H[s]['prevalensi'][k]:.2f})")
                ax.plot(a, b, color=WK[k], lw=1.5, label=lab.replace(".", ","))
                if fungsi is kurva_pr:
                    ax.axhline(H[s]["prevalensi"][k], color=WK[k], lw=.8, ls=":")
            if fungsi is kurva_roc:
                ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1)
                ax.set_xlabel("FPR")
            else:
                ax.set_xlabel("recall")
            ax.set_title(SET[s], fontsize=9.5)
            ax.legend(fontsize=7, frameon=False, loc="lower right" if fungsi is kurva_roc else "upper right")
            ax.grid(color=GRID, lw=.5)
        axs[0].set_ylabel("TPR" if fungsi is kurva_roc else "presisi")
        simpan(fig, nama, judul)
    # k09 ROC arah
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for s, w in zip(S, (ABU, AQUA, BIRU)):
        a, b = kurva_roc(*H[s]["_arah"])
        ax.plot(a, b, color=w, lw=1.8, label=f"{SET[s]} AUC {H[s]['auc_arah']:.3f}".replace(".", ","))
    ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1)
    ax.set_xlabel("FPR (Continuation salah dianggap Reversal)")
    ax.set_ylabel("TPR (Reversal terdeteksi)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(color=GRID, lw=.5)
    simpan(fig, "k09_roc_arah.png", "ROC arah: Reversal vs Continuation")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    H = {s: evaluasi(s) for s in SET}
    gambar(H)
    bersih = {s: {k: v for k, v in h.items() if not k.startswith("_")} for s, h in H.items()}
    (OUT / "klasifikasi.json").write_text(json.dumps(bersih, indent=1, ensure_ascii=False, default=float))
    for s, h in bersih.items():
        a, b, mj = h["argmax"], h["argmax_prior"], h["mayoritas"]
        print(f"== {SET[s]} n={h['n']}")
        for m in ("akurasi", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa", "mcc"):
            ik = h["ik_argmax"].get(m)
            print(f"  {m:18s} argmax {a[m]:.3f}" + (f" [{ik[0]:.3f}; {ik[1]:.3f}]" if ik else "") +
                  f" | prior {b[m]:.3f} | mayoritas {mj[m]:.3f}")
        for k in K:
            p = a["per_kelas"][k]
            print(f"  {k:12s} n {p['n_aktual']:4d} pred {p['n_prediksi']:4d} P {p['presisi']} R {p['recall']:.3f} "
                  f"spec {p['spesifisitas']:.3f} F1 {p['f1']:.3f} | ROC {h['roc_auc'][k]:.3f} AP {h['pr_auc'][k]:.3f}")
        print(f"  ROC makro {h['roc_auc_makro']:.3f}, AUC arah {h['auc_arah']:.3f}")
        print("  konfusi", h["konfusi"], "| prior", h["konfusi_prior"], "| aturan", h["konfusi_aturan"])


if __name__ == "__main__":
    main()
