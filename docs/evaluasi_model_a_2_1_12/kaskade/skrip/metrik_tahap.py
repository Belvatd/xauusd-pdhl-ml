"""Metrik klasifikasi biner lengkap untuk tahap N (Netral vs bukan) dan tahap D (Reversal vs Continuation,
hanya event bukan-Netral) dari kaskade 2/1/12. EKSPLORATIF; data uji tidak dibaca.

IK 95%: bootstrap klaster mingguan, 1.000 ulangan, seed 20261117.

    python metrik_tahap.py <folder kaskade>
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = Path(sys.argv[1]); G = D / "gambar"; G.mkdir(exist_ok=True)
N_BOOT, SEED, CLIP = 1000, 20261117, 1e-15
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BIRU, ORANYE, AQUA, ABU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": ABU, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024"}
MODEL = {
    "N": {"nama": "Tahap N: Netral vs bukan-Netral", "pos": "Netral", "neg": "bukan-Netral", "kol": "k_p_net",
          "ikut": lambda r: True, "y": lambda r: r["label"] == "Netral", "prior": 192 / 1751, "warna": AQUA,
          "ambang": {"0,5": 0.5, "prior": 192 / 1751}},
    "D": {"nama": "Tahap D: Reversal vs Continuation", "pos": "Reversal", "neg": "Continuation", "kol": "p_D",
          "ikut": lambda r: r["label"] != "Netral", "y": lambda r: r["label"] == "Reversal",
          "prior": 482 / 1559, "warna": BIRU, "ambang": {"0,5": 0.5, "prior": 482 / 1559, "impas": 1 / 3}},
}


def minggu(d):
    t = dt.date.fromisoformat(d)
    return (t - dt.timedelta(days=t.weekday())).isoformat()


def auc(s, y):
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


def roc(s, y):
    t = np.unique(s)[::-1]
    tpr = [0.0] + [((s >= x) & y).sum() / y.sum() for x in t]
    fpr = [0.0] + [((s >= x) & ~y).sum() / (~y).sum() for x in t]
    return np.array(fpr), np.array(tpr)


def pr(s, y):
    t = np.unique(s)[::-1]
    rec = [((s >= x) & y).sum() / y.sum() for x in t]
    pre = [((s >= x) & y).sum() / max((s >= x).sum(), 1) for x in t]
    return np.array(rec), np.array(pre)


def biner(s, y, t):
    yh = s >= t
    tp = int((yh & y).sum()); fp = int((yh & ~y).sum()); fn = int((~yh & y).sum()); tn = int((~yh & ~y).sum())
    n = tp + fp + fn + tn
    sdiv = lambda a, b: a / b if b else float("nan")
    rec, spec = sdiv(tp, tp + fn), sdiv(tn, tn + fp)
    pre, npv = sdiv(tp, tp + fp), sdiv(tn, tn + fn)
    acc = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n / n
    kap = sdiv(acc - pe, 1 - pe)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "akurasi": acc, "balanced_accuracy": (rec + spec) / 2,
            "presisi": pre, "npv": npv, "recall": rec, "spesifisitas": spec,
            "f1": sdiv(2 * tp, 2 * tp + fp + fn), "kappa": kap, "mcc": (tp * tn - fp * fn) / den if den else 0.0,
            "n_positif_ditebak": tp + fp, "fpr": sdiv(fp, fp + tn), "fnr": sdiv(fn, fn + tp),
            "youden_j": rec + spec - 1, "lr_plus": sdiv(rec, 1 - spec) if spec < 1 else float("nan"),
            "lr_minus": sdiv(1 - rec, spec), "markedness": pre + npv - 1 if tp + fp and tn + fn else float("nan"),
            "porsi_ditebak_positif": (tp + fp) / n}


def ll(s, y):
    p = np.clip(s, CLIP, 1 - CLIP)
    return float(-np.mean(np.where(y, np.log(p), np.log(1 - p))))


def ece(s, y, nb=10):
    q = np.quantile(s, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, nb - 1)
    return float(sum(abs(s[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))


def kalibrasi_logit(s, y):
    """Intercept dan slope recalibration logistik: logit(P(y)) = a + b·logit(s). Ideal a = 0, b = 1."""
    x = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
    X = np.c_[np.ones_like(x), x]; w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (p * (1 - p))[:, None]); w += np.linalg.solve(H + 1e-9 * np.eye(2), X.T @ (y - p))
    return float(w[0]), float(w[1])


def tanpa_ambang(s, y, prior):
    b0 = np.full_like(s, prior)
    bri, bri0 = float(np.mean((s - y) ** 2)), float(np.mean((b0 - y) ** 2))
    a, b = kalibrasi_logit(s, y)
    return {"roc_auc": auc(s, y), "pr_auc": ap(s, y), "prevalensi": float(y.mean()), "log_loss": ll(s, y),
            "log_loss_prior": ll(b0, y), "brier": bri, "brier_prior": bri0, "brier_skill": 1 - bri / bri0,
            "ece": ece(s, y), "rata_peluang": float(s.mean()), "kal_intercept": a, "kal_slope": b}


def muat(s, cfg):
    with open(D / f"kaskade_{s}.csv", encoding="utf-8") as f:
        R = [r for r in csv.DictReader(f) if cfg["ikut"](r)]
    return (np.array([float(r[cfg["kol"]]) for r in R]), np.array([cfg["y"](r) for r in R]),
            [r["session_date"] for r in R])


def evaluasi(s, y, dates, cfg):
    amb = cfg["ambang"]
    out = {"n": int(len(y)), "n_positif": int(y.sum()), **tanpa_ambang(s, y, cfg["prior"]),
           "ambang": {k: biner(s, y, t) for k, t in amb.items()},
           "mayoritas": biner(np.zeros_like(s), y, 0.5)}
    w = np.array([minggu(d) for d in dates]); u, inv = np.unique(w, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(u))]; rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(N_BOOT):
        i = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])
        r = {"roc_auc": auc(s[i], y[i]), "pr_auc": ap(s[i], y[i]), "log_loss_selisih": ll(s[i], y[i]) - ll(np.full(len(i), cfg["prior"]), y[i]),
             "brier_skill": 1 - np.mean((s[i] - y[i]) ** 2) / np.mean((cfg["prior"] - y[i]) ** 2)}
        for k, t in amb.items():
            m = biner(s[i], y[i], t)
            for mm in ("akurasi", "balanced_accuracy", "presisi", "npv", "recall", "spesifisitas", "f1", "kappa", "mcc", "youden_j"):
                r[f"{k}:{mm}"] = m[mm]
        bs.append(r)
    out["ik"] = {k: [float(np.nanpercentile([b[k] for b in bs], 2.5)), float(np.nanpercentile([b[k] for b in bs], 97.5))]
                 for k in bs[0]}
    return out


def heat(ax, m, judul, pos, neg):
    M = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]]); tot = M.sum(1, keepdims=True)
    ax.imshow(M / np.maximum(tot, 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            v = M[i, j] / max(tot[i, 0], 1)
            ax.text(j, i, f"{M[i, j]}\n{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > .55 else INK)
    ax.set_xticks([0, 1], [pos, neg], fontsize=8.5); ax.set_yticks([0, 1], [pos, neg], fontsize=8.5)
    ax.set_xlabel("tebakan", fontsize=8.5); ax.set_ylabel("aktual", fontsize=8.5); ax.set_title(judul, fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)


HASIL = {}
for key, cfg in MODEL.items():
    data = {s: muat(s, cfg) for s in SET}
    H = {s: evaluasi(*data[s], cfg) for s in SET}
    s_o, y_o, d_o = data["oof"]
    H["oof_per_tahun"] = {}
    for yr in sorted({d[:4] for d in d_o}):
        m_ = np.array([d[:4] == yr for d in d_o]); sy, yy_ = s_o[m_], y_o[m_]
        H["oof_per_tahun"][yr] = {"n": int(m_.sum()), "n_positif": int(yy_.sum()), "roc_auc": auc(sy, yy_),
                                  "pr_auc": ap(sy, yy_), "log_loss": ll(sy, yy_), "log_loss_prior": ll(np.full_like(sy, cfg["prior"]), yy_),
                                  "ambang_prior": biner(sy, yy_, cfg["prior"])}
    HASIL[key] = H
    pfx = key.lower(); pos, neg, wr = cfg["pos"], cfg["neg"], cfg["warna"]
    # 1. sebaran skor per kelas
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, s in zip(axs, SET):
        sc, yy, _ = data[s]; bins = np.linspace(0, max(sc.max(), cfg["prior"]) * 1.05, 26)
        ax.hist(sc[~yy], bins=bins, color=ABU, alpha=.85, density=True, label=neg)
        ax.hist(sc[yy], bins=bins, color=wr, alpha=.6, density=True, label=pos)
        for (nm, t), ls in zip(cfg["ambang"].items(), ("--", ":", "-.")):
            if t <= bins[-1]:
                ax.axvline(t, color=INK, ls=ls, lw=1); ax.text(t, ax.get_ylim()[1] * .95, f" {nm}", fontsize=8)
        ax.set_title(SET[s], fontsize=9.5); ax.set_xlabel(f"peluang {pos}"); ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("kepadatan")
    fig.savefig(G / f"{pfx}1_sebaran_skor.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 2. ROC dan PR
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for s, col, ls in (("oof", wr, "-"), ("calib", ORANYE, "--")):
        sc, yy, _ = data[s]; fpr, tpr = roc(sc, yy); rc, pc = pr(sc, yy)
        axs[0].plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{SET[s]} AUC {H[s]['roc_auc']:.3f}".replace(".", ","))
        axs[1].plot(rc, pc, color=col, ls=ls, lw=1.6, label=f"{SET[s]} AP {H[s]['pr_auc']:.3f} (dasar {H[s]['prevalensi']:.3f})".replace(".", ","))
        axs[1].axhline(H[s]["prevalensi"], color=col, lw=.8, ls=":")
    axs[0].plot([0, 1], [0, 1], color=INK2, lw=.8, ls=":"); axs[0].set_xlabel("FPR (1 − spesifisitas)"); axs[0].set_ylabel("TPR (recall)")
    axs[1].set_xlabel("recall"); axs[1].set_ylabel("presisi"); axs[1].set_ylim(0, 1)
    for ax, t in zip(axs, ("Kurva ROC", "Kurva presisi–recall")):
        ax.set_title(t, fontsize=10); ax.legend(frameon=False, fontsize=8, loc="lower right" if t == "Kurva ROC" else "upper right"); ax.grid(color=GRID)
    fig.savefig(G / f"{pfx}2_roc_pr.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 3. reliabilitas
    fig, ax = plt.subplots(figsize=(5, 4.3)); lim = 0
    for s, col, mk in (("oof", wr, "o"), ("calib", ORANYE, "s")):
        sc, yy, _ = data[s]; nb = 10 if s == "oof" else 5
        q = np.quantile(sc, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, sc, side="right") - 1, 0, nb - 1)
        xs = [sc[b == i].mean() for i in range(nb) if (b == i).any()]; ys = [yy[b == i].mean() for i in range(nb) if (b == i).any()]
        ax.plot(xs, ys, marker=mk, color=col, lw=1.6, label=f"{SET[s]} (ECE {H[s]['ece']:.3f})".replace(".", ",")); lim = max(lim, max(xs), max(ys))
    lim = min(1, lim * 1.15); ax.plot([0, 1], [0, 1], color=INK2, lw=.8, ls=":"); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(f"peluang {pos} rata-rata (kuantil)"); ax.set_ylabel(f"porsi {pos} aktual"); ax.grid(color=GRID)
    ax.legend(frameon=False, fontsize=8); ax.set_title("Diagram reliabilitas", fontsize=10)
    fig.savefig(G / f"{pfx}3_reliabilitas.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 4. matriks konfusi
    na = len(cfg["ambang"])
    fig, axs = plt.subplots(2, na, figsize=(3.6 * na, 6.4))
    for j, (a, tv) in enumerate(cfg["ambang"].items()):
        for i, s in enumerate(SET):
            heat(axs[i, j], H[s]["ambang"][a], f"{SET[s]}\nambang {a} ({tv:.3f})".replace(".", ","), pos, neg)
    fig.tight_layout(); fig.savefig(G / f"{pfx}4_konfusi.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 5. metrik vs ambang (OOF)
    fig, ax = plt.subplots(figsize=(8, 3.6)); ts = np.linspace(0.02, 0.9, 89)
    for mm, col, nm in (("presisi", wr, "presisi"), ("recall", ORANYE, "recall"), ("spesifisitas", ABU, "spesifisitas"),
                        ("f1", INK, "F1"), ("balanced_accuracy", "#7c5cc4", "balanced accuracy")):
        ax.plot(ts, [biner(s_o, y_o, t)[mm] for t in ts], color=col, lw=1.6, label=nm)
    for (a, t), ls in zip(cfg["ambang"].items(), ("--", ":", "-.")):
        ax.axvline(t, color=INK2, ls=ls, lw=1)
    ax.set_xlim(0, max(.9, s_o.max())); ax.set_ylim(0, 1); ax.set_xlabel("ambang peluang"); ax.grid(color=GRID)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.18))
    ax.set_title("Metrik menurut ambang, OOF 2019–2023 (garis vertikal: " + "; ".join(f"{a} {t:.3f}" for a, t in cfg["ambang"].items()).replace(".", ",") + ")", fontsize=9.5)
    fig.savefig(G / f"{pfx}5_metrik_ambang.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 6. AUC per tahun
    fig, ax = plt.subplots(figsize=(7, 3)); yrs = list(H["oof_per_tahun"]) + ["2024"]
    v = [H["oof_per_tahun"][y]["roc_auc"] for y in yrs[:-1]] + [H["calib"]["roc_auc"]]
    ax.bar(yrs, v, color=[wr] * (len(yrs) - 1) + [ORANYE], width=.6)
    for x, vv in zip(yrs, v):
        ax.text(x, vv + .005, f"{vv:.3f}".replace(".", ","), ha="center", fontsize=8.5)
    ax.axhline(.5, color=INK, lw=1, ls="--"); ax.set_ylim(.4, max(.8, max(v) + .05)); ax.set_ylabel("ROC-AUC")
    ax.set_title("ROC-AUC per tahun (OOF) dan validasi 2024", fontsize=10); ax.grid(axis="y", color=GRID)
    fig.savefig(G / f"{pfx}6_auc_tahun.png", dpi=150, bbox_inches="tight"); plt.close(fig)

(D / "metrik_tahap.json").write_text(json.dumps(HASIL, indent=1, ensure_ascii=False, default=float))
for key, H in HASIL.items():
    print(f"\n######## {key}")
    for s in SET:
        h = H[s]; ik = h["ik"]
        print(f"== {SET[s]} n {h['n']} positif {h['n_positif']} prev {h['prevalensi']:.3f}")
        print(f"  ROC {h['roc_auc']:.3f} {[round(x,3) for x in ik['roc_auc']]} | AP {h['pr_auc']:.3f} {[round(x,3) for x in ik['pr_auc']]}")
        print(f"  LL {h['log_loss']:.4f} prior {h['log_loss_prior']:.4f} dLL ik {[round(x,4) for x in ik['log_loss_selisih']]} | Brier {h['brier']:.4f} prior {h['brier_prior']:.4f} BSS {h['brier_skill']:.4f} {[round(x,4) for x in ik['brier_skill']]} | ECE {h['ece']:.3f} mean p {h['rata_peluang']:.3f} | kal a {h['kal_intercept']:.3f} b {h['kal_slope']:.3f}")
        for a, m in h["ambang"].items():
            print(f"  [{a}] TP{m['tp']} FP{m['fp']} FN{m['fn']} TN{m['tn']} " + " ".join(f"{k} {m[k]:.3f}{[round(x,3) for x in ik[a+':'+k]] if a+':'+k in ik else ''}" for k in ("akurasi","balanced_accuracy","presisi","npv","recall","spesifisitas","f1","kappa","mcc")))
        mj = h["mayoritas"]; print(f"  [mayoritas] akurasi {mj['akurasi']:.3f}")
    print("  per tahun", {y: round(v["roc_auc"], 3) for y, v in H["oof_per_tahun"].items()})
