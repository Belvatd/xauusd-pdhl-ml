"""Angka dan gambar 10 bagian (docs/KETENTUAN_DOKUMEN_MODEL.md) untuk tahap N dan tahap D kaskade 2/1/12.
EKSPLORATIF; data uji tidak dibaca. IK 95%: bootstrap klaster mingguan, 1.000 ulangan, seed 20261117.

    PYTHONPATH=src python dokumen_tahap.py <runs/fvg_2_1_12> <folder kaskade>
"""
import csv
import datetime as dt
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from model.gradient_boosting import model_akhir as ma  # noqa: E402

RUN, D = Path(sys.argv[1]), Path(sys.argv[2])
E = RUN / "model" / "eksplorasi_fvg"; G = D / "gambar"; G.mkdir(exist_ok=True)
N_BOOT, SEED, CLIP = 1000, 20261117, 1e-15
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BIRU, ORANYE, AQUA, ABU, UNGU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2", "#7c5cc4"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": ABU,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024"}
NUM = ["c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan", "f10_penetrasi", "f09_posisi_close",
       "f03_jarak_level_open_sesi", "f06_rezim_volatilitas", "f07_momentum_pendekatan", "d1_body_d1",
       "d2_wick_d1", "f02_rentang_hari_sebelumnya", "a1_tren_harian_5", "f08_waktu_sejak_open_sesi"]
KAT = {"f01_jenis_level": ["0", "1"], "a6_seberang_tersentuh": ["0", "1"],
       "f04_sesi": ["Asia", "London", "NewYork"], "f05_hari": ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]}
LABEL_KAT = {"f01_jenis_level": {"0": "PDL", "1": "PDH"}, "a6_seberang_tersentuh": {"0": "tidak", "1": "ya"}}
NAMA = {"f01_jenis_level": "f01 jenis level", "c1_body_sentuhan": "c1 body sentuhan", "c2_rentang_sentuhan": "c2 rentang sentuhan",
        "f13_wick_penolakan": "f13 wick penolakan", "f10_penetrasi": "f10 penetrasi", "f09_posisi_close": "f09 posisi close",
        "f03_jarak_level_open_sesi": "f03 jarak level–open sesi", "f06_rezim_volatilitas": "f06 rezim volatilitas",
        "f07_momentum_pendekatan": "f07 momentum pendekatan", "d1_body_d1": "d1 body D-1", "d2_wick_d1": "d2 wick D-1",
        "f02_rentang_hari_sebelumnya": "f02 rentang D-1", "a1_tren_harian_5": "a1 tren harian 5",
        "a6_seberang_tersentuh": "a6 seberang tersentuh", "f04_sesi": "f04 sesi", "f05_hari": "f05 hari",
        "f08_waktu_sejak_open_sesi": "f08 urutan candle sesi"}
AKSI = ("Reversal", "Continuation", "Abstain")
MODEL = {
    "N": {"pos": "Netral", "neg": "bukan-Netral", "kol": "k_p_net", "ikut": lambda l: True,
          "y": lambda l: l == "Netral", "warna": AQUA},
    "D": {"pos": "Reversal", "neg": "Continuation", "kol": "p_D", "ikut": lambda l: l != "Netral",
          "y": lambda l: l == "Reversal", "warna": BIRU},
}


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


def ll(s, y):
    p = np.clip(s, CLIP, 1 - CLIP)
    return float(-np.mean(np.where(y, np.log(p), np.log(1 - p))))


def sdiv(a, b):
    return a / b if b else float("nan")


def biner(yh, y):
    tp = int((yh & y).sum()); fp = int((yh & ~y).sum()); fn = int((~yh & y).sum()); tn = int((~yh & ~y).sum())
    n = tp + fp + fn + tn
    kel = {}
    for nm, (TP, FP, FN, TN) in (("pos", (tp, fp, fn, tn)), ("neg", (tn, fn, fp, tp))):
        pre, rec, spe = sdiv(TP, TP + FP), sdiv(TP, TP + FN), sdiv(TN, TN + FP)
        kel[nm] = {"presisi": pre, "recall": rec, "spesifisitas": spe, "f1": sdiv(2 * TP, 2 * TP + FP + FN),
                   "n_aktual": TP + FN, "n_tebak": TP + FP}
    f1p = 0.0 if math.isnan(kel["pos"]["f1"]) else kel["pos"]["f1"]; f1n = 0.0 if math.isnan(kel["neg"]["f1"]) else kel["neg"]["f1"]
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "akurasi": (tp + tn) / n,
            "balanced_accuracy": (kel["pos"]["recall"] + kel["neg"]["recall"]) / 2,
            "macro_f1": (f1p + f1n) / 2, "weighted_f1": (f1p * (tp + fn) + f1n * (tn + fp)) / n, "per_kelas": kel}


def klaster_idx(dates):
    w = np.array([minggu(d) for d in dates]); u, inv = np.unique(w, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(u))]; rng = np.random.default_rng(SEED)
    return [np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(N_BOOT)]


def ik(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else [float("nan")] * 2


def simpan(fig, nama):
    fig.savefig(G / nama, dpi=150, bbox_inches="tight"); plt.close(fig)


def heat(ax, M, rows, cols, judul):
    M = np.asarray(M, float); tot = M.sum(1, keepdims=True); P = M / np.maximum(tot, 1)
    ax.imshow(P, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{int(M[i, j])}\n{P[i, j]:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if P[i, j] > .55 else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=8); ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_xlabel("tebakan / aksi", fontsize=8); ax.set_ylabel("aktual", fontsize=8); ax.set_title(judul, fontsize=8.8)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------- data bersama
lab = {s: baca(RUN / "data" / f"labels_{s}.csv") for s in ("dev", "calib")}
fitur_dev = {r["event_id"]: r for r in baca(E / "data" / "fitur_dev.csv")}
kas = {s: baca(D / f"kaskade_{s}.csv") for s in SET}
kj = json.loads((D / "kaskade.json").read_text())
param = json.loads((E / "model_akhir" / "param_model_akhir.json").read_text())
m_ev = {"m_rev": param["model"]["A"]["m_rev"], "m_cont": param["model"]["A"]["m_cont"]}
R_ev = {r["event_id"]: r for s in ("dev", "calib") for r in lab[s]}
OUT = {}

for key, cfg in MODEL.items():
    pfx = key.lower(); pos, neg, wr = cfg["pos"], cfg["neg"], cfg["warna"]
    H = {}
    dev_t = [r for r in lab["dev"] if cfg["ikut"](r["label"])]
    prior = sum(cfg["y"](r["label"]) for r in dev_t) / len(dev_t)
    H["prior"] = prior
    # ---------- 1. data
    th = sorted({r["session_date"][:4] for r in dev_t})
    per_tahun = {y: Counter(cfg["y"](r["label"]) for r in dev_t if r["session_date"][:4] == y) for y in th}
    cal_t = [r for r in lab["calib"] if cfg["ikut"](r["label"])]
    H["data"] = {"dev": {"n": len(dev_t), "pos": sum(cfg["y"](r["label"]) for r in dev_t)},
                 "calib": {"n": len(cal_t), "pos": sum(cfg["y"](r["label"]) for r in cal_t)},
                 "per_tahun": {y: {"n": sum(c.values()), "pos": c[True]} for y, c in per_tahun.items()},
                 "label_asal": dict(Counter(r["label"] for r in lab["dev"]))}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    xs = th + ["2024"]; ps = [per_tahun[y][True] / sum(per_tahun[y].values()) for y in th] + [H["data"]["calib"]["pos"] / H["data"]["calib"]["n"]]
    ns = [sum(per_tahun[y].values()) for y in th] + [H["data"]["calib"]["n"]]
    ax.bar(xs, ps, color=[wr] * len(th) + [ORANYE], width=.62, label=pos)
    ax.bar(xs, [1 - p for p in ps], bottom=ps, color=ABU, width=.62, label=neg)
    for x, p, n in zip(xs, ps, ns):
        ax.text(x, p / 2, f"{p:.0%}", ha="center", va="center", color="white", fontsize=8.5)
        ax.text(x, 1.02, f"n {n}", ha="center", fontsize=8, color=INK2)
    ax.axhline(prior, color=INK, ls=":", lw=1); ax.set_ylim(0, 1.1); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(f"Porsi kelas per tahun (dev 2016–2023; 2024 = kalibrasi). Garis titik = porsi {pos} dev {prior:.1%}".replace(".", ","), fontsize=9.5)
    simpan(fig, f"{pfx}_s01_data.png")
    # ---------- 2. walk-forward
    skor = kj["tahap"][key]["skor"]; terpilih = kj["tahap"][key]["terpilih"]
    oof = [r for r in kas["oof"] if cfg["ikut"](r["label"])]
    s_o = np.array([float(r[cfg["kol"]]) for r in oof]); y_o = np.array([cfg["y"](r["label"]) for r in oof])
    d_o = [r["session_date"] for r in oof]
    pf = {}
    for y in sorted({d[:4] for d in d_o}):
        tr = [r for r in dev_t if r["session_date"] < f"{y}-01-01"]; pi = sum(cfg["y"](r["label"]) for r in tr) / len(tr)
        msk = np.array([d[:4] == y for d in d_o])
        pf[y] = {"n": int(msk.sum()), "model": ll(s_o[msk], y_o[msk]), "prior": ll(np.full(msk.sum(), pi), y_o[msk]), "pi_latih": pi}
    tot_prior = sum(pf[y]["prior"] * pf[y]["n"] for y in pf) / sum(pf[y]["n"] for y in pf)
    H["wf"] = {"skor": skor, "terpilih": terpilih, "per_lipatan": pf, "prior_gabungan": tot_prior,
               "model_gabungan": ll(s_o, y_o)}
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    cf = list(skor); v = [skor[c] for c in cf]
    axs[0].barh(range(len(cf)), v, color=[wr if c == terpilih else ABU for c in cf], height=.65)
    for i, x in enumerate(v):
        axs[0].text(x + .0005, i, f"{x:.4f}".replace(".", ","), va="center", fontsize=8)
    axs[0].axvline(tot_prior, color=ORANYE, ls="--", lw=1.2); axs[0].text(tot_prior, -0.8, " prior", color=ORANYE, fontsize=8.5)
    axs[0].set_yticks(range(len(cf)), cf); axs[0].invert_yaxis()
    lo = min(v + [tot_prior]); hi = max(v + [tot_prior]); axs[0].set_xlim(lo - (hi - lo) * .3, hi + (hi - lo) * .35)
    axs[0].set_xlabel("log loss biner OOF gabungan 2019–2023"); axs[0].set_title(f"Grid konfigurasi (terpilih: {terpilih})", fontsize=10)
    yy = list(pf)
    axs[1].plot(yy, [pf[y]["model"] for y in yy], marker="o", color=wr, lw=1.8, label=f"tahap {key}")
    axs[1].plot(yy, [pf[y]["prior"] for y in yy], marker="s", color=ORANYE, lw=1.6, label="prior lipatan")
    axs[1].set_ylabel("log loss biner"); axs[1].legend(frameon=False, fontsize=8.5); axs[1].grid(axis="y", color=GRID)
    axs[1].set_title("Per lipatan walk-forward", fontsize=10)
    simpan(fig, f"{pfx}_s02_walk_forward.png")
    # ---------- 3. model akhir
    mk = kj["model_akhir"][key]; agg = {}
    for n_, g in mk["gain"].items():
        b = n_.split("=")[0]; agg[b] = agg.get(b, 0) + g
    H["model_akhir"] = {**{k: v for k, v in mk.items() if k != "gain"}, "gain": dict(sorted(agg.items(), key=lambda t: -t[1]))}
    fig, ax = plt.subplots(figsize=(8, 5)); ur = list(H["model_akhir"]["gain"])
    ax.barh(range(len(ur)), [100 * agg[c] for c in ur], color=wr, height=.65)
    for i, c in enumerate(ur):
        ax.text(100 * agg[c] + .3, i, f"{100 * agg[c]:.1f}%".replace(".", ","), va="center", fontsize=8)
    ax.set_yticks(range(len(ur)), [NAMA[c] for c in ur]); ax.invert_yaxis(); ax.set_xlabel("% total gain")
    ax.set_title(f"Kepentingan fitur model akhir tahap {key} (f04/f05 = jumlah kategorinya)", fontsize=10); ax.grid(axis="x", color=GRID)
    simpan(fig, f"{pfx}_s03_gain.png")
    # ---------- 4. sebaran fitur (dev 2016–2023)
    ev = [(fitur_dev[r["event_id"]], cfg["y"](r["label"])) for r in dev_t]
    ya = np.array([y for _, y in ev]); ua = {}
    fig, axs = plt.subplots(4, 4, figsize=(13, 11)); axs = axs.ravel()
    for ax, c in zip(axs, NUM):
        x = np.array([float(f[c]) for f, _ in ev]); lo_, hi_ = np.quantile(x, [.02, .98]); xc = np.clip(x, lo_, hi_)
        bp = ax.boxplot([xc[ya], xc[~ya]], widths=.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
        for p_, col in zip(bp["boxes"], (wr, ABU)):
            p_.set_facecolor(col); p_.set_alpha(.8)
        a_ = auc(x, ya); ua[c] = a_
        ax.set_xticks([1, 2], [pos[:4], neg[:6]]); ax.set_title(f"{NAMA[c]}\nAUC {a_:.3f}".replace(".", ","), fontsize=9); ax.grid(axis="y", color=GRID)
    for ax in axs[len(NUM):]:
        ax.axis("off")
    fig.suptitle(f"Sebaran 13 fitur numerik per kelas (dev 2016–2023, n {len(ev)}); kotak = kuartil, ujung 2% dipotong", fontsize=10.5)
    fig.tight_layout(); simpan(fig, f"{pfx}_s04a_sebaran_fitur.png")
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw={"width_ratios": [2, 2, 3, 5]})
    for ax, (c, ks) in zip(axs, KAT.items()):
        v_ = [f[c] for f, _ in ev]
        ps_ = [np.mean([y for (f, y), vv in zip(ev, v_) if vv == k]) for k in ks]; ns_ = [sum(1 for vv in v_ if vv == k) for k in ks]
        ax.bar(range(len(ks)), ps_, color=wr, width=.6)
        for i, (p_, n_) in enumerate(zip(ps_, ns_)):
            ax.text(i, p_ + .005, f"{p_:.0%}", ha="center", fontsize=8.5)
        ax.axhline(prior, color=INK, ls=":", lw=1)
        ax.set_xticks(range(len(ks)), [f"{LABEL_KAT.get(c, {}).get(k, k)}\nn {n_}" for k, n_ in zip(ks, ns_)], fontsize=8)
        ax.set_title(NAMA[c], fontsize=9.5); ax.set_ylim(0, max(ps_) * 1.3)
        if c in ("f01_jenis_level", "a6_seberang_tersentuh"):
            ua[c] = auc(np.array([float(vv) for vv in v_]), ya)
    axs[0].set_ylabel(f"porsi {pos}")
    fig.suptitle(f"Porsi {pos} per kategori (garis titik = porsi dev {prior:.1%})".replace(".", ","), fontsize=10.5, y=1.03)
    simpan(fig, f"{pfx}_s04b_fitur_kategori.png")
    se = {c: math.sqrt(a_ * (1 - a_) / min(ya.sum(), (~ya).sum())) for c, a_ in ua.items()}
    fig, ax = plt.subplots(figsize=(8, 5)); ur = sorted(ua, key=lambda c: -abs(ua[c] - .5))
    for i, c in enumerate(ur):
        ax.plot([ua[c] - 1.96 * se[c] * 1.0, ua[c] + 1.96 * se[c] * 1.0], [i, i], color=wr, lw=1.5)
        ax.plot(ua[c], i, "o", color=wr, ms=6, mec="white")
    ax.axvline(.5, color=INK, ls="--", lw=1); ax.set_yticks(range(len(ur)), [NAMA[c] for c in ur]); ax.invert_yaxis()
    ax.set_xlabel(f"AUC satu fitur untuk {pos} vs {neg} (garis = perkiraan IK 95%)"); ax.grid(axis="x", color=GRID)
    ax.set_title("Kekuatan pemisah satu fitur (dev 2016–2023)", fontsize=10)
    simpan(fig, f"{pfx}_s04c_auc_fitur.png")
    H["sebaran_fitur"] = {"auc_satu_fitur": ua}
    # ---------- 5. kalibrasi (deskriptif; tidak diterapkan)
    data = {}
    for s in SET:
        rr = [r for r in kas[s] if cfg["ikut"](r["label"])]
        data[s] = (np.array([float(r[cfg["kol"]]) for r in rr]), np.array([cfg["y"](r["label"]) for r in rr]),
                   [r["session_date"] for r in rr], rr)
    s_c, y_c = data["calib"][0], data["calib"][1]
    lg = np.log(np.clip(s_c, 1e-9, 1 - 1e-9) / (1 - np.clip(s_c, 1e-9, 1 - 1e-9)))
    taus = np.exp(np.linspace(np.log(.2), np.log(5), 2001)); lls = [ll(1 / (1 + np.exp(-lg / t)), y_c) for t in taus]
    tau = float(taus[int(np.argmin(lls))])

    def kal(s, y):
        x = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6))); X = np.c_[np.ones_like(x), x]; w = np.zeros(2)
        for _ in range(50):
            p = 1 / (1 + np.exp(-X @ w)); Hh = X.T @ (X * (p * (1 - p))[:, None]); w += np.linalg.solve(Hh + 1e-9 * np.eye(2), X.T @ (y - p))
        return float(w[0]), float(w[1])

    def ece(s, y, nb=10):
        q = np.quantile(s, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, nb - 1)
        return float(sum(abs(s[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any()))
    H["kalibrasi"] = {}
    for s in SET:
        sc, yv = data[s][0], data[s][1]
        H["kalibrasi"][s] = {"log_loss": ll(sc, yv), "log_loss_prior": ll(np.full_like(sc, prior), yv),
                             "brier": float(np.mean((sc - yv) ** 2)), "brier_prior": float(np.mean((prior - yv) ** 2)),
                             "ece": ece(sc, yv), "kal": kal(sc, yv), "rata_p": float(sc.mean()), "prevalensi": float(yv.mean())}
    sc_t = 1 / (1 + np.exp(-lg / tau))
    H["kalibrasi"]["tau_deskriptif"] = {"tau": tau, "log_loss_sebelum": ll(s_c, y_c), "log_loss_sesudah": ll(sc_t, y_c),
                                        "ece_sesudah": ece(sc_t, y_c), "kal_sesudah": kal(sc_t, y_c)}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3)); lim = 0
    for ax, s in zip(axs, SET):
        series = [(data[s][0], "model (tanpa τ)", wr, "o")] + ([(sc_t, f"dengan τ = {tau:.2f} (deskriptif)".replace(".", ","), ORANYE, "s")] if s == "calib" else [])
        nb = 10 if s == "oof" else 5
        for sc, nm, col, mkr in series:
            q = np.quantile(sc, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, sc, side="right") - 1, 0, nb - 1)
            xs_ = [sc[b == i].mean() for i in range(nb) if (b == i).any()]; ys_ = [data[s][1][b == i].mean() for i in range(nb) if (b == i).any()]
            ax.plot(xs_, ys_, marker=mkr, color=col, lw=1.6, label=nm); lim = max(lim, max(xs_), max(ys_))
        ax.set_title(f"{SET[s]} (ECE {H['kalibrasi'][s]['ece']:.3f}, slope {H['kalibrasi'][s]['kal'][1]:.2f})".replace(".", ","), fontsize=9.5)
        ax.legend(frameon=False, fontsize=8); ax.grid(color=GRID)
    for ax in axs:
        L = min(1, lim * 1.15); ax.plot([0, 1], [0, 1], color=INK2, lw=.8, ls=":"); ax.set_xlim(0, L); ax.set_ylim(0, L)
        ax.set_xlabel(f"peluang {pos} rata-rata (kuantil)")
    axs[0].set_ylabel(f"porsi {pos} aktual")
    simpan(fig, f"{pfx}_s05_kalibrasi.png")
    # ---------- 6–10. metrik klasifikasi
    H["metrik"] = {}
    for s in SET:
        sc, yv, dts, rr = data[s]
        cara = {"argmax": sc >= .5, "prior": sc >= prior}
        aksi = [ma.rekomendasi(*ma.nilai_harapan([float(r["k_p_rev"]), float(r["k_p_cont"]), float(r["k_p_net"])], 2.0, 1.0, m_ev), 0.1) for r in rr]
        Hs = {"n": int(len(yv)), "n_pos": int(yv.sum()), "cara": {k: biner(v, yv) for k, v in cara.items()},
              "mayoritas": biner(np.zeros_like(yv), yv),
              "aturan": {"pos": dict(Counter(a for a, y in zip(aksi, yv) if y)), "neg": dict(Counter(a for a, y in zip(aksi, yv) if not y))},
              "roc_auc": auc(sc, yv), "pr_auc_pos": ap(sc, yv), "pr_auc_neg": ap(1 - sc, ~yv), "prev_pos": float(yv.mean())}
        bs = []
        for i in klaster_idx(dts):
            b_ = {"roc_auc": auc(sc[i], yv[i]), "pr_auc_pos": ap(sc[i], yv[i]), "pr_auc_neg": ap(1 - sc[i], ~yv[i])}
            for k, v in cara.items():
                m_ = biner(v[i], yv[i])
                for mm in ("akurasi", "balanced_accuracy", "macro_f1", "weighted_f1"):
                    b_[f"{k}:{mm}"] = m_[mm]
                for kk in ("pos", "neg"):
                    for mm in ("presisi", "recall", "spesifisitas", "f1"):
                        b_[f"{k}:{kk}:{mm}"] = m_["per_kelas"][kk][mm]
            mj = biner(np.zeros_like(yv[i]), yv[i])
            for mm in ("akurasi", "balanced_accuracy", "macro_f1", "weighted_f1"):
                b_[f"mayoritas:{mm}"] = mj[mm]
            bs.append(b_)
        Hs["ik"] = {k: ik([b[k] for b in bs]) for k in bs[0]}
        H["metrik"][s] = Hs
    M_ = H["metrik"]
    # 6. distribusi aktual vs tebakan
    fig, ax = plt.subplots(figsize=(9.5, 3.8)); y0 = 0; lbl = []
    for s in SET:
        for nm, n_pos in (("aktual", M_[s]["n_pos"]), ("argmax (0,5)", M_[s]["cara"]["argmax"]["tp"] + M_[s]["cara"]["argmax"]["fp"]),
                          (f"ambang prior ({prior:.3f})".replace(".", ","), M_[s]["cara"]["prior"]["tp"] + M_[s]["cara"]["prior"]["fp"])):
            p_ = n_pos / M_[s]["n"]
            ax.barh(y0, p_, color=wr, height=.7, label=pos if y0 == 0 else None); ax.barh(y0, 1 - p_, left=p_, color=ABU, height=.7, label=neg if y0 == 0 else None)
            ax.text(p_ / 2 if p_ > .06 else p_ + .01, y0, f"{p_:.0%}", va="center", ha="center" if p_ > .06 else "left", fontsize=8.5, color="white" if p_ > .06 else INK)
            lbl.append(f"{SET[s]} · {nm}"); y0 += 1
        y0 += .6
    pos_y = [0, 1, 2, 3.6, 4.6, 5.6]
    ax.set_yticks(pos_y, lbl, fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), fontsize=8.5)
    ax.set_title("Porsi kelas aktual dan porsi kelas yang ditebak", fontsize=10)
    simpan(fig, f"{pfx}_s06_distribusi.png")
    # 7. konfusi
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6))
    for i, s in enumerate(SET):
        for j, k in enumerate(("argmax", "prior")):
            c_ = M_[s]["cara"][k]
            heat(axs[i, j], [[c_["tp"], c_["fn"]], [c_["fp"], c_["tn"]]], [pos, neg], [pos, neg],
                 f"{SET[s]} · {'argmax (0,5)' if k == 'argmax' else f'ambang prior ({prior:.3f})'.replace('.', ',')}")
        at = M_[s]["aturan"]
        heat(axs[i, 2], [[at["pos"].get(a, 0) for a in AKSI], [at["neg"].get(a, 0) for a in AKSI]], [pos, neg],
             ["Rev", "Cont", "tidak"], f"{SET[s]} · aturan keputusan kaskade (δ 0,1)")
    fig.tight_layout(); simpan(fig, f"{pfx}_s07_konfusi.png")
    # 8. metrik keseluruhan
    met = ("akurasi", "balanced_accuracy", "macro_f1", "weighted_f1"); nmm = ("Akurasi", "Balanced accuracy", "Macro-F1", "Weighted-F1")
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, mm, nm in zip(axs, met, nmm):
        x0 = 0
        for s in SET:
            for k, col in (("argmax", ABU), ("prior", wr), ("mayoritas", INK2)):
                v_ = M_[s]["cara"][k][mm] if k != "mayoritas" else M_[s]["mayoritas"][mm]; e_ = M_[s]["ik"][f"{k}:{mm}"]
                ax.bar(x0, v_, color=col, width=.8, label={"argmax": "argmax", "prior": "ambang prior", "mayoritas": "mayoritas"}[k] if (s == "oof" and mm == "akurasi") else None)
                ax.errorbar(x0, v_, yerr=[[max(v_ - e_[0], 0)], [max(e_[1] - v_, 0)]], color=INK, capsize=2, lw=.9)
                x0 += 1
            x0 += .7
        ax.set_xticks([1, 4.7], ["OOF", "2024"]); ax.set_ylim(0, 1); ax.set_title(nm, fontsize=10); ax.grid(axis="y", color=GRID)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.06))
    simpan(fig, f"{pfx}_s08_metrik_keseluruhan.png")
    # 9. per kelas
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, s in zip(axs, SET):
        x0 = 0; xt = []
        for k in ("argmax", "prior"):
            for kk, nmk in (("pos", pos), ("neg", neg)):
                pk = M_[s]["cara"][k]["per_kelas"][kk]
                for j, (mm, col) in enumerate((("presisi", wr), ("recall", ORANYE), ("spesifisitas", ABU), ("f1", INK))):
                    v_ = 0 if math.isnan(pk[mm]) else pk[mm]
                    ax.bar(x0 + j * .2, v_, width=.2, color=col, label=mm if (x0 == 0) else None)
                xt.append((x0 + .3, f"{nmk}\n{'argmax' if k == 'argmax' else 'prior'}")); x0 += 1.1
        ax.set_xticks([a for a, _ in xt], [b for _, b in xt], fontsize=8); ax.set_ylim(0, 1); ax.set_title(SET[s], fontsize=10); ax.grid(axis="y", color=GRID)
    axs[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(1.05, -.2))
    simpan(fig, f"{pfx}_s09_per_kelas.png")
    # 10. ROC dan PR per kelas
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for s, ls in (("oof", "-"), ("calib", "--")):
        sc, yv = data[s][0], data[s][1]
        for ax, (sv, yy_, nm, col, key_) in zip(axs[1:], ((sc, yv, pos, wr, "pr_auc_pos"), (1 - sc, ~yv, neg, ABU if s == "oof" else INK2, "pr_auc_neg"))):
            t_ = np.unique(sv)[::-1]; rec = [((sv >= x) & yy_).sum() / yy_.sum() for x in t_]; pre = [((sv >= x) & yy_).sum() / (sv >= x).sum() for x in t_]
            ax.plot(rec, pre, ls=ls, color=col if s == "oof" else ORANYE, lw=1.5, label=f"{SET[s]} AP {M_[s][key_]:.3f} (dasar {yy_.mean():.3f})".replace(".", ","))
            ax.axhline(yy_.mean(), color=col if s == "oof" else ORANYE, ls=":", lw=.8)
        t_ = np.unique(sc)[::-1]; tpr = [0] + [((sc >= x) & yv).sum() / yv.sum() for x in t_]; fpr = [0] + [((sc >= x) & ~yv).sum() / (~yv).sum() for x in t_]
        axs[0].plot(fpr, tpr, ls=ls, color=wr if s == "oof" else ORANYE, lw=1.6, label=f"{SET[s]} AUC {M_[s]['roc_auc']:.3f}".replace(".", ","))
    axs[0].plot([0, 1], [0, 1], color=INK2, ls=":", lw=.8); axs[0].set_xlabel("FPR"); axs[0].set_ylabel("TPR")
    axs[0].set_title(f"ROC ({pos} vs {neg}; sama untuk kedua kelas)", fontsize=9.5)
    for ax, nm in zip(axs[1:], (pos, neg)):
        ax.set_xlabel("recall"); ax.set_ylabel("presisi"); ax.set_ylim(0, 1.02); ax.set_title(f"Presisi–recall kelas {nm}", fontsize=9.5)
    for ax in axs:
        ax.legend(frameon=False, fontsize=7.8, loc="lower left" if ax is not axs[0] else "lower right"); ax.grid(color=GRID)
    simpan(fig, f"{pfx}_s10_roc_pr.png")
    OUT[key] = H

(D / "dokumen_tahap.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
print("[selesai]")
