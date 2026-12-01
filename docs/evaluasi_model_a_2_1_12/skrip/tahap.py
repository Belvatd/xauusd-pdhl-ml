"""Angka dan gambar tahap 1, 2, 4, 5 serta perbandingan antar-label untuk model A 2/1/12. EKSPLORATIF.

Data uji tidak dibaca. Bootstrap klaster mingguan 1.000 ulangan, seed 20261117.

    python tahap.py <akar runs> <folder dokumen docs/evaluasi_model_a_2_1_12>
"""
import csv
import datetime as dt
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS, DOC = Path(sys.argv[1]), Path(sys.argv[2])
G = DOC / "gambar"; G.mkdir(parents=True, exist_ok=True)
RN = RUNS / "fvg_2_1_12"; E = RN / "model" / "eksplorasi_fvg"; B = E / "evaluasi_klasifikasi"
K = ("Reversal", "Continuation", "Netral")
N_BOOT, SEED = 1000, 20261117
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BIRU, ORANYE, AQUA, ABU, UNGU = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2", "#7c5cc4"
WK = dict(zip(K, (BIRU, ORANYE, AQUA)))
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": ABU, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
OUT = {}


def baca(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def minggu(d):
    t = dt.date.fromisoformat(d)
    return (t - dt.timedelta(days=t.weekday())).isoformat()


def klaster(dates, rng):
    w = np.array([minggu(d) for d in dates]); u, inv = np.unique(w, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(u))]
    for _ in range(N_BOOT):
        yield np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))])


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                  # peringkat rata-rata untuk nilai seri
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_arah_ik(rows, aw):
    R = [r for r in rows if r["label"] != "Netral"]
    s = np.array([float(r[aw + "p_rev"]) / (float(r[aw + "p_rev"]) + float(r[aw + "p_cont"])) for r in R])
    y = np.array([r["label"] == "Reversal" for r in R])
    rng = np.random.default_rng(SEED)
    bs = [auc(s[i], y[i]) for i in klaster([r["session_date"] for r in R], rng)]
    return {"auc": auc(s, y), "ik": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], "n": len(R)}


def simpan(fig, nama):
    fig.savefig(G / nama, dpi=150, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- tahap 1: label
skema = {"2/1/8": RUNS / "tesis", "1/1/12": RUNS / "fvg_1_1_12", "2/1/12": RN}
porsi = {}
for nm, rr in skema.items():
    c = Counter(r["label"] for r in baca(rr / "data" / "labels_dev.csv")); n = sum(c.values())
    porsi[nm] = {"n": n, **{k: c[k] / n for k in K}}
cal = Counter(r["label"] for r in baca(RN / "data" / "labels_calib.csv"))
per_tahun = defaultdict(Counter)
for r in baca(RN / "data" / "labels_dev.csv"):
    per_tahun[r["session_date"][:4]][r["label"]] += 1
OUT["label"] = {"dev": porsi, "calib_2_1_12": dict(cal),
                "per_tahun": {y: dict(c) for y, c in sorted(per_tahun.items())}}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
for j, nm in enumerate(porsi):
    kiri = 0
    for k in K:
        v = porsi[nm][k]; axs[0].barh(j, v, left=kiri, color=WK[k], height=.62, edgecolor=SURF, lw=1.5,
                                      label=k if j == 0 else None)
        axs[0].text(kiri + v / 2, j, f"{v:.0%}", ha="center", va="center", color="white", fontsize=8.5); kiri += v
axs[0].set_yticks(range(3), [f"{nm}\n(n {porsi[nm]['n']})" for nm in porsi]); axs[0].invert_yaxis()
axs[0].set_xlim(0, 1); axs[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axs[0].set_title("Sebaran label dev 2016–2023 per skema", fontsize=10)
axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, fontsize=8.5)
th = sorted(per_tahun); bawah = np.zeros(len(th))
for k in K:
    v = np.array([per_tahun[y][k] / sum(per_tahun[y].values()) for y in th])
    axs[1].bar(th, v, bottom=bawah, color=WK[k], width=.7, edgecolor=SURF, lw=1.5)
    for x, b0, vv in zip(th, bawah, v):
        axs[1].text(x, b0 + vv / 2, f"{vv:.0%}", ha="center", va="center", color="white", fontsize=7.5)
    bawah += v
axs[1].set_ylim(0, 1); axs[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axs[1].set_title("Label 2/1/12 per tahun (dev)", fontsize=10)
simpan(fig, "p01_label.png")

# ---------------------------------------------------------------- tahap 2: walk-forward
ab = json.loads((E / "output" / "ablation_rekonsiliasi.json").read_text())["A"]
OUT["walk_forward"] = {"skor": ab["skor"], "terpilih": ab["terpilih"], "banding": ab["banding"]}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
cf = list(ab["skor"]); v = [ab["skor"][c] for c in cf]
axs[0].barh(range(len(cf)), v, color=[BIRU if c == ab["terpilih"] else ABU for c in cf], height=.65)
for i, x in enumerate(v):
    axs[0].text(x + .002, i, f"{x:.4f}".replace(".", ","), va="center", fontsize=8)
g = ab["banding"]["gabungan"]
for val, nm, col, ha in ((g["ll_b0"], "B0", ORANYE, "left"), (g["ll_b1"], "B1", UNGU, "right")):
    axs[0].axvline(val, color=col, ls="--", lw=1.2)
    axs[0].text(val + (.0008 if ha == "left" else -.0008), len(cf) - .35, nm, color=col, fontsize=8.5, ha=ha)
axs[0].set_yticks(range(len(cf)), cf); axs[0].invert_yaxis(); axs[0].set_xlim(.82, .93)
axs[0].set_xlabel("log loss OOF gabungan 2019–2023 (lebih kecil = lebih baik)")
axs[0].set_title("Grid konfigurasi GB (terpilih: biru)", fontsize=10)
pt = ab["banding"]["per_tahun"]; th = [p["tahun"] for p in pt]
for key, nm, col, mk in (("ll_model", "Model A", BIRU, "o"), ("ll_b0", "B0", ORANYE, "s"), ("ll_b1", "B1", UNGU, "^")):
    axs[1].plot(th, [p[key] for p in pt], marker=mk, color=col, lw=1.8, label=nm)
axs[1].set_xticks(th); axs[1].set_ylabel("log loss"); axs[1].legend(frameon=False, fontsize=8.5)
axs[1].set_title("Per lipatan walk-forward: model A vs pembanding", fontsize=10); axs[1].grid(axis="y", color=GRID)
simpan(fig, "p02_walk_forward.png")

# ---------------------------------------------------------------- tahap 3: model akhir
param = json.loads((E / "model_akhir" / "param_model_akhir.json").read_text())
pm = param["model"]["A"]
OUT["model_akhir"] = {k: pm[k] for k in ("konfigurasi", "jumlah_pohon", "n_latih", "n_purged", "tau",
                                          "m_rev", "m_cont", "n_netral_dev")}
OUT["model_akhir"]["manifest"] = json.loads((E / "model_akhir" / "MANIFEST_MODEL_AKHIR.json").read_text())
try:
    import lightgbm as lgb
    bst = lgb.Booster(model_file=str(E / "model_akhir" / "model_A.txt"))
    gn = bst.feature_importance("gain"); tot = gn.sum(); agg = defaultdict(float)
    for n, x in zip(bst.feature_name(), gn):
        agg[n.split("=")[0]] += 100 * x / tot
    OUT["model_akhir"]["gain"] = dict(sorted(agg.items(), key=lambda t: -t[1]))
except ImportError:
    pass

# ---------------------------------------------------------------- tahap 4: kalibrasi
OUT["kalibrasi"] = pm["calib"]
cb = baca(B / "baris_calib.csv"); tau = pm["tau"]
P1 = np.array([[float(r["m_p_rev"]), float(r["m_p_cont"]), float(r["m_p_net"])] for r in cb])
P0 = np.exp(tau * np.log(P1)); P0 /= P0.sum(1, keepdims=True)      # sebelum τ: softmax(z), z = τ·log p + c
Y = np.array([[r["label"] == k for k in K] for r in cb])
fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
for j, (ax, k) in enumerate(zip(axs, K)):
    lim = 0
    for P, nm, col, mk in ((P0, "sebelum τ", ABU, "s"), (P1, "sesudah τ", WK[k], "o")):
        q = np.quantile(P[:, j], np.linspace(0, 1, 6)); bi = np.clip(np.searchsorted(q, P[:, j], side="right") - 1, 0, 4)
        xs = [P[bi == i, j].mean() for i in range(5) if (bi == i).any()]
        ys = [Y[bi == i, j].mean() for i in range(5) if (bi == i).any()]
        ax.plot(xs, ys, marker=mk, color=col, lw=1.6, label=nm)
        lim = max(lim, max(xs), max(ys))
    lim = min(1, lim * 1.15)
    ax.plot([0, 1], [0, 1], color=INK2, lw=.8, ls=":"); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_title(f"{k} (ECE {pm['calib']['sebelum']['ece'][k]:.3f} → {pm['calib']['sesudah']['ece'][k]:.3f})".replace(".", ","), fontsize=9.5)
    ax.set_xlabel("peluang rata-rata (5 kuantil)"); ax.grid(color=GRID)
axs[0].set_ylabel("porsi kejadian aktual"); axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle(f"Reliabilitas validasi 2024 (n 216), τ = {tau:.4f}".replace(".", ","), fontsize=10.5)
simpan(fig, "p03_kalibrasi.png")

# ---------------------------------------------------------------- tahap 5: aturan keputusan
DEL = ("0", "0.1", "0.2", "0.3")


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def strategi(rows):
    out = {}
    for d in DEL:
        out[f"SM δ={d}"] = [r[f"m_rek_{d}"] for r in rows]
    out["S0 selalu Reversal"] = ["Reversal"] * len(rows)
    out["S1 Reversal bila wick ≥ θ"] = ["Reversal" if r["b1_terpenuhi"].lower() == "true" else "Abstain" for r in rows]
    out["S2 selalu Continuation"] = ["Continuation"] * len(rows)
    return out


def r_aksi(r, a):
    return {"Reversal": float(r["R_rev"]), "Continuation": float(r["R_cont"]), "Abstain": 0.0}[a]


def ringkas(rows, aksi):
    n = len(rows); R = np.array([r_aksi(r, a) for r, a in zip(rows, aksi)]); t = np.array([a != "Abstain" for a in aksi])
    tepat = sum(1 for r, a in zip(rows, aksi) if a != "Abstain" and r["label"] == a)
    rng = np.random.default_rng(SEED); bpe, bpt = [], []
    for i in klaster([r["session_date"] for r in rows], rng):
        bpe.append(R[i].mean())
        if t[i].any():
            bpt.append(R[i][t[i]].sum() / t[i].sum())
    c = Counter(aksi)
    return {"n": n, "n_rev": c["Reversal"], "n_cont": c["Continuation"], "n_abstain": c["Abstain"],
            "cakupan": float(t.mean()), "r_per_event": float(R.mean()),
            "ik_r_per_event": [float(np.percentile(bpe, 2.5)), float(np.percentile(bpe, 97.5))],
            "r_per_transaksi": float(R[t].mean()) if t.any() else None,
            "ik_r_per_transaksi": [float(np.percentile(bpt, 2.5)), float(np.percentile(bpt, 97.5))] if bpt else None,
            "ketepatan": tepat / t.sum() if t.any() else None, "ik_ketepatan": wilson(tepat, int(t.sum())),
            "tepat_rev": sum(1 for r, a in zip(rows, aksi) if a == "Reversal" and r["label"] == "Reversal"),
            "tepat_cont": sum(1 for r, a in zip(rows, aksi) if a == "Continuation" and r["label"] == "Continuation")}


kp = {}
for s, nm in (("oof", "OOF 2019–2023"), ("calib", "Validasi 2024")):
    rows = baca(B / f"baris_{s}.csv")
    kp[s] = {k: ringkas(rows, a) for k, a in strategi(rows).items()}
    if s == "oof":
        kp["oof_per_tahun"] = {y: ringkas([r for r in rows if r["session_date"][:4] == y],
                                          [r["m_rek_0.1"] for r in rows if r["session_date"][:4] == y])
                               for y in sorted({r["session_date"][:4] for r in rows})}
contoh = {}
for r in baca(B / "baris_calib.csv"):
    a = r["m_rek_0.1"]; skor = max(float(r["m_E_rev"]), float(r["m_E_cont"]))
    target = {"Reversal": .25, "Continuation": .2, "Abstain": 0.0}[a]
    if a not in contoh or abs(skor - target) < abs(contoh[a]["_s"] - target):
        contoh[a] = {**r, "_s": skor}
kp["contoh_2024"] = {a: {k: v for k, v in c.items() if k != "_s"} for a, c in contoh.items()}
kp["m"] = {"m_rev": pm["m_rev"], "m_cont": pm["m_cont"], "a": param["a"], "b": param["b"]}
OUT["keputusan"] = kp
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, s, nm in ((axs[0], "oof", "OOF 2019–2023 (n 1.100)"), (axs[1], "calib", "Validasi 2024 (n 216)")):
    ks = list(kp[s]); v = [kp[s][k]["r_per_event"] for k in ks]; lo = [kp[s][k]["ik_r_per_event"][0] for k in ks]
    hi = [kp[s][k]["ik_r_per_event"][1] for k in ks]
    col = [BIRU if k.startswith("SM") else ABU for k in ks]
    ax.barh(range(len(ks)), v, color=col, height=.6)
    ax.errorbar(v, range(len(ks)), xerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", ecolor=INK, lw=1, capsize=2.5)
    for i, k in enumerate(ks):
        st = kp[s][k]
        ax.text(max(hi[i], 0) + .01, i, f"{st['r_per_event']:+.3f}R · {st['n_rev']}R/{st['n_cont']}C".replace(".", ","),
                va="center", fontsize=7.8, color=INK2)
    ax.axvline(0, color=INK, lw=.8); ax.set_title(nm, fontsize=10); ax.grid(axis="x", color=GRID)
    ax.set_xlabel("R kotor rata-rata per event (abstain = 0), IK 95% klaster mingguan")
axs[0].set_yticks(range(len(ks)), ks); axs[0].invert_yaxis()
for ax in axs:
    ax.set_xlim(min(ax.get_xlim()[0], -.35), ax.get_xlim()[1] + .25)
simpan(fig, "p04_aturan_keputusan.png")

# ---------------------------------------------------------------- perbandingan antar-label
sumber = {"2/1/8": (RUNS / "tesis/model/eksplorasi_fvg/evaluasi_model_a", "gb_",
                    Path("docs/evaluasi_model_a_218/klasifikasi/klasifikasi.json"), RUNS / "tesis"),
          "1/1/12": (RUNS / "fvg_1_1_12/model/eksplorasi_fvg/evaluasi_klasifikasi", "m_",
                     Path("docs/evaluasi_model_a_1_1_12/klasifikasi/klasifikasi.json"), RUNS / "fvg_1_1_12"),
          "2/1/12": (B, "m_", DOC / "klasifikasi/klasifikasi.json", RN)}
banding = {}
for nm, (bf, aw, kj, rr) in sumber.items():
    kl = json.loads(Path(kj).read_text())
    pa = json.loads((rr / "model/eksplorasi_fvg/model_akhir/param_model_akhir.json").read_text())["model"]["A"]
    abl = json.loads((rr / "model/eksplorasi_fvg/output/ablation_rekonsiliasi.json").read_text())["A"]["banding"]["gabungan"]
    banding[nm] = {"konfigurasi": pa["konfigurasi"]["id"], "tau": pa["tau"], "m_rev": pa["m_rev"],
                   "oof_ll": abl["ll_model"], "oof_b0": abl["ll_b0"], "oof_d_b0": abl["D_b0"],
                   "cal_ll": pa["calib"]["sesudah"]["log_loss"], "cal_b0": pa["calib"]["B0"]["log_loss"]}
    for s in ("oof", "calib"):
        banding[nm][s] = {"akurasi": kl[s]["argmax"]["akurasi"], "balanced_accuracy": kl[s]["argmax"]["balanced_accuracy"],
                          "macro_f1": kl[s]["argmax"]["macro_f1"], "mcc": kl[s]["argmax"]["mcc"],
                          "bacc_prior": kl[s]["argmax_prior"]["balanced_accuracy"],
                          "roc_makro": kl[s]["roc_auc_makro"], "auc_netral": kl[s]["roc_auc"]["Netral"],
                          "arah": auc_arah_ik(baca(Path(bf) / f"baris_{s}.csv"), aw)}
OUT["banding"] = banding
(DOC / "tahap.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
for nm, b in banding.items():
    print(nm, b["konfigurasi"], f"tau {b['tau']:.3f} OOF {b['oof_ll']:.4f} (B0 {b['oof_b0']:.4f}) 2024 {b['cal_ll']:.4f} (B0 {b['cal_b0']:.4f})",
          {s: (round(b[s]["arah"]["auc"], 3), [round(x, 3) for x in b[s]["arah"]["ik"]]) for s in ("oof", "calib")})
for s in ("oof", "calib"):
    print(s)
    for k, v in kp[s].items():
        print(f"  {k:28s} rev {v['n_rev']:4d} cont {v['n_cont']:4d} abst {v['n_abstain']:4d} R/ev {v['r_per_event']:+.3f} {[round(x,3) for x in v['ik_r_per_event']]} R/tr {v['r_per_transaksi'] if v['r_per_transaksi'] is None else round(v['r_per_transaksi'],3)} tepat {None if v['ketepatan'] is None else round(v['ketepatan'],3)}")
print("per tahun", {y: (v["n_rev"], v["n_cont"], round(v["r_per_event"], 3)) for y, v in kp["oof_per_tahun"].items()})
