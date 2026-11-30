"""Gambar metrik evaluasi model A (label 2/1/8). Membaca `metrik_model_a.json` dari `hitung.py`.

    <python> docs/evaluasi_model_a_218/skrip/gambar.py <runs-dir> docs/evaluasi_model_a_218/gambar
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8983", "#e4e3df"
BIRU, ORANYE, AQUA, KUNING = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
ABU1, ABU2 = "#8a8983", "#c9c8c2"
KELAS = ("Reversal", "Continuation", "Netral")
W_KELAS = dict(zip(KELAS, (BIRU, ORANYE, AQUA)))
W_MODEL = {"GB": BIRU, "B0": ABU1, "B1": ABU2}
NAMA_MODEL = {"GB": "Model A", "B0": "B0 (frekuensi kelas)", "B1": "B1 (heuristik wick)"}
W_STRAT = {"SM": BIRU, "S0": ORANYE, "S1": AQUA, "S2": KUNING}
NAMA_STRAT = {"SM": "SM (model A, δ = 0,1)", "S0": "S0 selalu reversal", "S1": "S1 aturan wick",
              "S2": "S2 selalu continuation"}
SET = ("oof", "calib", "uji")
NAMA_SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024", "uji": "Uji 2025–Jul 2026"}
SINGKAT_SET = {"oof": "OOF", "calib": "Validasi 2024", "uji": "Uji"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
    "legend.fontsize": 8.5, "figure.dpi": 150, "axes.axisbelow": True,
})


def koma(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def simpan(fig, nama, out, judul=None):
    if judul:
        fig.suptitle(judul, x=0.01, y=1.0 + 0.32 / fig.get_figheight(), ha="left", fontsize=11.5,
                     fontweight="bold", color=INK)
    fig.savefig(out / nama, bbox_inches="tight", dpi=170)
    plt.close(fig)
    print("  ", nama)


def batang(ax, xs, nilai, warna, lebar, label=None, teks=True, d=3):
    b = ax.bar(xs, nilai, lebar, color=warna, label=label, edgecolor=SURF, linewidth=1.2)
    if teks:
        for x, v in zip(xs, nilai):
            if v is not None and not np.isnan(v) and abs(v) > 1e-9:
                ax.text(x, v, koma(v, d), ha="center", va="bottom", fontsize=7.5, color=INK2)
    return b


def grup(ax, kunci_x, seri, warna, nama, d=3, teks=True, teks_kunci=None):
    """seri: {nama_seri: [nilai per kunci_x]}; teks_kunci membatasi label angka ke seri tertentu."""
    n = len(seri)
    lebar = 0.8 / n
    x0 = np.arange(len(kunci_x))
    for i, (k, v) in enumerate(seri.items()):
        batang(ax, x0 - 0.4 + lebar * (i + 0.5), [np.nan if a is None else a for a in v], warna[k],
               lebar * 0.92, nama.get(k, k), teks and (teks_kunci is None or k in teks_kunci), d)
    ax.set_xticks(x0, kunci_x)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- RQ1 / peluang
def g_kelas(H, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, s in enumerate(SET):
        jk = H[s]["jumlah_kelas"]
        n = sum(jk.values())
        kiri = 0
        for k in KELAS:
            v = jk[k] / n
            ax.barh(i, v, left=kiri, color=W_KELAS[k], edgecolor=SURF, linewidth=2,
                    label=k if i == 0 else None, height=0.55)
            ax.text(kiri + v / 2, i, f"{koma(v * 100, 1)}%\n({jk[k]})", ha="center", va="center",
                    fontsize=7.5, color="white" if k != "Netral" else INK)
            kiri += v
    ax.set_yticks(range(3), [f"{NAMA_SET[s]}\nn = {H[s]['n']}" for s in SET])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    simpan(fig, "g01_distribusi_kelas.png", out, "Distribusi kelas label per set")


def _rq1(H, s, nama):
    r = H[s]["rq1"]
    return r["model"]["GB"] if nama == "GB" else r["pembanding"][nama]


def g_logloss(H, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    grup(ax, [NAMA_SET[s] for s in SET],
         {m: [_rq1(H, s, m)["log_loss"] for s in SET] for m in ("GB", "B0", "B1")}, W_MODEL, NAMA_MODEL)
    ax.set_ylim(0.8, 1.03)
    ax.set_ylabel("Log loss (lebih kecil lebih baik)")
    ax.legend(ncol=3, loc="upper left")
    simpan(fig, "g02_log_loss.png", out, "Log loss model A dan pembanding")


def g_logloss_tahun(H, out):
    baris = []
    for s in SET:
        for g, v in H[s]["tambahan"]["per_kelompok"].items():
            baris.append((g, s, v))
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = np.arange(len(baris))
    for m, mk in (("GB", "o"), ("B0", "s"), ("B1", "^")):
        ax.plot(x, [v[m]["log_loss"] for _, _, v in baris], marker=mk, ms=6, lw=2 if m == "GB" else 1.4,
                color=W_MODEL[m], label=NAMA_MODEL[m])
    for i, (g, s, v) in enumerate(baris):
        ax.text(i, v["GB"]["log_loss"] - 0.012, koma(v["GB"]["log_loss"]), ha="center", va="top",
                fontsize=7.5, color=INK2)
    ax.set_xticks(x, [f"{g}\nn={v['n']}" for g, _, v in baris])
    for b in (4.5, 5.5):
        ax.axvline(b, color=MUTED, lw=0.8, ls="--")
    for xm, s in ((2, "oof"), (5, "calib"), (6.5, "uji")):
        ax.text(xm, 1.035, NAMA_SET[s], ha="center", fontsize=8, color=INK2)
    ax.set_ylim(0.85, 1.05)
    ax.set_ylabel("Log loss")
    ax.legend(ncol=3, loc="lower left")
    simpan(fig, "g03_log_loss_per_tahun.png", out, "Log loss per tahun (lipatan OOF, 2024, 2025, 2026)")


def g_selisih_ll(H, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y = 0
    ticks = []
    for s in SET:
        for k in ("B0", "B1"):
            v = H[s]["rq1"]["model"]["GB"]["selisih"][k]
            warna = BIRU if v["ik_atas"] < 0 else MUTED
            ax.plot([v["ik_bawah"], v["ik_atas"]], [y, y], color=warna, lw=2.2)
            ax.plot(v["rerata"], y, "o", color=warna, ms=7, mec=SURF, mew=1.5)
            ax.text(v["ik_atas"] + 0.002, y, f"{koma(v['rerata'], 4)}  [{koma(v['ik_bawah'], 4)}; "
                    f"{koma(v['ik_atas'], 4)}]", va="center", fontsize=7.5, color=INK2)
            ticks.append((y, f"{NAMA_SET[s]}: A − {k}"))
            y += 1
        y += 0.5
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.invert_yaxis()
    ax.set_xlim(-0.11, 0.06)
    ax.set_xlabel("Selisih log loss per event (negatif = model A lebih baik); IK 95% bootstrap mingguan")
    ax.grid(axis="y", visible=False)
    simpan(fig, "g04_selisih_log_loss.png", out, "Selisih log loss model A terhadap B0 dan B1")


def g_brier(H, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    grup(ax, [NAMA_SET[s] for s in SET],
         {m: [_rq1(H, s, m)["brier"] for s in SET] for m in ("GB", "B0", "B1")}, W_MODEL, NAMA_MODEL)
    ax.set_ylim(0.45, 0.63)
    ax.set_ylabel("Skor Brier multikelas (lebih kecil lebih baik)")
    ax.legend(ncol=3, loc="upper left")
    simpan(fig, "g05_brier.png", out, "Skor Brier model A dan pembanding")


def g_reliabilitas(H, out):
    fig, axs = plt.subplots(3, 3, figsize=(8.6, 8.4), sharex=True, sharey=True)
    for i, s in enumerate(SET):
        g = H[s]["rq1"]["model"]["GB"]
        for j, k in enumerate(KELAS):
            ax = axs[i, j]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
            bins = [b for b in g["reliabilitas"][k] if b["n"]]
            xs = [b["p_rerata"] for b in bins]
            ys = [b["frek"] for b in bins]
            ns = np.array([b["n"] for b in bins])
            ax.plot(xs, ys, color=W_KELAS[k], lw=1.6)
            ax.scatter(xs, ys, s=12 + 140 * ns / ns.max(), color=W_KELAS[k], edgecolor=SURF, zorder=3)
            ax.text(0.04, 0.93, f"ECE {koma(g['ece'][k])}", transform=ax.transAxes, fontsize=8, va="top")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(k)
            if j == 0:
                ax.set_ylabel(f"{NAMA_SET[s]}\nfrekuensi aktual")
            if i == 2:
                ax.set_xlabel("peluang rata-rata (bin)")
    fig.text(0.01, -0.01, "Ukuran titik sebanding jumlah event di bin. Garis putus = kalibrasi sempurna.",
             fontsize=8, color=INK2)
    simpan(fig, "g06_reliabilitas.png", out, "Diagram reliabilitas per kelas (model A)")


def g_ece(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.2), sharey=True)
    for ax, s in zip(axs, SET):
        grup(ax, list(KELAS), {m: [_rq1(H, s, m)["ece"][k] for k in KELAS] for m in ("GB", "B0", "B1")},
             W_MODEL, NAMA_MODEL, d=3, teks_kunci=("GB",))
        ax.set_title(NAMA_SET[s])
        ax.tick_params(axis="x", labelsize=8)
    axs[0].set_ylabel("ECE (10 bin; lebih kecil lebih baik)")
    fig.text(0.01, -0.03, "Angka hanya untuk model A; nilai lengkap B0/B1 ada di tabel dokumen.",
             fontsize=8, color=INK2)
    axs[0].legend(loc="upper left", fontsize=7.5)
    simpan(fig, "g07_ece.png", out, "Expected calibration error per kelas")


def g_sebaran(H, out):
    fig, axs = plt.subplots(3, 3, figsize=(8.8, 7.6), sharey=True)
    for i, s in enumerate(SET):
        u = H[s]["tambahan"]["urutan"]
        for j, k in enumerate(KELAS):
            ax = axs[i, j]
            data = [[e["p"][j] for e in u if e["label"] == lab] for lab in KELAS]
            bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                            medianprops={"color": INK, "lw": 1.2})
            for patch, lab in zip(bp["boxes"], KELAS):
                patch.set(facecolor=W_KELAS[lab], alpha=0.75, edgecolor=W_KELAS[lab])
            for q, d in enumerate(data):
                ax.text(q + 1.27, np.median(d), koma(float(np.median(d)), 2), ha="left",
                        va="center", fontsize=7, color=INK2)
            ax.set_xticks([1, 2, 3], ["aktual\nRev", "aktual\nCont", "aktual\nNet"], fontsize=7.5)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(f"p({k})")
            if j == 0:
                ax.set_ylabel(NAMA_SET[s])
    fig.text(0.01, -0.01, "Kotak = kuartil 1–3, garis = median. Model yang membedakan kelas akan "
             "memberi p(k) lebih tinggi pada event yang aktualnya k.", fontsize=8, color=INK2)
    simpan(fig, "g08_sebaran_peluang.png", out, "Sebaran peluang model A menurut kelas aktual")


def g_level(H, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    seri = {}
    kunci = []
    for s in SET:
        for lv in ("PDH", "PDL"):
            kunci.append(f"{SINGKAT_SET[s]}\n{lv}")
    for m in ("GB", "B0", "B1"):
        seri[m] = [_rq1(H, s, m)["per_level"][lv]["log_loss"] for s in SET for lv in ("PDH", "PDL")]
    grup(ax, kunci, seri, W_MODEL, NAMA_MODEL, d=3, teks_kunci=("GB",))
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_ylim(0.8, 1.07)
    ax.set_ylabel("Log loss")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    simpan(fig, "g09_log_loss_per_level.png", out, "Log loss per jenis level (PDH/PDL)")


def g_tau(H, out):
    seb = H["meta"]["calib_sebelum_tau"]
    ses = H["calib"]["rq1"]["model"]["GB"]
    metrik = ["Log loss", "Brier", "ECE Rev", "ECE Cont", "ECE Net"]
    a = [seb["log_loss"], seb["brier"]] + [seb["ece"][k] for k in KELAS]
    b = [ses["log_loss"], ses["brier"]] + [ses["ece"][k] for k in KELAS]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={"width_ratios": [2, 3]})
    grup(axs[0], metrik[:2], {"seb": a[:2], "ses": b[:2]}, {"seb": ABU1, "ses": BIRU},
         {"seb": "sebelum τ", "ses": f"sesudah τ = {koma(H['meta']['tau'], 3)}"}, d=4)
    axs[0].set_ylim(0.5, 1.0)
    grup(axs[1], metrik[2:], {"seb": a[2:], "ses": b[2:]}, {"seb": ABU1, "ses": BIRU},
         {"seb": "sebelum τ", "ses": "sesudah τ"}, d=3)
    axs[0].legend(loc="upper right", fontsize=7.5)
    simpan(fig, "g10_temperature_scaling.png", out, "Validasi 2024: efek temperature scaling")


# ---------------------------------------------------------------- klasifikasi
def g_konfusi(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, s in zip(axs, SET):
        k = H[s]["rq1"]["model"]["GB"]["klasifikasi"]["konfusi"]
        M = np.array([[k[a][p] for p in KELAS] for a in KELAS], float)
        R = M / M.sum(axis=1, keepdims=True)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(M[i, j])}\n{koma(R[i, j] * 100, 0)}%", ha="center", va="center",
                        fontsize=8, color="white" if R[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), ["Rev", "Cont", "Net"])
        ax.set_yticks(range(3), ["Rev", "Cont", "Net"])
        ax.set_xlabel("prediksi (argmax)")
        ax.set_ylabel("aktual")
        ax.grid(False)
        ax.set_title(NAMA_SET[s])
    fig.text(0.01, -0.03, "Persen = proporsi per baris (recall). Prediksi = kelas berpeluang tertinggi.",
             fontsize=8, color=INK2)
    simpan(fig, "g11_matriks_konfusi.png", out, "Matriks konfusi model A")


def g_akurasi(H, out):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, met, nm in ((axs[0], "akurasi", "Akurasi"), (axs[1], "macro_f1", "Macro-F1")):
        grup(ax, [NAMA_SET[s] for s in SET],
             {m: [_rq1(H, s, m)["klasifikasi"][met] for s in SET] for m in ("GB", "B0")},
             W_MODEL, NAMA_MODEL)
        ax.set_title(nm)
        ax.set_ylim(0, 0.8)
        ax.tick_params(axis="x", labelsize=8)
    axs[0].legend(loc="upper left", fontsize=7.5)
    fig.text(0.01, -0.03, "B0 memprediksi kelas terbanyak (Continuation) untuk semua event; B1 sama "
             "dengan B0 untuk argmax.", fontsize=8, color=INK2)
    simpan(fig, "g12_akurasi_macro_f1.png", out, "Akurasi dan macro-F1 (argmax)")


def g_per_kelas(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    W = {"precision": BIRU, "recall": ORANYE, "f1": AQUA}
    for ax, s in zip(axs, SET):
        pk = H[s]["rq1"]["model"]["GB"]["klasifikasi"]["per_kelas"]
        grup(ax, list(KELAS), {m: [pk[k][m] for k in KELAS] for m in W}, W,
             {"precision": "presisi", "recall": "recall", "f1": "F1"}, d=2)
        for j, k in enumerate(KELAS):
            ax.text(j, -0.1, f"diprediksi {pk[k]['n_prediksi']}", ha="center", fontsize=7, color=INK2)
        ax.set_title(NAMA_SET[s])
        ax.set_ylim(-0.14, 1.08)
        ax.tick_params(axis="x", labelsize=8, pad=14)
    axs[0].legend(loc="upper left", fontsize=7.5)
    fig.text(0.01, -0.04, "Reversal tidak pernah diprediksi (argmax) di 2024 dan uji: presisi tidak terdefinisi, recall dan F1 = 0.",
             fontsize=8, color=INK2)
    simpan(fig, "g13_presisi_recall_f1.png", out, "Presisi, recall, dan F1 per kelas")


def _roc(skor, pos):
    o = np.argsort(-np.asarray(skor), kind="mergesort")
    y = np.asarray(pos)[o]
    tp = np.concatenate([[0], np.cumsum(y)]) / max(y.sum(), 1)
    fp = np.concatenate([[0], np.cumsum(~y)]) / max((~y).sum(), 1)
    return fp, tp


def g_roc(H, out):
    fig, axs = plt.subplots(3, 3, figsize=(8.6, 8.4), sharex=True, sharey=True)
    for i, s in enumerate(SET):
        u = H[s]["tambahan"]["urutan"]
        auc = H[s]["tambahan"]["auc_ovr"]
        for j, k in enumerate(KELAS):
            ax = axs[i, j]
            pos = np.array([e["label"] == k for e in u])
            for m, kunci in (("B1", "b1"), ("GB", "p")):
                fp, tp = _roc([e[kunci][j] for e in u], pos)
                ax.plot(fp, tp, color=W_MODEL[m], lw=1.8 if m == "GB" else 1.2,
                        label=f"{NAMA_MODEL[m].split(' (')[0]} AUC {koma(auc[m][k])}")
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
            ax.legend(loc="lower right", fontsize=7.5)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(f"{k} vs lainnya")
            if j == 0:
                ax.set_ylabel(f"{NAMA_SET[s]}\nTPR")
            if i == 2:
                ax.set_xlabel("FPR")
    fig.text(0.01, -0.01, "B0 memberi peluang yang sama untuk semua event, jadi AUC-nya 0,5 "
             "(sama dengan garis putus).", fontsize=8, color=INK2)
    simpan(fig, "g14_roc_per_kelas.png", out, "Kurva ROC satu-lawan-lainnya (model A dan B1)")


def g_pr_auc(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, s in zip(axs, SET):
        pk = H[s]["rq1"]["model"]["GB"]["klasifikasi"]["per_kelas"]
        grup(ax, list(KELAS), {"pr": [pk[k]["pr_auc"] for k in KELAS],
                               "prev": [pk[k]["prevalensi"] for k in KELAS]},
             {"pr": BIRU, "prev": ABU2}, {"pr": "PR-AUC model A", "prev": "prevalensi (= PR-AUC acak)"},
             d=2)
        ax.set_title(NAMA_SET[s])
        ax.set_ylim(0, 0.85)
        ax.tick_params(axis="x", labelsize=8)
    axs[0].legend(loc="upper left", fontsize=7.5)
    simpan(fig, "g15_pr_auc.png", out, "PR-AUC per kelas dibanding prevalensi")


def g_auc_arah(H, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    grup(ax, [NAMA_SET[s] for s in SET],
         {m: [H[s]["tambahan"]["auc_arah"][m] for s in SET] for m in ("GB", "B1")}, W_MODEL, NAMA_MODEL)
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.text(2.45, 0.505, "acak", fontsize=8, color=INK2, ha="right")
    ax.set_ylim(0.4, 0.65)
    ax.set_ylabel("AUC arah")
    ax.legend(loc="upper right", fontsize=8)
    fig.text(0.01, -0.03, "Hanya event Reversal/Continuation; skor = p_rev / (p_rev + p_cont).",
             fontsize=8, color=INK2)
    simpan(fig, "g16_auc_arah.png", out, "AUC arah: membedakan Reversal dari Continuation")


# ---------------------------------------------------------------- RQ2 / keputusan
def _strat_spread(H, s, S):
    q = H[s]["rq2"]["model"]["GB"]
    b = next(x for x in q["per_spread"] if x["spread"] == S)
    st = dict(b["strategi"])
    st["S2"] = next(x for x in H[s]["tambahan"]["S2"]["per_spread"] if x["spread"] == S)
    return st, b["selisih"]


def g_cakupan(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    W = {"n_rev": BIRU, "n_cont": ORANYE, "n_abstain": ABU2}
    for ax, s in zip(axs, SET):
        kd = H[s]["rq2"]["model"]["GB"]["kurva_delta"]
        x = np.arange(len(kd))
        bawah = np.zeros(len(kd))
        for k, nm in (("n_rev", "Reversal"), ("n_cont", "Continuation"), ("n_abstain", "Abstain")):
            v = np.array([d["per_spread"][0][k] / d["per_spread"][0]["n"] for d in kd])
            ax.bar(x, v, 0.6, bottom=bawah, color=W[k], edgecolor=SURF, linewidth=1.5,
                   label=nm if s == "oof" else None)
            bawah += v
        for xi, d in zip(x, kd):
            ax.text(xi, 1.01, f"cakupan\n{koma(d['per_spread'][0]['cakupan'] * 100, 0)}%", ha="center",
                    fontsize=7, color=INK2)
        ax.set_xticks(x, [f"δ = {koma(d['delta'], 1)}" for d in kd])
        ax.set_ylim(0, 1.14)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(axis="x", visible=False)
        ax.set_title(NAMA_SET[s], pad=18)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.1), ncol=3)
    simpan(fig, "g17_komposisi_aksi_per_delta.png", out, "Komposisi aksi aturan keputusan per δ")


def g_ketepatan(H, out):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x0 = np.arange(3)
    for i, (aksi, warna, impas) in enumerate((("Reversal", BIRU, 1 / 3), ("Continuation", ORANYE, 2 / 3))):
        vals, ns = [], []
        for s in SET:
            tr = [e for e in H[s]["tambahan"]["urutan"] if e["rek"] == aksi]
            ns.append(len(tr))
            vals.append(sum(e["label"] == aksi for e in tr) / len(tr) if tr else np.nan)
        xs = x0 - 0.2 + 0.4 * i
        ax.bar(xs, vals, 0.36, color=warna, edgecolor=SURF, label=f"transaksi {aksi}")
        for x, v, n in zip(xs, vals, ns):
            ax.text(x, v - 0.015, f"{koma(v * 100, 1)}%\nn={n}", ha="center", va="top", fontsize=7.5,
                    color="white")
        ax.hlines([impas] * len(xs), xs - 0.18, xs + 0.18, colors=INK, lw=1.6, ls=(0, (2, 1.5)))
    ax.text(2.45, 1 / 3, "impas\nReversal\n33,3%", fontsize=7, va="center", color=INK2)
    ax.text(2.45, 2 / 3, "impas\nCont\n66,7%", fontsize=7, va="center", color=INK2)
    ax.set_xticks(x0, [NAMA_SET[s] for s in SET])
    ax.set_xlim(-0.6, 2.75)
    ax.set_ylim(0, 0.9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, -0.03, "Tepat = label aktual sama dengan aksi. Garis putus pendek = ketepatan "
             "impas tanpa biaya (abaikan Netral).", fontsize=8, color=INK2)
    simpan(fig, "g18_ketepatan_transaksi.png", out, "Ketepatan transaksi aturan keputusan (δ = 0,1)")


def g_r_spread(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    spreads = [b["spread"] for b in H["uji"]["rq2"]["model"]["GB"]["per_spread"]]
    for ax, s in zip(axs, SET):
        for k in ("SM", "S0", "S1", "S2"):
            v = [_strat_spread(H, s, S)[0][k]["r_per_event"] for S in spreads]
            ax.plot(spreads, v, marker="o", ms=4, lw=2 if k == "SM" else 1.4, color=W_STRAT[k],
                    label=NAMA_STRAT[k])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(NAMA_SET[s])
        ax.set_xlabel("spread (USD)")
    axs[0].set_ylabel("R bersih per event")
    axs[0].legend(loc="lower left", fontsize=7.5)
    simpan(fig, "g19_r_per_event_spread.png", out, "R bersih per event menurut spread")


def g_selisih_r(H, out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    spreads = [b["spread"] for b in H["uji"]["rq2"]["model"]["GB"]["per_spread"]]
    for ax, s in zip(axs, SET):
        for i, (k, warna) in enumerate((("SM-S0", ORANYE), ("SM-S1", AQUA))):
            for j, S in enumerate(spreads):
                v = _strat_spread(H, s, S)[1][k]
                y = j + (i - 0.5) * 0.32
                ax.plot([v["ik_bawah"], v["ik_atas"]], [y, y], color=warna, lw=2)
                ax.plot(v["rerata"], y, "o", color=warna, ms=5, mec=SURF,
                        label=k.replace("-", " − ") if j == 0 else None)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(spreads)), [f"spread {koma(S, 2)}" for S in spreads])
        ax.invert_yaxis()
        ax.set_title(NAMA_SET[s])
        ax.set_xlabel("ΔR bersih per event")
        ax.grid(axis="y", visible=False)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    fig.text(0.01, -0.17, "Titik = rerata selisih, garis = IK 95% bootstrap klaster mingguan. "
             "Di kanan 0 = SM lebih baik.", fontsize=8, color=INK2)
    simpan(fig, "g20_selisih_r_ik.png", out, "Selisih R bersih SM terhadap S0 dan S1")


def g_kumulatif(H, out):
    import datetime as dt
    fig, axs = plt.subplots(3, 1, figsize=(8.4, 8.4))
    for ax, s in zip(axs, SET):
        u = H[s]["tambahan"]["urutan"]
        tgl = [dt.date.fromisoformat(e["session_date"]) for e in u]
        rk = H[s]["rq2"]["model"]["GB"]["r_kumulatif"]["0"]
        rk = {**rk, "S2": H[s]["tambahan"]["S2"]["r_kumulatif"]["0"]}
        akhir = []
        for k in ("S0", "S1", "S2", "SM"):
            y = rk[k]
            ax.plot(tgl, y, color=W_STRAT[k], lw=2 if k == "SM" else 1.3, label=NAMA_STRAT[k])
            akhir.append([y[-1], y[-1], k])
        rentang = max(max(v) for v in rk.values()) - min(min(v) for v in rk.values())
        akhir.sort()
        for i in range(1, len(akhir)):
            akhir[i][1] = max(akhir[i][1], akhir[i - 1][1] + 0.07 * rentang)
        for v, pos, k in akhir:
            ax.text(tgl[-1], pos, f"  {koma(v, 1)} {k}", va="center", fontsize=7.5, color=W_STRAT[k])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(NAMA_SET[s], loc="left")
        ax.set_ylabel("R kumulatif")
    axs[0].legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.tight_layout(h_pad=1.5)
    simpan(fig, "g21_r_kumulatif.png", out, "R kumulatif tanpa biaya (spread 0)")


def g_drawdown(H, out):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    grup(ax, [NAMA_SET[s] for s in SET],
         {k: [_strat_spread(H, s, 0.0)[0][k]["maks_drawdown"] for s in SET] for k in W_STRAT},
         W_STRAT, NAMA_STRAT, d=1)
    ax.set_ylabel("Maks. drawdown (R)")
    ax.set_ylim(0, 82)
    ax.legend(ncol=2, loc="upper left", fontsize=7.5)
    simpan(fig, "g22_maks_drawdown.png", out, "Maksimum drawdown (spread 0)")


def g_impas(H, out):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x0 = np.arange(3)
    for i, k in enumerate(("SM", "S0", "S1")):
        xs = x0 - 0.3 + 0.3 * i
        for x, s in zip(xs, SET):
            v = H[s]["rq2"]["model"]["GB"]["impas"][k]
            if v["S_impas"] is None:
                ax.bar(x, 0.03, 0.27, color=GRID, edgecolor=W_STRAT[k], hatch="///", lw=0.8)
                ax.text(x, 0.05, "rugi\nsejak\nspread 0", ha="center", fontsize=6.5, color=INK2)
            else:
                ax.bar(x, v["S_impas"], 0.27, color=W_STRAT[k], edgecolor=SURF)
                ax.text(x, v["S_impas"] + 0.02, koma(v["S_impas"], 2), ha="center", fontsize=7.5,
                        color=INK2)
        ax.bar([0], [0], color=W_STRAT[k], label=NAMA_STRAT[k])
    ax.set_xticks(x0, [NAMA_SET[s] for s in SET])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("spread impas (USD)")
    ax.legend(loc="upper left", fontsize=7.5)
    simpan(fig, "g23_spread_impas.png", out, "Spread impas: biaya yang masih bisa ditanggung")


def g_kurva_delta(H, out):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.3))
    mk = {"oof": "o", "calib": "s", "uji": "^"}
    ws = {"oof": ABU1, "calib": AQUA, "uji": BIRU}
    for s in SET:
        kd = H[s]["rq2"]["model"]["GB"]["kurva_delta"]
        d = [x["delta"] for x in kd]
        axs[0].plot(d, [x["per_spread"][0]["r_per_transaksi"] for x in kd], marker=mk[s], color=ws[s],
                    label=NAMA_SET[s])
        axs[1].plot(d, [x["per_spread"][0]["r_per_event"] for x in kd], marker=mk[s], color=ws[s])
    for ax, t in zip(axs, ("R per transaksi", "R per event")):
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlabel("ambang δ")
        ax.set_title(t + " (spread 0)")
        ax.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0,1", "0,2", "0,3"])
    axs[0].legend(fontsize=7.5)
    simpan(fig, "g24_kurva_delta.png", out, "Sensitivitas aturan keputusan terhadap δ")


def g_sm_tahun(H, out):
    baris = [(g, v) for s in SET for g, v in H[s]["tambahan"]["per_kelompok"].items()]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    x = np.arange(len(baris))
    r = [v["SM"]["sum_R"] for _, v in baris]
    axs[0].bar(x, r, 0.6, color=[BIRU if v >= 0 else ORANYE for v in r], edgecolor=SURF)
    for xi, v in zip(x, r):
        axs[0].text(xi, v + (0.6 if v >= 0 else -0.6), koma(v, 1), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
    axs[0].axhline(0, color=INK2, lw=1)
    axs[0].set_title("ΣR SM (spread 0)")
    tp = [v["SM"]["benar"] / v["SM"]["n_transaksi"] for _, v in baris]
    axs[1].bar(x, tp, 0.6, color=BIRU, edgecolor=SURF)
    for xi, v, (_, b) in zip(x, tp, baris):
        axs[1].text(xi, v + 0.01, f"{koma(v * 100, 0)}%\nn={b['SM']['n_transaksi']}", ha="center",
                    fontsize=7, color=INK2)
    axs[1].set_ylim(0, 0.6)
    axs[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axs[1].set_title("Ketepatan transaksi SM")
    for ax in axs:
        ax.set_xticks(x, [g for g, _ in baris])
        ax.grid(axis="x", visible=False)
        for b in (4.5, 5.5):
            ax.axvline(b, color=MUTED, lw=0.8, ls="--")
    simpan(fig, "g25_sm_per_tahun.png", out, "Aturan keputusan per tahun (δ = 0,1)")


def g_sensitivitas_m(H, out):
    fig, axs = plt.subplots(2, 3, figsize=(10.4, 6.2), sharex=True)
    for j, s in enumerate(SET):
        t = H[s]["tambahan"]
        sm = t["sensitivitas_m"]
        m = [x["m_rev"] for x in sm]
        ax = axs[0, j]
        ax.plot(m, [x["sum_R"]["0"] for x in sm], marker="o", ms=4, color=BIRU, lw=2,
                label="SM, spread 0")
        ax.plot(m, [x["sum_R"]["0.25"] for x in sm], marker="o", ms=3, color=BIRU, lw=1.2, ls="--",
                label="SM, spread 0,25")
        s2 = t["S2"]["per_spread"][0]["total_r"]
        ax.axhline(s2, color=KUNING, lw=1.4, label="S2 selalu continuation, spread 0")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0.563, color=INK2, lw=1, ls=":")
        ax.text(0.575, 0.02, "dipakai\n0,563", transform=ax.get_xaxis_transform(), fontsize=7,
                color=INK2)
        nm = t["netral_R_rev"]["rerata"]
        ax.plot([nm], [ax.get_ylim()[1]], marker="v", ms=8, color=AQUA, clip_on=False, zorder=5,
                label="rerata R Netral di set ini")
        ax.set_title(NAMA_SET[s])
        if j == 0:
            ax.set_ylabel("ΣR")
        ax = axs[1, j]
        ax.plot(m, [x["n_rev"] for x in sm], marker="o", ms=4, color=BIRU, label="transaksi Reversal")
        ax.plot(m, [x["n_cont"] for x in sm], marker="o", ms=4, color=ORANYE,
                label="transaksi Continuation")
        ax.axvline(0.563, color=INK2, lw=1, ls=":")
        ax.set_xlabel("m_rev")
        if j == 0:
            ax.set_ylabel("jumlah transaksi")
    axs[0, 0].legend(loc="upper center", bbox_to_anchor=(1.75, -1.42), ncol=4, fontsize=7.5)
    axs[1, 0].legend(loc="upper center", bbox_to_anchor=(1.75, -0.35), ncol=2, fontsize=7.5)
    fig.text(0.01, -0.1, "PASCA-HOC. m_cont = −m_rev/2. Peluang model tidak berubah; hanya E dan "
             "aturan keputusan (δ = 0,1) yang dihitung ulang.", fontsize=8, color=INK2)
    simpan(fig, "g26_sensitivitas_m_rev.png", out, "Sensitivitas aturan keputusan terhadap m_rev")


def main(runs_dir, out):
    src = Path(runs_dir) / "tesis" / "model" / "eksplorasi_fvg" / "evaluasi_model_a" / "metrik_model_a.json"
    H = json.loads(src.read_text(encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (g_kelas, g_logloss, g_logloss_tahun, g_selisih_ll, g_brier, g_reliabilitas, g_ece,
              g_sebaran, g_level, g_tau, g_konfusi, g_akurasi, g_per_kelas, g_roc, g_pr_auc,
              g_auc_arah, g_cakupan, g_ketepatan, g_r_spread, g_selisih_r, g_kumulatif, g_drawdown,
              g_impas, g_kurva_delta, g_sm_tahun, g_sensitivitas_m):
        f(H, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
