"""Gambar laporan evaluasi data uji, satu set per model (GB dan LSTM).

Pemakaian (dari akar repo, dengan Python yang punya matplotlib, mis. `.venv` repo):

    .venv/bin/python docs/materi/alat/gambar_evaluasi.py

Menulis PNG ke `runs/<config>/materi/evaluasi_uji/{gb,lstm}/`. Sumber yang dibaca:
    eksekusi_uji/evaluasi/evaluasi_uji_rekonsiliasi.json   semua metrik data uji
    eksekusi_uji/beku/prediksi_uji_beku.csv                peluang dan tanggal (hanya kurva ROC
                                                            dan sumbu waktu)
    model/perbandingan/output/perbandingan_rekonsiliasi.json   angka walk-forward dan 2024

Data uji tidak dibuka dan prediksi tidak dihitung ulang: berkas beku hanya dibaca. Skrip berhenti
sebelum menulis apa pun bila angka yang digambar berbeda dari rekonsiliasi.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model.gradient_boosting.gambar import gaya  # noqa: E402

KELAS = ("Reversal", "Continuation", "Netral")
KOLOM_P = {"Reversal": "p_rev", "Continuation": "p_cont", "Netral": "p_net"}
FOLDER = {"GB": "gb", "LSTM": "lstm"}
NAMA_MODEL = {"GB": "Gradient Boosting", "LSTM": "LSTM"}
WARNA_PERIODE = {"wf": gaya.TEKS_2, "2024": gaya.KATEGORI[2], "uji": gaya.KATEGORI[0]}
CATATAN = "Data uji 2025–2026 (341 event, 83 minggu), dievaluasi satu kali dengan model yang sudah dibekukan."
NAMA_FITUR = {
    "f01_jenis_level": "jenis level", "f02_rentang_hari_sebelumnya": "rentang hari sebelumnya",
    "f03_jarak_level_open_sesi": "jarak level ke harga buka sesi", "f04_sesi": "sesi pasar",
    "f05_hari": "hari", "f06_rezim_volatilitas": "rezim volatilitas",
    "f07_momentum_pendekatan": "momentum pendekatan", "f08_waktu_sejak_open_sesi": "waktu sejak sesi dibuka",
    "f09_posisi_close": "posisi tutup terhadap level", "f10_penetrasi": "penetrasi",
    "f11_jarak_ema50": "jarak ke EMA50", "f12_return_minggu": "return minggu berjalan",
    "f13_wick_penolakan": "rasio wick penolakan", "f14_cmf21_d": "Chaikin Money Flow 21",
    "f15_pe48": "permutation entropy 48",
}


class TidakCocok(SystemExit):
    pass


def cek(nama, a, b, tol=1e-9):
    if abs(a - b) > tol * max(1.0, abs(b)):
        raise TidakCocok(f"{nama}: digambar {a!r}, rekonsiliasi {b!r}")


def muat(runs):
    ev = json.loads((runs / "eksekusi_uji/evaluasi/evaluasi_uji_rekonsiliasi.json").read_text())
    with open(runs / "eksekusi_uji/beku/prediksi_uji_beku.csv", newline="") as f:
        pred = {r["event_id"]: r for r in csv.DictReader(f)}
    pb = json.loads((runs / "model/perbandingan/output/perbandingan_rekonsiliasi.json").read_text())
    h = ev["hasil"]
    if len(pred) != h["n"] or len(h["urutan_event"]) != h["n"]:
        raise TidakCocok("jumlah event berkas beku tidak sama dengan rekonsiliasi")
    return {"h": h, "ringkasan": ev["ringkasan_eksekusi"], "pred": pred, "pb": pb}


def _label_titik(ax, x, y, teks, warna, dy=7):
    ax.annotate(teks, (x, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8,
                color=warna)


def jejak_logloss(D, M, plt, path):
    pb, h = D["pb"], D["h"]
    tahun = [t["tahun"] for t in pb["oof"]["per_tahun"]]
    x_wf = list(range(len(tahun)))
    x24, xu = len(tahun) + 0.8, len(tahun) + 2.1
    seri = {
        M: ([t[M]["log_loss"] for t in pb["oof"]["per_tahun"]], pb["calib"]["sesudah_tau"][M]["log_loss"],
            h["rq1"]["model"][M]["log_loss"]),
        "B0": ([t["B0"]["log_loss"] for t in pb["oof"]["per_tahun"]], pb["calib"]["sesudah_tau"]["B0"]["log_loss"],
               h["rq1"]["pembanding"]["B0"]["log_loss"]),
        "B1": ([t["B1"]["log_loss"] for t in pb["oof"]["per_tahun"]], pb["calib"]["sesudah_tau"]["B1"]["log_loss"],
               h["rq1"]["pembanding"]["B1"]["log_loss"]),
    }
    warna = {M: gaya.KATEGORI[0], "B0": gaya.KATEGORI[1], "B1": gaya.KATEGORI[2]}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for k, (wf, v24, vu) in seri.items():
        nama = NAMA_MODEL.get(k, k)
        ax.plot(x_wf, wf, color=warna[k], marker="o", markersize=5, label=nama,
                linestyle="-" if k == M else (0, (4, 2)))
        ax.plot([x24], [v24], color=warna[k], marker="o", markersize=6)
        ax.plot([xu], [vu], color=warna[k], marker="D" if k == M else "o", markersize=7)
    _label_titik(ax, x24, seri[M][1], gaya.angka(seri[M][1], 4), warna[M], dy=-14)
    ax.annotate(gaya.angka(seri[M][2], 4), (xu, seri[M][2]), textcoords="offset points", xytext=(-10, 0),
                ha="right", va="center", fontsize=8, color=warna[M], fontweight="bold")
    for x, v in ((xu, seri["B0"][2]), (xu, seri["B1"][2])):
        ax.annotate(gaya.angka(v, 4), (x, v), textcoords="offset points", xytext=(10, 0), va="center",
                    fontsize=8, color=gaya.TEKS_2)
    for garis in (len(tahun) - 0.1, len(tahun) + 1.45):
        ax.axvline(garis, color=gaya.GRID, linewidth=1.2)
    ax.set_xticks([*x_wf, x24, xu], [*(str(t) for t in tahun), "2024", "2025–2026"])
    atas = max(max(v[0]) for v in seri.values()) + 0.012
    for x, teks in ((sum(x_wf) / len(x_wf), "walk-forward (di luar sampel)"), (x24, "kalibrasi"),
                    (xu, "data uji")):
        ax.text(x, atas, teks, ha="center", fontsize=8.5, color=gaya.TEKS_2)
    ax.set_xlim(-0.5, xu + 0.9)
    ax.set_ylim(min(min(v[0]) for v in seri.values()) - 0.02, atas + 0.012)
    ax.set_ylabel("Log loss (makin kecil makin baik)")
    ax.grid(axis="x", visible=False)
    gaya.format_sumbu(ax, 2)
    ax.legend(loc="lower left", ncols=3)
    gaya.bingkai(fig, f"Log loss {NAMA_MODEL[M]} dan pembanding dari pengembangan sampai data uji",
                 "Walk-forward 2019–2023 tanpa kalibrasi; 2024 dan data uji sesudah kalibrasi τ.",
                 catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def selisih_ik95(D, M, plt, path):
    pb, h = D["pb"], D["h"]
    baris = []
    for B in ("B0", "B1"):
        s = pb["oof"]["selisih"][f"{M}−{B}"]
        baris.append(("wf", f"Walk-forward 2019–2023 · vs {B}", s["rerata"], s["ik_bawah"], s["ik_atas"]))
    s = pb["calib"]["selisih"][f"{M}−B0"]
    baris.append(("2024", "Kalibrasi 2024 · vs B0", s["rerata"], s["ik_bawah"], s["ik_atas"]))
    for B in ("B0", "B1"):
        s = h["rq1"]["model"][M]["selisih"][B]
        baris.append(("uji", f"Data uji 2025–2026 · vs {B}", s["rerata"], s["ik_bawah"], s["ik_atas"]))
    fig, ax = plt.subplots(figsize=(11, 4.3))
    y = list(range(len(baris)))[::-1]
    for yi, (periode, nama, m, lo, hi) in zip(y, baris):
        w = WARNA_PERIODE[periode]
        ax.plot([lo, hi], [yi, yi], color=w, linewidth=2.4, solid_capstyle="butt")
        ax.plot([m], [yi], "o", color=w, markersize=7)
        ax.text(hi + 0.003, yi, f"{gaya.angka(m, 4)}  [{gaya.angka(lo, 4)}; {gaya.angka(hi, 4)}]",
                va="center", fontsize=8.5, color=gaya.TEKS)
    ax.axvline(0, color=gaya.TEKS, linewidth=1)
    ax.set_yticks(y, [b[1] for b in baris])
    lo_min = min(b[3] for b in baris)
    ax.set_xlim(lo_min - 0.01, max(b[4] for b in baris) + 0.055)
    ax.text(lo_min - 0.008, len(baris) - 0.35, "← model lebih baik", fontsize=8.5, color=gaya.TEKS_2)
    ax.set_xlabel("Selisih log loss per event, model − pembanding (interval kepercayaan 95%)")
    ax.grid(axis="y", visible=False)
    gaya.format_sumbu(ax, 2, sumbu="x")
    gaya.bingkai(fig, f"Selisih log loss {NAMA_MODEL[M]} terhadap pembanding",
                 "Interval dari bootstrap klaster mingguan 2.000 ulangan. Interval yang memuat 0 berarti "
                 "perbedaannya tidak dapat disimpulkan. Selisih 2024 terhadap B1 tidak dihitung.",
                 catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def _panel_reliabilitas(ax, rel, judul):
    ax.plot([0, 1], [0, 1], color=gaya.GRID, linewidth=1.2, zorder=1)
    for k in KELAS:
        titik = [(b["p_rerata"], b["frek"], b["n"]) for b in rel[k] if b["n"]]
        ax.plot([t[0] for t in titik], [t[1] for t in titik], color=gaya.KELAS_WARNA[k], linewidth=1.4,
                zorder=2, label=k)
        ax.scatter([t[0] for t in titik], [t[1] for t in titik], s=[12 + 1.4 * t[2] for t in titik],
                   color=gaya.KELAS_WARNA[k], zorder=3, edgecolors=gaya.SURFACE, linewidths=0.6)
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 1)
    ax.set_title(judul)
    ax.set_xlabel("Peluang rata-rata per kelompok")
    gaya.format_sumbu(ax, 1)
    gaya.format_sumbu(ax, 1, sumbu="x")


def reliabilitas(D, M, plt, path):
    pb, h = D["pb"], D["h"]
    tau = {"GB": "1,0100", "LSTM": "1,2375"}[M]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    _panel_reliabilitas(axes[0], pb["calib"]["sesudah_tau"][M]["reliabilitas"],
                        f"Kalibrasi 2024 (n = 227), sesudah τ = {tau}")
    _panel_reliabilitas(axes[1], h["rq1"]["model"][M]["reliabilitas"], f"Data uji (n = {h['n']})")
    axes[0].set_ylabel("Frekuensi teramati")
    axes[1].legend(loc="upper left")
    gaya.bingkai(fig, f"Diagram reliabilitas {NAMA_MODEL[M]}: 2024 dibandingkan dengan data uji",
                 "Satu-lawan-semua, 10 kelompok selebar 0,1. Garis diagonal = kalibrasi sempurna; titik "
                 "makin besar = makin banyak event.", catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def konfusi(D, M, plt, path):
    k = D["h"]["rq1"]["model"][M]["klasifikasi"]
    mat = [[k["konfusi"][a][p] for p in KELAS] for a in KELAS]
    if sum(map(sum, mat)) != D["h"]["n"]:
        raise TidakCocok("matriks konfusi tidak berjumlah 341")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    from matplotlib.colors import LinearSegmentedColormap
    peta = LinearSegmentedColormap.from_list("biru", [gaya.SURFACE, *gaya.SEKUENSIAL_BIRU])
    baris_tot = [sum(r) for r in mat]
    porsi = [[v / t for v in r] for r, t in zip(mat, baris_tot)]
    ax.imshow(porsi, cmap=peta, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i][j]}\n{gaya.persen(porsi[i][j], 0)}", ha="center", va="center",
                    fontsize=10, color=gaya.SURFACE if porsi[i][j] > 0.55 else gaya.TEKS)
    ax.set_xticks(range(3), KELAS)
    ax.set_yticks(range(3), [f"{c}\n(n = {t})" for c, t in zip(KELAS, baris_tot)])
    ax.set_xlabel("Kelas yang diprediksi (peluang tertinggi)")
    ax.set_ylabel("Kelas sebenarnya")
    ax.grid(False)
    ax.set_title("Matriks konfusi; persen per baris")
    aktual = baris_tot
    tebak = [sum(mat[i][j] for i in range(3)) for j in range(3)]
    x = range(3)
    ax2.bar([i - 0.2 for i in x], aktual, width=0.38, color=gaya.GRID, label="Sebenarnya")
    ax2.bar([i + 0.2 for i in x], tebak, width=0.38, color=gaya.KATEGORI[0], label="Diprediksi")
    for i in x:
        ax2.text(i - 0.2, aktual[i] + 4, str(aktual[i]), ha="center", fontsize=8.5, color=gaya.TEKS_2)
        ax2.text(i + 0.2, tebak[i] + 4, str(tebak[i]), ha="center", fontsize=8.5, color=gaya.TEKS)
    ax2.set_xticks(list(x), KELAS)
    ax2.set_ylabel("Jumlah event")
    ax2.set_ylim(0, max(tebak + aktual) * 1.15)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right")
    ax2.set_title("Jumlah per kelas")
    gaya.bingkai(fig, f"Prediksi kelas {NAMA_MODEL[M]} pada data uji",
                 f"Akurasi {gaya.persen(k['akurasi'])}, F1 makro {gaya.angka(k['macro_f1'], 3)}. "
                 "Metrik pendukung; putusan tidak bergantung padanya.", catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def _roc(skor, positif):
    pasangan = sorted(zip(skor, positif), key=lambda t: -t[0])
    P = sum(positif)
    N = len(positif) - P
    tp = fp = 0
    titik, auc, i = [(0.0, 0.0)], 0.0, 0
    while i < len(pasangan):
        j = i
        while j < len(pasangan) and pasangan[j][0] == pasangan[i][0]:
            j += 1
        dtp = sum(p for _, p in pasangan[i:j])
        dfp = (j - i) - dtp
        tp_baru, fp_baru = tp + dtp, fp + dfp        # trapesium: nilai seri dihitung setengah
        auc += (fp_baru - fp) / N * (tp + tp_baru) / (2 * P)
        tp, fp = tp_baru, fp_baru
        titik.append((fp / N, tp / P))
        i = j
    return titik, auc


def roc(D, M, plt, path):
    pref = M.lower()
    baris = [D["pred"][e] for e in D["h"]["urutan_event"]]
    per = D["h"]["rq1"]["model"][M]["klasifikasi"]["per_kelas"]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.plot([0, 1], [0, 1], color=gaya.GRID, linewidth=1.2, label="Tebakan acak (AUC 0,5)")
    for k in KELAS:
        titik, auc = _roc([float(r[f"{pref}_{KOLOM_P[k]}"]) for r in baris], [r["label"] == k for r in baris])
        cek(f"ROC-AUC {M} {k}", auc, per[k]["roc_auc"])
        ax.plot([t[0] for t in titik], [t[1] for t in titik], color=gaya.KELAS_WARNA[k], linewidth=2,
                label=f"{k}: AUC {gaya.angka(auc, 3)}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("Proporsi positif palsu")
    ax.set_ylabel("Proporsi positif benar")
    gaya.format_sumbu(ax, 1)
    gaya.format_sumbu(ax, 1, sumbu="x")
    ax.legend(loc="lower right")
    gaya.bingkai(fig, f"Kurva ROC {NAMA_MODEL[M]} per kelas pada data uji",
                 "Satu-lawan-semua dari peluang model. Makin jauh di atas diagonal, makin baik model "
                 "mengurutkan event.", catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def r_kumulatif(D, M, plt, path):
    from datetime import date
    h = D["h"]
    tanggal = [date.fromisoformat(D["pred"][e]["session_date"]) for e in h["urutan_event"]]
    per_spread = {f"{p['spread']:g}": p for p in h["rq2"]["model"][M]["per_spread"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    nama = {"SM": f"SM (seleksi {NAMA_MODEL[M]})", "S0": "S0 (semua reversal)", "S1": "S1 (wick ≥ 2/3)"}
    for ax, S in zip(axes, ("0", "0.25")):
        for k in ("S0", "S1", "SM"):
            kurva = h["rq2"]["model"][M]["r_kumulatif"][S][k]
            cek(f"R kumulatif {M} {k} S={S}", kurva[-1], per_spread[S]["strategi"][k]["total_r"], 1e-6)
            ax.plot(tanggal, kurva, color=gaya.STRATEGI_WARNA[k], linewidth=2.2 if k == "SM" else 1.6,
                    label=nama[k])
            ax.annotate(f"{gaya.angka(kurva[-1], 1)}R", (tanggal[-1], kurva[-1]), textcoords="offset points",
                        xytext=(4, 0), va="center", fontsize=8, color=gaya.STRATEGI_WARNA[k])
        ax.axhline(0, color=gaya.TEKS_2, linewidth=0.8)
        ax.set_title(f"Spread {S.replace('.', ',')} USD/oz")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    axes[0].set_ylabel("R bersih kumulatif")
    axes[0].legend(loc="lower left")
    gaya.bingkai(fig, f"R bersih kumulatif SM {NAMA_MODEL[M]}, S0, dan S1 pada data uji",
                 "δ = 0,1R; abstain dihitung 0R. Sumbu datar: bulan/tahun.", catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def selisih_r_spread(D, M, plt, path):
    ps = D["h"]["rq2"]["model"][M]["per_spread"]
    x = [p["spread"] for p in ps]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for kunci, warna, nama in (("SM-S0", gaya.STRATEGI_WARNA["S0"], "SM − S0"),
                               ("SM-S1", gaya.STRATEGI_WARNA["S1"], "SM − S1")):
        m = [p["selisih"][kunci]["rerata"] for p in ps]
        lo = [p["selisih"][kunci]["ik_bawah"] for p in ps]
        hi = [p["selisih"][kunci]["ik_atas"] for p in ps]
        ax.fill_between(x, lo, hi, color=warna, alpha=0.18, linewidth=0)
        ax.plot(x, m, color=warna, marker="o", markersize=5, linewidth=2, label=nama)
        ax.annotate(f"{nama}: {gaya.angka(m[0], 3)} [{gaya.angka(lo[0], 3)}; {gaya.angka(hi[0], 3)}]",
                    (x[0], m[0]), textcoords="offset points", xytext=(8, 10 if m[0] > 0 else -14),
                    fontsize=8.5, color=warna)
    ax.axhline(0, color=gaya.TEKS, linewidth=1)
    ax.set_xticks(x, [gaya.angka(v, 2) for v in x])
    ax.set_xlabel("Spread (USD per ons)")
    ax.set_ylabel("Selisih R bersih per event")
    gaya.format_sumbu(ax, 2)
    gaya.bingkai(fig, f"Selisih R bersih per event: SM {NAMA_MODEL[M]} dibandingkan dengan S0 dan S1",
                 "Garis = rata-rata; pita = interval kepercayaan 95%. Di atas 0 berarti SM lebih baik; pita "
                 "yang memotong 0 berarti tidak dapat disimpulkan.", catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def cakupan_kinerja(D, M, plt, path):
    r = D["h"]["rq2"]["model"][M]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for j, (S, warna) in enumerate(((0.0, gaya.KATEGORI[0]), (1.0, gaya.SEKUENSIAL_BIRU[5]))):
        idx = next(i for i, p in enumerate(r["kurva_delta"][0]["per_spread"]) if p["spread"] == S)
        xs = [k["per_spread"][idx]["cakupan"] for k in r["kurva_delta"]]
        ys = [k["per_spread"][idx]["r_per_event"] for k in r["kurva_delta"]]
        ax.plot(xs, ys, color=warna, marker="o", markersize=6, linewidth=2,
                label=f"SM, spread {gaya.angka(S, 2)}")
        if j == 0:
            for k, xv, yv in zip(r["kurva_delta"], xs, ys):
                ax.annotate(f"δ = {gaya.angka(k['delta'], 1)}", (xv, yv), textcoords="offset points",
                            xytext=(0, 9), ha="center", fontsize=8, color=gaya.TEKS_2)
    s0 = next(p for p in r["per_spread"] if p["spread"] == 0.0)["strategi"]
    for k, nama in (("S0", "S0 (semua reversal)"), ("S1", "S1 (wick ≥ 2/3)")):
        ax.plot([s0[k]["cakupan"]], [s0[k]["r_per_event"]], marker="s", markersize=8, linestyle="none",
                color=gaya.STRATEGI_WARNA[k], label=f"{nama}, spread 0")
    ax.axhline(0, color=gaya.TEKS, linewidth=1)
    ax.set_xlim(0, 1.05)
    from matplotlib.ticker import MultipleLocator
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xlabel("Cakupan (porsi event yang diberi rekomendasi)")
    ax.set_ylabel("R bersih per event")
    gaya.format_sumbu(ax, 2)
    gaya.format_sumbu(ax, 1, sumbu="x")
    ax.legend(loc="lower left")
    gaya.bingkai(fig, f"Cakupan dan hasil SM {NAMA_MODEL[M]} untuk berbagai ambang δ",
                 "Analisis utama memakai δ = 0,1R yang ditetapkan sebelum data uji dibuka; titik lain "
                 "hanya gambaran.", catatan=CATATAN)
    return gaya.simpan(fig, path, plt)


def shap_gb(D, M, plt, path):
    s = D["ringkasan"]["shap_dev"]["rerata_abs"]
    fitur = sorted(s["Reversal"], key=lambda c: sum(s[k][c] for k in KELAS))
    fig, ax = plt.subplots(figsize=(11, 5.0))
    kiri = [0.0] * len(fitur)
    for k in KELAS:
        nilai = [s[k][c] for c in fitur]
        ax.barh([NAMA_FITUR[c] for c in fitur], nilai, left=kiri, color=gaya.KELAS_WARNA[k], label=k,
                height=0.7)
        kiri = [a + b for a, b in zip(kiri, nilai)]
    for y, total in enumerate(kiri):
        ax.text(total + 0.004, y, gaya.angka(total, 3), va="center", fontsize=8, color=gaya.TEKS_2)
    ax.set_xlabel("Rata-rata |SHAP| (skor mentah), dijumlahkan atas tiga kelas")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    gaya.bingkai(fig, "Kontribusi fitur model Gradient Boosting (TreeSHAP)",
                 "Rata-rata besar kontribusi tiap fitur pada 1.841 event pengembangan, dipisah per kelas.",
                 catatan="SHAP mengukur kontribusi fitur terhadap skor model, bukan hubungan sebab-akibat.")
    return gaya.simpan(fig, path, plt)


DAFTAR = (("e1_jejak_logloss.png", jejak_logloss), ("e2_selisih_ik95.png", selisih_ik95),
          ("e3_reliabilitas.png", reliabilitas), ("e4_konfusi.png", konfusi), ("e5_roc.png", roc),
          ("e6_r_kumulatif.png", r_kumulatif), ("e7_selisih_r_spread.png", selisih_r_spread),
          ("e8_cakupan_kinerja.png", cakupan_kinerja))
KHUSUS = {"GB": (("e9_shap.png", shap_gb),), "LSTM": ()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(REPO / "runs" / "tesis"))
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = Path(args.runs)
    D = muat(runs)
    sementara = runs / "materi" / "evaluasi_uji" / ".sementara"
    tujuan = runs / "materi" / "evaluasi_uji"
    ditulis = []
    with plt.rc_context(gaya.RC):
        for M in ("GB", "LSTM"):
            for nama, fungsi in DAFTAR + KHUSUS[M]:
                ditulis.append((M, nama, fungsi(D, M, plt, sementara / FOLDER[M] / nama)))
    for M, nama, path in ditulis:
        akhir = tujuan / FOLDER[M] / nama
        akhir.parent.mkdir(parents=True, exist_ok=True)
        path.replace(akhir)
        print(akhir)
    for M in FOLDER.values():
        (sementara / M).rmdir()
    sementara.rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(main())
