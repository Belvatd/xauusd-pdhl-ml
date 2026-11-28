"""Gambar laporan evaluasi uji (PNG, matplotlib): R1-1, R2-1, R2-2, dan ringkasan SHAP.

Gaya mengikuti `model.gradient_boosting.gambar.gaya`. Semua angka berasal dari hasil `evaluasi`,
ringkasan eksekusi, dan konteks pengembangan; tidak ada perhitungan baru di sini. Byte PNG
bergantung pada versi matplotlib, jadi gambar tidak ikut di-hash atau dibekukan.
"""
from pdhl_data.common import CLASSES

from ..gradient_boosting.gambar import gaya
from .evaluasi import MODELS

NAMA = {"r1_1": "gambar_r1_1_reliabilitas.png", "r2_1": "gambar_r2_1_r_kumulatif.png",
        "r2_2": "gambar_r2_2_cakupan_kinerja.png", "shap": "gambar_s1_shap_gb.png"}
STRATEGI = ("SM", "S0", "S1")


def _impor_matplotlib():
    try:
        import matplotlib
    except ModuleNotFoundError:
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _panel_reliabilitas(ax, rel, judul):
    ax.plot([0, 1], [0, 1], color=gaya.GRID, linewidth=1, zorder=1)
    for k in CLASSES:
        titik = [(b["p_rerata"], b["frek"], b["n"]) for b in rel[k] if b["n"]]
        ax.plot([t[0] for t in titik], [t[1] for t in titik], color=gaya.KELAS_WARNA[k],
                marker="o", markersize=4, label=k)
        for x, y, n in titik:
            ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 5), ha="center",
                        fontsize=6, color=gaya.TEKS_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(judul)
    ax.set_xlabel("peluang rata-rata per bin")


def reliabilitas(h, konteks, plt, path, nama_data):
    kal = (konteks or {}).get("kalibrasi_2024", {})
    fig, axes = plt.subplots(len(MODELS), 3, figsize=(11, 3.6 * len(MODELS)), squeeze=False)
    for i, M in enumerate(MODELS):
        panel = [("2024 sebelum τ", kal.get(M, {}).get("sebelum", {}).get("reliabilitas")),
                 (f"2024 sesudah τ = {gaya.angka(kal[M]['tau'], 4)}" if M in kal else "2024 sesudah τ",
                  kal.get(M, {}).get("sesudah", {}).get("reliabilitas")),
                 (f"{nama_data.split(' (')[0]} (n = {h['n']})",
                  h["rq1"]["model"][M]["reliabilitas"])]
        for ax, (judul, rel) in zip(axes[i], panel):
            if rel is None:
                ax.set_axis_off()
                continue
            _panel_reliabilitas(ax, rel, f"{M}: {judul}")
        axes[i][0].set_ylabel("frekuensi teramati")
    axes[0][-1].legend(loc="upper left")          # panel kanan selalu ada
    gaya.bingkai(fig, "Gambar R1-1. Diagram reliabilitas",
                 "Satu-lawan-semua, 10 bin selebar 0,1; angka di titik = jumlah event per bin",
                 catatan="Garis diagonal = kalibrasi sempurna. Panel 2024 dari rekonsiliasi tahap "
                         "pemodelan; panel kanan dari berkas prediksi beku.")
    return gaya.simpan(fig, path, plt)


def r_kumulatif(h, plt, path, nama_data):
    spread = list(next(iter(h["rq2"]["model"].values()))["r_kumulatif"])
    fig, axes = plt.subplots(len(MODELS), len(spread), figsize=(5.5 * len(spread), 3.4 * len(MODELS)),
                             squeeze=False)
    for i, M in enumerate(MODELS):
        for ax, S in zip(axes[i], spread):
            for k in STRATEGI:
                kurva = h["rq2"]["model"][M]["r_kumulatif"][S][k]
                ax.plot(range(1, len(kurva) + 1), kurva, color=gaya.STRATEGI_WARNA[k],
                        label=f"SM {M}" if k == "SM" else k)
            ax.axhline(0, color=gaya.TEKS_2, linewidth=0.8)
            ax.set_title(f"{M}: spread {S.replace('.', ',')} USD/oz")
            ax.set_xlabel("event (urut waktu keputusan)")
            ax.legend(loc="best")
        axes[i][0].set_ylabel("R bersih kumulatif")
    gaya.bingkai(fig, f"Gambar R2-1. R kumulatif SM, S0, dan S1 pada {nama_data}",
                 f"δ = {gaya.angka(h['parameter']['delta'], 1)}R; abstain = 0R",
                 catatan="Deskriptif. Tidak ada klaim profitabilitas di luar periode ini.")
    return gaya.simpan(fig, path, plt)


def cakupan_kinerja(h, plt, path, nama_data):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.5 * len(MODELS), 3.8), squeeze=False)
    for ax, M in zip(axes[0], MODELS):
        kurva = h["rq2"]["model"][M]["kurva_delta"]
        for j, S in enumerate(h["parameter"]["spread_usd"]):
            warna = gaya.SEKUENSIAL_BIRU[min(j + 1, len(gaya.SEKUENSIAL_BIRU) - 1)]
            ax.plot([k["per_spread"][j]["cakupan"] for k in kurva],
                    [k["per_spread"][j]["r_per_event"] for k in kurva], color=warna, marker="o",
                    markersize=4, label=f"S = {gaya.angka(S, 2)}")
        for k in kurva:
            ax.annotate(f"δ={gaya.angka(k['delta'], 1)}",
                        (k["per_spread"][0]["cakupan"], k["per_spread"][0]["r_per_event"]),
                        textcoords="offset points", xytext=(4, 6), fontsize=7, color=gaya.TEKS_2)
        ax.axhline(0, color=gaya.TEKS_2, linewidth=0.8)
        ax.set_title(f"SM {M}")
        ax.set_xlabel("cakupan (proporsi event dengan rekomendasi arah)")
        ax.legend(loc="best", ncol=2)
    axes[0][0].set_ylabel("R bersih per event")
    gaya.bingkai(fig, f"Gambar R2-2. Kurva cakupan–kinerja δ pada {nama_data}",
                 "Setiap titik = satu δ ∈ {0; 0,1; 0,2; 0,3}R; setiap garis = satu spread",
                 catatan="Deskriptif; analisis utama memakai δ = 0,1R dan δ tidak dipilih dari data ini.")
    return gaya.simpan(fig, path, plt)


def shap_gb(ringkasan, plt, path):
    s = ringkasan.get("shap_dev")
    if not s:
        return None
    fitur = sorted(s["rerata_abs"][CLASSES[0]],
                   key=lambda c: sum(s["rerata_abs"][k][c] for k in CLASSES))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2))
    kiri = [0.0] * len(fitur)
    for k in CLASSES:
        nilai = [s["rerata_abs"][k][c] for c in fitur]
        ax1.barh(fitur, nilai, left=kiri, color=gaya.KELAS_WARNA[k], label=k, height=0.7)
        kiri = [a + b for a, b in zip(kiri, nilai)]
    ax1.set_title("Rata-rata |SHAP| per fitur dan kelas")
    ax1.set_xlabel("rata-rata |SHAP| (skor mentah)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right")
    titik = s["ketergantungan_f13_reversal"]
    ax2.scatter([t[0] for t in titik], [t[1] for t in titik], s=8, color=gaya.KATEGORI[0], alpha=0.5,
                linewidths=0)
    ax2.axvline(2 / 3, color=gaya.KATEGORI[1], linewidth=1.2, linestyle="--",
                label="ambang heuristik 2/3")
    ax2.axhline(0, color=gaya.TEKS_2, linewidth=0.8)
    ax2.set_title("Ketergantungan f13 (wick penolakan) → Reversal")
    ax2.set_xlabel("f13_wick_penolakan")
    ax2.set_ylabel("SHAP f13 untuk kelas Reversal")
    ax2.legend(loc="best")
    gaya.bingkai(fig, "Gambar S-1. Interpretasi model GB dengan TreeSHAP",
                 f"Data dev 2016–2023 (n = {s['n']}); one-hot f04/f05 dijumlahkan per fitur asal",
                 catatan="SHAP = aproksimasi kontribusi fitur terhadap skor, bukan bukti kausal.")
    return gaya.simpan(fig, path, plt)


def buat(h, ringkasan, konteks, folder, nama_data):
    """Tulis semua gambar ke `folder`; kembalikan {kunci: nama berkas} (kosong tanpa matplotlib)."""
    plt = _impor_matplotlib()
    if plt is None:
        return {}
    out = {}
    try:
        with plt.rc_context(gaya.RC):
            reliabilitas(h, konteks, plt, folder / NAMA["r1_1"], nama_data)
            r_kumulatif(h, plt, folder / NAMA["r2_1"], nama_data)
            cakupan_kinerja(h, plt, folder / NAMA["r2_2"], nama_data)
            out = {k: NAMA[k] for k in ("r1_1", "r2_1", "r2_2")}
            if shap_gb(ringkasan, plt, folder / NAMA["shap"]) is not None:
                out["shap"] = NAMA["shap"]
    finally:
        plt.close("all")
    return out
