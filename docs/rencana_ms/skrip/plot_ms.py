"""Ilustrasi market structure H1 (N = 3, break dengan close) pada empat event dev. Tanpa label.

    python plot_ms.py <runs/tesis/data> <ms_dev.csv dari frek_ms.py> <keluaran.png>
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ms_lib import N, jalankan, muat  # noqa: E402

data_dir, ms_csv, keluar = sys.argv[1:4]
bars, ev = muat(data_dir)
sh, sl, brk, status = jalankan(bars)
E = {e["event_id"]: e for e in ev}
with open(ms_csv, encoding="utf-8") as f:
    M = {r["event_id"]: r for r in csv.DictReader(f)}

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NAIK, TURUN, SWEEP = "#2a78d6", "#eb6834", "#1baf7a"
BB = dict(fc=SURF, ec=GRID, boxstyle="round,pad=.3", alpha=.95)
KIRI = 45


DIPAKAI = set()


def pilih(syarat):
    for eid, r in M.items():
        if eid >= "2019" and eid not in DIPAKAI and syarat(r):
            t = int(E[eid]["decision_bar_idx"])
            if t > KIRI + 10:
                DIPAKAI.add(eid)
                return eid
    raise SystemExit("tidak ada event yang cocok")


KASUS = [
    ("BOS saat sentuhan (MS7 = 1)", pilih(lambda r: r["MS7_break_saat_sentuh"] == "1"
                                          and r["level"] == "PDH")),
    ("CHoCH saat sentuhan (MS7 = 2)", pilih(lambda r: r["MS7_break_saat_sentuh"] == "2"
                                            and r["level"] == "PDL")),
    ("Sweep swing saat sentuhan (MS8 = 1)", pilih(lambda r: r["MS8_sweep_saat_sentuh"] == "1"
                                                  and r["level"] == "PDH")),
    ("Struktur berlawanan (MS1 = −1)", pilih(lambda r: r["MS1_arah_struktur"] == "-1")),
]


def lilin(ax, x, b, hl=False):
    naik = b["close"] >= b["open"]
    col = "#8a8984" if naik else "#3d3d3a"
    ax.vlines(x, b["low"], b["high"], color=col, lw=1)
    ax.add_patch(Rectangle((x - .32, min(b["open"], b["close"])), .64,
                           max(abs(b["close"] - b["open"]), (b["high"] - b["low"]) * .02),
                           facecolor=SURF if naik else col, edgecolor="#1baf7a" if hl else col,
                           lw=2.4 if hl else 1))


def panel(ax, judul, eid):
    e, m = E[eid], M[eid]
    t, d, lvl = int(e["decision_bar_idx"]), int(e["direction_d"]), float(e["level_price"])
    x0 = t - KIRI
    for k in range(x0, t + 1):
        lilin(ax, k, bars[k], hl=(k == t))
    rng = max(bars[k]["high"] for k in range(x0, t + 1)) - min(bars[k]["low"] for k in range(x0, t + 1))
    for j in range(x0, t - N + 1):          # hanya swing yang sudah terkonfirmasi di t
        if sh[j]:
            ax.plot(j, bars[j]["high"] + rng * .02, "v", color=INK2, ms=4)
        if sl[j]:
            ax.plot(j, bars[j]["low"] - rng * .02, "^", color=INK2, ms=4)
    for b in brk:
        if x0 <= b["t"] <= t:
            j, harga = b["swing"]
            w = NAIK if b["arah"] == 1 else TURUN
            ax.hlines(harga, max(j, x0), b["t"], color=w, lw=1.3)
            ax.text(b["t"] + .3, harga, b["jenis"], color=w, fontsize=7.5,
                    va="bottom" if b["arah"] == 1 else "top", fontweight="bold")
    sw = status[t]["sebelum"]["aktif_h" if d == 1 else "aktif_l"]
    if sw and m["MS8_sweep_saat_sentuh"] == "1":
        ax.hlines(sw[1], sw[0], t + .5, color=SWEEP, lw=1.6, ls=(0, (3, 2)))
        ax.text(sw[0], sw[1], " swing aktif (di-sweep)", color=SWEEP, fontsize=7.5,
                va="bottom" if d == 1 else "top")
    ax.axhline(lvl, color=INK, lw=1.1, ls="--")
    ax.text(x0 - .5, lvl, f" {e['level_type']}", va="bottom", fontsize=8.5, color=INK)
    tren = {1: "searah continuation", -1: "berlawanan", 0: "kosong"}[int(m["MS1_arah_struktur"])]
    jenis = {"0": "–", "1": "BOS", "2": "CHoCH"}[m["MS7_break_saat_sentuh"]]
    teks = (f"MS1 struktur: {tren}\nMS2 break terakhir CHoCH: {m['MS2_choch_terakhir']}\n"
            f"MS3 umur break: {m['MS3_umur_break']} bar · MS4: {m['MS4_bos_beruntun']}\n"
            f"MS5 swing di luar level: {_atr(m['MS5_jarak_swing_terus'])}\n"
            f"MS6 swing sisi balik: {_atr(m['MS6_jarak_swing_balik'])}\n"
            f"MS7 break saat sentuh: {jenis} · MS8 sweep: {m['MS8_sweep_saat_sentuh']}")
    ax.text(.015, .97 if d == -1 else .03, teks, transform=ax.transAxes, fontsize=7.6, color=INK,
            va="top" if d == -1 else "bottom", bbox=BB)
    ax.set_title(f"{judul}\n{eid} · candle sentuhan bergaris hijau", loc="left", fontsize=9.5)
    ax.set_xlim(x0 - 1, t + 4)
    ax.set_xticks([])
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def _atr(v):
    return "tidak ada" if v == "" else f"{float(v):.2f} ATR"


fig, axs = plt.subplots(2, 2, figsize=(13, 9.4), facecolor=SURF)
for ax, (judul, eid) in zip(axs.flat, KASUS):
    panel(ax, judul, eid)
fig.suptitle("Market structure H1 (swing fraktal N = 3, break dengan close)", x=.01, ha="left",
             fontsize=12, fontweight="bold")
fig.text(.01, .005, "▼/▲ = swing high/low yang sudah terkonfirmasi (3 bar sesudahnya sudah lewat). "
         "Garis biru/oranye = swing yang ditembus close, dengan jenis break-nya.", fontsize=8.5,
         color=INK2)
fig.tight_layout(rect=(0, .02, 1, .97))
fig.savefig(keluar, dpi=150)
print(keluar, [k[1] for k in KASUS])
