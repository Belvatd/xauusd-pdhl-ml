"""Ilustrasi MS1 versi H4 dan D1: satu event dengan struktur H1 searah tetapi H4/D1 berlawanan.

    python plot_htf.py <runs/tesis/data> <ms_dev.csv> <ms_htf_dev.csv> <keluaran.png>
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ms_lib import N, jalankan, muat, struktur_tf  # noqa: E402

data_dir, ms_csv, htf_csv, keluar = sys.argv[1:5]
bars, ev = muat(data_dir)
E = {e["event_id"]: e for e in ev}
with open(ms_csv, encoding="utf-8") as f:
    H1 = {r["event_id"]: r for r in csv.DictReader(f)}
with open(htf_csv, encoding="utf-8") as f:
    HT = {r["event_id"]: r for r in csv.DictReader(f)}

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NAIK, TURUN = "#2a78d6", "#eb6834"
BB = dict(fc=SURF, ec=GRID, boxstyle="round,pad=.3", alpha=.95)


def pilih(h1, h4, d1, mulai):
    for eid in sorted(HT):
        if eid >= mulai and H1[eid]["MS1_arah_struktur"] == h1 and HT[eid]["MS1_H4"] == h4 \
                and HT[eid]["MS1_D1"] == d1 and E[eid]["level_type"] == "PDH":
            return eid
    raise SystemExit("tidak ada event")


EID = pilih("1", "-1", "-1", "2021-03")
e = E[EID]
t, lvl = int(e["decision_bar_idx"]), float(e["level_price"])


def lilin(ax, x, b, faded=False):
    naik = b["close"] >= b["open"]
    col = "#b5b4ae" if faded else ("#8a8984" if naik else "#3d3d3a")
    ax.vlines(x, b["low"], b["high"], color=col, lw=1)
    ax.add_patch(Rectangle((x - .32, min(b["open"], b["close"])), .64,
                           max(abs(b["close"] - b["open"]), (b["high"] - b["low"]) * .02),
                           facecolor=SURF if naik else col, edgecolor=col, lw=1))


def panel(ax, tf, kiri):
    besar, brk, status = struktur_tf(bars, tf)
    k = max(i for i, o in enumerate(besar) if o["siap"] <= t)
    x0 = max(0, k - kiri)
    sh, sl, _, _ = jalankan(besar[:k + 1])
    rng = max(o["high"] for o in besar[x0:k + 1]) - min(o["low"] for o in besar[x0:k + 1])
    for i in range(x0, k + 1):
        lilin(ax, i, besar[i])
    for j in range(x0, k - N + 1):
        if sh[j]:
            ax.plot(j, besar[j]["high"] + rng * .02, "v", color=INK2, ms=4)
        if sl[j]:
            ax.plot(j, besar[j]["low"] - rng * .02, "^", color=INK2, ms=4)
    for b in brk:
        if x0 <= b["t"] <= k:
            j, harga = b["swing"]
            w = NAIK if b["arah"] == 1 else TURUN
            ax.hlines(harga, max(j, x0), b["t"], color=w, lw=1.3)
            ax.text(b["t"] + .3, harga, b["jenis"], color=w, fontsize=7.5, fontweight="bold",
                    va="bottom" if b["arah"] == 1 else "top")
    ax.axhline(lvl, color=INK, lw=1.1, ls="--")
    ax.text(x0 - .5, lvl, " PDH", va="bottom", fontsize=8.5, color=INK)
    tren = status[k]["tren"]
    ax.text(.015, .03, f"Tren {tf} pada bar {tf} terakhir yang sudah selesai: "
            f"{'bullish' if tren == 1 else 'bearish' if tren == -1 else 'kosong'}\n"
            f"MS1_{tf} = {HT[EID][f'MS1_{tf}']} (PDH: +1 berarti searah tembus)",
            transform=ax.transAxes, fontsize=8, bbox=BB)
    ax.set_title(f"{tf}: {kiri} bar terakhir sebelum keputusan", loc="left", fontsize=9.5)
    ax.set_xlim(x0 - 1, k + 3)
    ax.set_xticks([])
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=SURF)
panel(axs[0], "H4", 40)
panel(axs[1], "D1", 40)
fig.suptitle(f"Struktur timeframe besar pada {EID}: H1 searah tembus, H4 dan D1 berlawanan",
             x=.01, ha="left", fontsize=12, fontweight="bold")
fig.text(.01, .01, "Hanya bar H4/D1 yang sudah selesai saat close candle sentuhan yang dipakai; "
         "swing ▼/▲ terkonfirmasi 3 bar sesudahnya. Break dengan close.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .95))
fig.savefig(keluar, dpi=150)
print(keluar, EID)
