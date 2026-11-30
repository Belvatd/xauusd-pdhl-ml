import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
df = pd.read_pickle("ev.csv.bars.pkl"); out = sys.argv[1]
INK, INK2, GRID, BLUE, ORANGE, AQUA, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#1baf7a", "#fcfcfb"
cases = [(68014, "A. Didekati cepat, ATR sedang tinggi"), (67728, "B. Didekati pelan, ATR sedang rendah")]
fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), gridspec_kw=dict(height_ratios=[3, 1.25]), facecolor=SURF)
for col, (i, title) in enumerate(cases):
    ax, ax2 = axes[0, col], axes[1, col]
    b = df.loc[i]; atr = b.atr; pdh = b.PDH
    lo, hi = i - 24, i + 12
    for j in range(lo, hi + 1):
        r = df.loc[j]; after = j > i
        col_c = "#b5b4ae" if after else ("#3d3d3a" if r.c < r.o else "#8a8984")
        ax.vlines(j, r.l, r.h, color=col_c, lw=1)
        ax.add_patch(Rectangle((j - .32, min(r.o, r.c)), .64, max(abs(r.c - r.o), atr*.01),
                     facecolor=col_c if r.c < r.o else SURF, edgecolor=col_c, lw=1, alpha=.55 if after else 1))
    ax.axhline(pdh, color=INK, lw=1.2, ls="--"); ax.text(lo - .5, pdh, " PDH ", va="bottom", ha="left", fontsize=9, color=INK)
    ax.axvspan(i + .5, hi + .5, color="#f1f0ec", zorder=0)
    ymin, ymax = df.loc[lo:hi, "l"].min(), df.loc[lo:hi, "h"].max()
    pad = .9 * atr; ax.set_ylim(ymin - pad, ymax + pad)
    ax.text(i + 6.5, ymin - pad*.8, "sesudah keputusan\n(tidak dilihat model)", ha="center", va="bottom", fontsize=8.5, color=INK2)
    BB = dict(fc=SURF, ec=GRID, boxstyle="round,pad=.3", alpha=.95)
    c6 = df.c[i - 6]
    ax.hlines(c6, i - 6 - .4, i + .4, color=BLUE, lw=1, ls=":")
    ax.annotate("", xy=(i - 2.6, b.c), xytext=(i - 2.6, c6), arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
    ax.plot([i - 6], [c6], "o", color=BLUE, ms=6, zorder=5)
    ax.text(i - 7, ymax + pad*.55, f"f07 = {(b.c - c6)/atr:.2f} ATR\n(close sekarang − close\n6 bar lalu)", ha="right", va="top", fontsize=9, color=INK, bbox=BB)
    ax.annotate("", xy=(i + .9, b.h), xytext=(i + .9, pdh), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2))
    ax.text(i + 1.6, max(b.h, pdh) + pad*.25, f"f10 = {(b.h-pdh)/atr:.2f} ATR (penetrasi wick)", va="bottom", fontsize=9, color=INK, bbox=BB)
    ax.plot([i + .45], [b.c], marker="<", color=AQUA, ms=9, zorder=6)
    ax.text(i + 1.6, min(b.c, pdh) - pad*.25, f"posisi close: f09 = {(b.c-pdh)/atr:+.2f} ATR", va="top", fontsize=9, color=INK, bbox=BB)
    ax.set_title(f"{title}\n{b.ny:%d %b %Y %H:%M} NY · candle sentuhan = bar terakhir sebelum area abu", loc="left", fontsize=10.5, color=INK)
    ax.set_xlim(lo - 1, hi + 1); ax.set_xticks([])
    w0 = i - 150
    x = range(w0, i + 1)
    ax2.plot(x, df.atr[w0:i+1], color=BLUE, lw=2, label="ATR14 H1")
    ax2.plot(x, df.atr_mean120[w0:i+1], color=INK2, lw=1.2, ls="--", label="rata-rata ATR 120 bar terakhir")
    ax2.axvspan(i - 119, i, color="#eef4fc", zorder=0)
    ax2.plot([i], [atr], "o", color=BLUE, ms=7)
    ax2.text(i - 3, ax2.get_ylim()[1], f"f06 = {atr:.2f} / {b.atr_mean120:.2f} = {atr/b.atr_mean120:.2f}", ha="right", va="top", fontsize=9.5, color=INK)
    ax2.set_xticks([w0, i - 119, i]); ax2.set_xticklabels(["150 bar lalu", "120 bar lalu", "sentuhan"], fontsize=8.5, color=INK2)
    ax2.set_ylabel("ATR (USD)", fontsize=9, color=INK2)
    if col == 0: ax2.legend(fontsize=8.5, frameon=False, loc="lower left")
    for a in (ax, ax2):
        a.set_facecolor(SURF); a.grid(axis="y", color=GRID, lw=.8); a.tick_params(colors=INK2, labelsize=8.5)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        for s in ("left", "bottom"): a.spines[s].set_color(GRID)
fig.suptitle("Fitur f06, f07, f10 pada dua sentuhan PDH (data dev, XAUUSD H1)", x=.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(out, dpi=140, facecolor=SURF)
