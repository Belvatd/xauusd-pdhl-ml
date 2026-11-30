import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, "."); from fvg_lib import *
b, s, e = muat(sys.argv[1]); P = Pasar(b, s); out = sys.argv[2]
R = pd.read_pickle("fitur_dev.pkl").set_index("id"); E = e.set_index("event_id")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {-1: "#eb6834", 1: "#2a78d6"}; NAMA = {-1: "SIBI (FVG bearish)", 1: "BISI (FVG bullish)"}
BB = dict(fc=SURF, ec=GRID, boxstyle="round,pad=.3", alpha=.95)

def lilin(ax, x, o, h, l, c, hl=False, faded=False):
    col = "#b5b4ae" if faded else ("#3d3d3a" if c < o else "#8a8984")
    ax.vlines(x, l, h, color=col, lw=1)
    ax.add_patch(Rectangle((x-.32, min(o, c)), .64, max(abs(c-o), (h-l)*.01 + 1e-6),
                 facecolor=col if c < o else SURF, edgecolor="#1baf7a" if hl else col, lw=2.4 if hl else 1))

def gaya(ax):
    ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(colors=INK2, labelsize=8.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)

def panel_h1(ax, eid, z, judul, catatan):
    ev = E.loc[eid]; d, t, lvl = int(ev.direction_d), int(ev.touch_bar_idx), ev.level_price
    lo_x = z.j - 5
    for k in range(lo_x, t + 1): lilin(ax, k, P.O[k], P.H[k], P.L[k], P.C[k], hl=(k == t))
    si = P.sd[ev.session_date]; p0, p1 = int(s.first_bar_idx[si-1]), int(s.last_bar_idx[si-1])
    ax.axvspan(max(p0, lo_x) - .5, p1 + .5, color="#f1f0ec", zorder=0)
    ax.text(max(p0, lo_x), 1, " sesi D-1 (sumber level)", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=INK2)
    ax.add_patch(Rectangle((z.j - 2 - .4, z.lo), t - z.j + 2.8, z.hi - z.lo, facecolor=COL[z.pol], alpha=.18, edgecolor=COL[z.pol], lw=1.2))
    for k in (z.j-2, z.j-1, z.j): ax.plot(k, P.H[k] + (P.H[k]-P.L[k])*.15 if z.pol == -1 else P.L[k] - (P.H[k]-P.L[k])*.15, "v" if z.pol == -1 else "^", color=COL[z.pol], ms=5)
    ax.axhline(lvl, color=INK, lw=1.2, ls="--")
    ax.text(lo_x - .5, lvl, " PDH " if d == 1 else " PDL ", va="bottom", fontsize=9, color=INK)
    ax.text(z.j - 2, z.hi if z.pol == -1 else z.lo, f"{NAMA[z.pol]} H1", va="bottom" if z.pol == -1 else "top", fontsize=9, color=INK, bbox=BB)
    ax.text(.02, .03, catatan, transform=ax.transAxes, fontsize=8.8, color=INK, va="bottom", bbox=BB)
    ax.set_title(f"{judul}\n{eid} · candle sentuhan bergaris hijau", loc="left", fontsize=10, color=INK)
    ys = list(P.H[lo_x:t+1]) + list(P.L[lo_x:t+1]) + [z.lo, z.hi, lvl]; pad = (max(ys)-min(ys))*.08
    ax.set_ylim(min(ys)-pad*2.2, max(ys)+pad); ax.set_xlim(lo_x-1, t+1)
    ax.set_xticks([]); gaya(ax)

def panel_d(ax, eid, z, judul, catatan):
    ev = E.loc[eid]; d, t, lvl = int(ev.direction_d), int(ev.touch_bar_idx), ev.level_price
    si = P.sd[ev.session_date]; x0 = max(z.i - 5, si - 22)
    for i in range(x0, si): lilin(ax, i, s.s_open[i], s.s_high[i], s.s_low[i], s.s_close[i])
    fb = int(s.first_bar_idx[si])
    lilin(ax, si, P.O[fb], P.H[fb:t+1].max(), P.L[fb:t+1].min(), P.C[t], hl=True)
    ax.add_patch(Rectangle((z.i - 2 - .4, z.lo), si - z.i + 2.8, z.hi - z.lo, facecolor=COL[z.pol], alpha=.18, edgecolor=COL[z.pol], lw=1.2))
    for i in (z.i-2, z.i-1, z.i):
        rng = s.s_high[i]-s.s_low[i]; ax.plot(i, s.s_high[i]+rng*.12 if z.pol == -1 else s.s_low[i]-rng*.12, "v" if z.pol == -1 else "^", color=COL[z.pol], ms=5)
    ax.axhline(lvl, color=INK, lw=1.2, ls="--")
    ax.text(x0 - .5, lvl, " PDH " if d == 1 else " PDL ", va="bottom", fontsize=9, color=INK)
    ax.text(z.i - 2, z.hi if z.pol == -1 else z.lo, f"{NAMA[z.pol]} Daily", va="bottom" if z.pol == -1 else "top", fontsize=9, color=INK, bbox=BB)
    ax.text(.02, .03, catatan, transform=ax.transAxes, fontsize=8.8, color=INK, va="bottom", bbox=BB)
    ax.set_title(f"{judul}\n{eid} · candle harian; candle hijau = hari ini s.d. candle sentuhan", loc="left", fontsize=10, color=INK)
    ax.set_xticks([]); gaya(ax)

def zona(eid, tf):
    ev = E.loc[eid]; d, t, lvl = int(ev.direction_d), int(ev.touch_bar_idx), ev.level_price
    zs = P.zona_h1(t) if tf == "h1" else P.zona_d(P.sd[ev.session_date])
    return level_dalam(P, zs, lvl, d, t)

def pilih(kol, d, span_max, span_fn):
    for eid, r in R.iterrows():
        if r[kol] == 1 and r.d == d and eid >= "2019" and span_fn(eid, r) <= span_max: return eid

# --- Gambar 1: F5 / F6 ---
fig, ax = plt.subplots(2, 2, figsize=(15, 10), facecolor=SURF)
a = pilih("F5", 1, 40, lambda i, r: r.t - r.F5j); b_ = pilih("F5", -1, 40, lambda i, r: r.t - r.F5j)
c = pilih("F6", 1, 8, lambda i, r: r.si - r.F6i); dd = pilih("F6", -1, 8, lambda i, r: r.si - r.F6i)
txt = "F{n} = 1: level ada di dalam zona yang\nbelum tertutup (bibir jauh belum ditembus).\nZona sudah tersentuh, jadi tidak fresh."
panel_h1(ax[0,0], a, zona(a,"h1")[1], "F5 di PDH: PDH di dalam SIBI H1", txt.format(n=5))
panel_h1(ax[0,1], b_, zona(b_,"h1")[1], "F5 di PDL: PDL di dalam BISI H1 (cermin)", txt.format(n=5))
panel_d(ax[1,0], c, zona(c,"d")[1], "F6 di PDH: PDH di dalam SIBI Daily", txt.format(n=6))
panel_d(ax[1,1], dd, zona(dd,"d")[1], "F6 di PDL: PDL di dalam BISI Daily (cermin)", txt.format(n=6))
fig.suptitle("F5/F6: level PDH/PDL berada di dalam FVG yang belum tertutup (data dev 2/1/8)", x=.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(f"{out}/ilustrasi_F5_F6.png", dpi=130, facecolor=SURF)

# --- Gambar 2: #3 versi H1 ---
f3 = R[R.F3h1.notna() & (R.d == 1)]
def kandidat(cond):
    for eid, r in f3[cond].iterrows():
        ev = E.loc[eid]; t = int(ev.touch_bar_idx)
        hasil = sentuh_fvg(P, P.zona_h1(t), ev.level_price, 1, t)
        if t - hasil[2].j <= 45: return eid
pick = [("ditolak: close di bawah zona", kandidat((f3.F4h1 < -.3) & (f3.F3h1 > .3) & (f3.F3h1 < 1))),
        ("di dalam: close di dalam zona", kandidat((f3.F4h1 > .2) & (f3.F4h1 < .8) & (f3.F3h1 < 1.5))),
        ("tembus: close di atas zona", kandidat((f3.F4h1 > 1) & (f3.F3h1 < 4)))]
fig, ax = plt.subplots(1, 3, figsize=(18, 6.4), facecolor=SURF)
for k, (lab, eid) in enumerate(pick):
    ev = E.loc[eid]; dep, pos, z = sentuh_fvg(P, P.zona_h1(int(ev.touch_bar_idx)), ev.level_price, 1, int(ev.touch_bar_idx))
    panel_h1(ax[k], eid, z, f"#3 H1, {lab}", f"F3 kedalaman isi = {dep:.2f}\nF4 posisi close = {pos:+.2f}\n(0 = bibir bawah, 1 = bibir atas)")
fig.suptitle("#3 versi H1: candle sentuhan masuk ke SIBI H1 fresh di atas PDH (data dev 2/1/8)", x=.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(f"{out}/ilustrasi_F3_F4_h1.png", dpi=130, facecolor=SURF)
print(a, b_, c, dd, [p[1] for p in pick])
