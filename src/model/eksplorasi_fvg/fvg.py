"""Deteksi Fair Value Gap (FVG) H1 dan Daily. SIBI = FVG bearish (pol −1), BISI = FVG bullish (+1).

Candle ke-3 (j) membentuk zona:
    BISI: low[j] > high[j−2], zona [high[j−2], low[j]]
    SIBI: high[j] < low[j−2], zona [high[j], low[j−2]]
Zona sah bila tingginya >= FVG_MIN_ATR × ATR14 timeframe sendiri pada candle j.

Semua akses bar lewat `PointInTime` milik pemanggil, jadi fungsi di sini tidak bisa membaca bar
sesudah batasnya.
"""
from typing import NamedTuple

from .spesifikasi import FVG_MIN_ATR, JEDA_MAKS_JAM


class Zona(NamedTuple):
    j: int          # H1: bar_idx candle ke-3; Daily: indeks sesi candle ke-3
    akhir: int      # bar_idx H1 terakhir candle ke-3 (H1: = j)
    pol: int        # +1 BISI, −1 SIBI
    lo: float
    hi: float


def deteksi(h2, l2, h0, l0, atr, min_atr=FVG_MIN_ATR):
    """(pol, lo, hi) dari candle j−2 (h2, l2) dan candle j (h0, l0); None bila tidak ada FVG."""
    if not atr > 0:
        return None
    if l0 > h2 and l0 - h2 >= min_atr * atr:
        return (1, h2, l0)
    if h0 < l2 and l2 - h0 >= min_atr * atr:
        return (-1, h0, l2)
    return None


def zona_h1(view, j_awal, j_akhir):
    """FVG H1 dengan candle ke-3 di j_awal..j_akhir (inklusif)."""
    out = []
    for j in range(max(2, j_awal), j_akhir + 1):
        if max(view[j - 1]["hours_since_prev"], view[j]["hours_since_prev"]) > JEDA_MAKS_JAM:
            continue
        b2, b0 = view[j - 2], view[j]
        z = deteksi(b2["high"], b2["low"], b0["high"], b0["low"], b0["atr14_h1"])
        if z:
            out.append(Zona(j, j, *z))
    return out


def zona_d(sesi_view, i_awal, i_akhir):
    """FVG Daily dengan sesi ke-3 di i_awal..i_akhir (inklusif); sesi tanpa ATR harian dilewati."""
    out = []
    for i in range(max(2, i_awal), i_akhir + 1):
        s2, s0 = sesi_view[i - 2], sesi_view[i]
        if s0["atr14_d"] is None:
            continue
        z = deteksi(s2["high"], s2["low"], s0["high"], s0["low"], s0["atr14_d"])
        if z:
            out.append(Zona(i, s0["last_bar_idx"], *z))
    return out


def masuk(view, z, k0, k1):
    """Ada candle k0..k1 yang menembus bibir terdekat zona (fresh hilang)."""
    if z.pol == 1:
        return any(view[k]["low"] < z.hi for k in range(k0, k1 + 1))
    return any(view[k]["high"] > z.lo for k in range(k0, k1 + 1))


def tertutup(view, z, k0, k1):
    """Ada candle k0..k1 yang menembus bibir terjauh zona."""
    if z.pol == 1:
        return any(view[k]["low"] < z.lo for k in range(k0, k1 + 1))
    return any(view[k]["high"] > z.hi for k in range(k0, k1 + 1))
