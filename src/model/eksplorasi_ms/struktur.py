"""Swing fraktal, break dengan close, BOS/CHoCH, dan bar H4/D1 (RENCANA_EKSPLORASI_MS.md Bagian 3).

Semua fungsi hanya membaca bar sampai indeks yang diproses, sehingga status di bar t hanya
bergantung pada bar <= t. Uji pemotongan di `fitur.py` memeriksa hal itu pada data nyata.
"""
N = 3
JAM_OPEN = 18           # open sesi 18.00 NY
JAM_AKHIR_SESI = 16     # bar 16.00-17.00 NY adalah bar terakhir sesi
TF = ("H4", "D1")


def swing(bars, n=N):
    """(is_sh, is_sl): high/low bar j lebih ekstrem (ketat) dari n bar kiri dan n bar kanan."""
    m = len(bars)
    sh, sl = [False] * m, [False] * m
    for j in range(n, m - n):
        hj, lj = bars[j]["high"], bars[j]["low"]
        lain = bars[j - n:j] + bars[j + 1:j + n + 1]
        sh[j] = all(hj > b["high"] for b in lain)
        sl[j] = all(lj < b["low"] for b in lain)
    return sh, sl


def jalankan(bars, n=N):
    """Proses bar berurutan. Mengembalikan (is_sh, is_sl, breaks, status).

    status[t] = {"sebelum": swing aktif dan tren sebelum close bar t diproses,
                 "tren": tren sesudah bar t, "n_break": jumlah break sampai bar t,
                 "break_di_bar": break yang terjadi di bar t atau None}.
    Swing di bar j baru aktif saat bar j + n diproses (konfirmasi).
    """
    is_sh, is_sl = swing(bars, n)
    tren, breaks, status = 0, [], []
    aktif_h = aktif_l = None
    for t, b in enumerate(bars):
        j = t - n
        if j >= 0 and is_sh[j]:
            aktif_h = (j, bars[j]["high"])
        if j >= 0 and is_sl[j]:
            aktif_l = (j, bars[j]["low"])
        sebelum = {"aktif_h": aktif_h, "aktif_l": aktif_l, "tren": tren}
        brk = None
        if aktif_h is not None and b["close"] > aktif_h[1]:
            brk, aktif_h = (1, aktif_h), None
        elif aktif_l is not None and b["close"] < aktif_l[1]:
            brk, aktif_l = (-1, aktif_l), None
        if brk is not None:
            arah, sw = brk
            breaks.append({"t": t, "arah": arah, "jenis": "BOS" if tren in (0, arah) else "CHoCH",
                           "swing": sw})
            tren = arah
        status.append({"sebelum": sebelum, "tren": tren, "n_break": len(breaks),
                       "break_di_bar": breaks[-1] if brk is not None else None})
    return is_sh, is_sl, breaks, status


def _kunci(b, tf):
    if tf == "D1":
        return b["session_date"], b["ny_hour"] == JAM_AKHIR_SESI
    h = (b["ny_hour"] - JAM_OPEN) % 24
    return (b["session_date"], h // 4), (h % 4 == 3 or b["ny_hour"] == JAM_AKHIR_SESI)


def agregat(bars, tf):
    """Bar H4/D1 dari H1 dengan `siap` = indeks H1 saat bar besar selesai.

    Selesai di bar H1 terjadwal terakhirnya; bila bar itu hilang, saat blok berikutnya mulai. Blok
    terakhir yang belum selesai dibuang (belum boleh dipakai).
    """
    if tf not in TF:
        raise ValueError(f"timeframe {tf!r} tidak dikenal")
    out = []
    for i, b in enumerate(bars):
        k, tutup = _kunci(b, tf)
        if out and out[-1]["k"] == k:
            o = out[-1]
            o.update(high=max(o["high"], b["high"]), low=min(o["low"], b["low"]), close=b["close"],
                     tutup=tutup)
        else:
            if out and out[-1]["siap"] is None:
                out[-1]["siap"] = i
            out.append({"k": k, "open": b["open"], "high": b["high"], "low": b["low"],
                        "close": b["close"], "tutup": tutup, "siap": None})
        if tutup:
            out[-1]["siap"] = i
    return [o for o in out if o["siap"] is not None]


def struktur_tf(bars, tf, n=N):
    besar = agregat(bars, tf)
    return besar, jalankan(besar, n)[3]


def tren_tf(t, besar, status):
    """Tren pada bar besar terakhir dengan siap <= t (0 bila belum ada)."""
    lo, hi, k = 0, len(besar) - 1, None
    while lo <= hi:
        m = (lo + hi) // 2
        if besar[m]["siap"] <= t:
            k, lo = m, m + 1
        else:
            hi = m - 1
    return 0 if k is None else status[k]["tren"]
