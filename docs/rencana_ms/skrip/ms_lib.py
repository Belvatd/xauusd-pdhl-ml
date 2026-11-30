"""Draf definisi market structure H1 (swing fraktal N, BOS/CHoCH dengan close) dan fitur MS1–MS8.

Hanya untuk pemeriksaan frekuensi dan ilustrasi rencana; bukan kode fitur model. Tidak membaca label.

Aturan:
- Swing high di bar j: high[j] lebih tinggi dari high N bar di kiri dan N bar di kanan (ketat).
  Swing low sebaliknya. Swing baru terkonfirmasi di bar j + N; sebelum itu tidak boleh dipakai.
- Swing aktif: swing high (low) terkonfirmasi terbaru yang belum ditembus close.
- Break naik: close[t] > swing high aktif. Break turun: close[t] < swing low aktif. Swing yang ditembus
  habis (tidak aktif lagi).
- Break searah tren = BOS; berlawanan = CHoCH (tren berbalik); dari tren kosong = BOS awal.
- Status di bar t hanya memakai bar ≤ t, jadi point-in-time di bar keputusan (close candle sentuhan).
"""
import csv

N = 3
LOOKBACK = 120          # swing untuk MS5/MS6 hanya yang terbentuk dalam 120 bar terakhir


def muat(data_dir):
    with open(f"{data_dir}/bars_devcalib.csv", encoding="utf-8") as f:
        bars = [{k: float(r[k]) for k in ("open", "high", "low", "close", "atr14_h1")}
                | {"idx": int(r["bar_idx"]), "ts": r["ts_ny"], "sesi": r["session_date"],
                   "jam": int(r["ny_hour"])}
                for r in csv.DictReader(f)]
    for i, b in enumerate(bars):
        if b["idx"] != i:
            raise ValueError("bar_idx tidak berurutan")
    with open(f"{data_dir}/events_dev.csv", encoding="utf-8") as f:
        ev = [e for e in csv.DictReader(f) if e["is_valid"].lower() in ("true", "1")]
    return bars, ev


def swing(bars, n=N):
    """(is_sh, is_sl) per bar, memakai n bar kiri dan kanan."""
    H = [b["high"] for b in bars]
    L = [b["low"] for b in bars]
    sh, sl = [False] * len(bars), [False] * len(bars)
    for j in range(n, len(bars) - n):
        lain_h = H[j - n:j] + H[j + 1:j + n + 1]
        lain_l = L[j - n:j] + L[j + 1:j + n + 1]
        sh[j] = H[j] > max(lain_h)
        sl[j] = L[j] < min(lain_l)
    return sh, sl


def jalankan(bars, n=N):
    """Status struktur sesudah tiap bar t. Setiap entri: tren, break terakhir, swing aktif."""
    is_sh, is_sl = swing(bars, n)
    tren, breaks = 0, []
    aktif_h = aktif_l = None            # (j, harga)
    status = []
    for t, b in enumerate(bars):
        j = t - n
        if j >= 0 and is_sh[j]:
            aktif_h = (j, bars[j]["high"])
        if j >= 0 and is_sl[j]:
            aktif_l = (j, bars[j]["low"])
        sebelum = {"aktif_h": aktif_h, "aktif_l": aktif_l, "tren": tren}
        brk = None
        if aktif_h and b["close"] > aktif_h[1]:
            brk = (+1, aktif_h)
            aktif_h = None
        elif aktif_l and b["close"] < aktif_l[1]:
            brk = (-1, aktif_l)
            aktif_l = None
        if brk:
            arah, sw = brk
            jenis = "BOS" if tren in (0, arah) else "CHoCH"
            breaks.append({"t": t, "arah": arah, "jenis": jenis, "swing": sw})
            tren = arah
        status.append({"sebelum": sebelum, "tren": tren, "n_break": len(breaks),
                       "break_di_bar": breaks[-1] if brk else None})
    return is_sh, is_sl, breaks, status


def fitur(e, bars, is_sh, is_sl, breaks, status, n=N):
    """MS1–MS8 untuk satu event pada bar keputusan (k = 0: close candle sentuhan)."""
    d, t = int(e["direction_d"]), int(e["decision_bar_idx"])
    atr, ent = float(e["atr14_h1"]), float(e["entry_price"])
    st = status[t]
    lalu = [x for x in breaks[:st["n_break"]]]
    out = {"MS1_arah_struktur": d * st["tren"]}
    if lalu:
        akhir = lalu[-1]
        out["MS2_choch_terakhir"] = int(akhir["jenis"] == "CHoCH")
        out["MS3_umur_break"] = t - akhir["t"]
        k = 0
        for x in reversed(lalu):
            if x["arah"] != akhir["arah"]:
                break
            k += 1
        out["MS4_bos_beruntun"] = k * d * akhir["arah"]
    else:
        out.update(MS2_choch_terakhir="", MS3_umur_break="", MS4_bos_beruntun="")
    # MS5/MS6: swing terkonfirmasi (j ≤ t − n) dalam LOOKBACK yang belum dilewati wick sampai t
    terus, balik = [], []
    for j in range(max(0, t - LOOKBACK), t - n + 1):
        for ada, harga, sisi in ((is_sh[j], bars[j]["high"], +1), (is_sl[j], bars[j]["low"], -1)):
            if not ada:
                continue
            ext = [bars[i]["high"] if sisi == 1 else bars[i]["low"] for i in range(j + 1, t + 1)]
            if ext and (max(ext) > harga if sisi == 1 else min(ext) < harga):
                continue        # sudah diambil
            x = d * (harga - ent) / atr
            (terus if x > 0 else balik).append(abs(x))
    out["MS5_jarak_swing_terus"] = min(terus) if terus else ""
    out["MS6_jarak_swing_balik"] = min(balik) if balik else ""
    bb = st["break_di_bar"]
    out["MS7_break_saat_sentuh"] = (0 if not bb or bb["arah"] != d
                                    else (2 if bb["jenis"] == "CHoCH" else 1))
    sw = st["sebelum"]["aktif_h" if d == 1 else "aktif_l"]
    b = bars[t]
    ekstrem = b["high"] if d == 1 else b["low"]
    out["MS8_sweep_saat_sentuh"] = int(bool(sw) and d * (ekstrem - sw[1]) > 0
                                       and d * (b["close"] - sw[1]) <= 0)
    # bantu: apakah level PDH/PDL dekat swing aktif sebelum sentuhan (≤ 0,1 ATR)
    lvl = float(e["level_price"])
    out["_level_dekat_swing"] = int(bool(sw) and abs(sw[1] - lvl) / atr <= 0.1)
    return out


# ---------------------------------------------------------------- timeframe besar (MS1 H4/D1)
def _kunci_h4(b):
    h = (b["jam"] - 18) % 24            # jam sejak open sesi 18.00 NY
    return (b["sesi"], h // 4), (h % 4 == 3 or b["jam"] == 16)


def _kunci_d1(b):
    return b["sesi"], b["jam"] == 16


def agregat(bars, tf):
    """Bar H4 atau D1 dari H1. `siap` = indeks H1 saat bar besar dianggap selesai: bar H1
    terakhirnya bila jam penutup terjadwal, atau bar H1 pertama blok berikutnya bila jam itu hilang.
    Blok terakhir yang belum selesai mendapat siap = None (belum boleh dipakai)."""
    kunci = _kunci_h4 if tf == "H4" else _kunci_d1
    out = []
    for b in bars:
        k, tutup = kunci(b)
        if out and out[-1]["k"] == k:
            o = out[-1]
            o.update(high=max(o["high"], b["high"]), low=min(o["low"], b["low"]), close=b["close"],
                     akhir=b["idx"], tutup=tutup)
        else:
            if out and not out[-1]["tutup"]:
                out[-1]["siap"] = b["idx"]          # jam penutup hilang: selesai saat blok baru mulai
            out.append({"k": k, "open": b["open"], "high": b["high"], "low": b["low"],
                        "close": b["close"], "awal": b["idx"], "akhir": b["idx"], "tutup": tutup})
        if tutup:
            out[-1]["siap"] = b["idx"]
    for o in out:
        o.setdefault("siap", None)
    return [o for o in out if o["siap"] is not None]


def struktur_tf(bars, tf, n=N):
    """(bar besar, status) untuk tf; dipakai `ms1_tf`."""
    besar = agregat(bars, tf)
    _, _, brk, status = jalankan(besar, n)
    return besar, brk, status


def ms1_tf(e, besar, status):
    """d · tren pada bar besar terakhir yang sudah selesai di bar keputusan."""
    t, d = int(e["decision_bar_idx"]), int(e["direction_d"])
    k = None
    lo, hi = 0, len(besar) - 1
    while lo <= hi:                         # siap naik monoton
        m = (lo + hi) // 2
        if besar[m]["siap"] <= t:
            k, lo = m, m + 1
        else:
            hi = m - 1
    return 0 if k is None else d * status[k]["tren"]
