"""Grup VO: volume pada sentuhan (RENCANA_SARING_FITUR_ARAH.md Bagian 4, definisi `70ad613`,
klarifikasi pelaksanaan `dfc494e`).

Volume = tick volume H1. Volume relatif dinormalkan dengan median volume di jam NY yang sama pada 20
sesi sebelumnya, karena volume emas sangat bergantung pada jam. Acuan hanya memakai sesi sebelum sesi
bar itu, sehingga nilai di bar t hanya bergantung pada bar <= t.
"""
import math
from statistics import median

from model.gradient_boosting import fitur as gbf

KOLOM = ["VO1_vol_relatif_sentuh", "VO2_tren_vol_pendekatan", "VO3_vol_searah", "VO4_vol_hari_relatif"]
N_SESI, MIN_SESI = 20, 10


def _urut_jam(h):
    return (h - 18) % 24


def relatif(bars):
    """(volume relatif per bar, volume kumulatif relatif per bar); None bila acuan kurang."""
    rv, rc = [None] * len(bars), [None] * len(bars)
    hist_v, hist_c = {}, {}
    i = 0
    while i < len(bars):
        sesi = bars[i]["session_date"]
        j = i
        while j < len(bars) and bars[j]["session_date"] == sesi:
            j += 1
        kum, baru_v, baru_c = 0.0, [], []
        for k in range(i, j):
            v = bars[k]["tick_volume"]
            kum += v
            h = _urut_jam(bars[k]["ny_hour"])
            for hist, x, out, baru in ((hist_v, v, rv, baru_v), (hist_c, kum, rc, baru_c)):
                acuan = hist.get(h, [])[-N_SESI:]
                if len(acuan) >= MIN_SESI:
                    m = median(acuan)
                    out[k] = x / m if m > 0 else None
                baru.append((h, x))
        for hist, baru in ((hist_v, baru_v), (hist_c, baru_c)):
            for h, x in baru:
                hist.setdefault(h, []).append(x)
        i = j
    return rv, rc


def _ln(x):
    return math.log(x) if x is not None and x > 0 else ""


def hitung(e, bars, rv, rc):
    d, t = int(e["direction_d"]), int(e["decision_bar_idx"])
    if d not in (1, -1):
        raise ValueError(f"{e['event_id']}: d tidak dikenal")
    b = bars[t]
    if abs(b["close"] - float(e["entry_price"])) > 1e-6:
        raise ValueError(f"{e['event_id']}: close bar keputusan != entry")
    vo1 = _ln(rv[t])
    dekat = [rv[k] for k in range(t - 3, t)] if t >= 6 else [None]
    jauh = [rv[k] for k in range(t - 6, t - 3)] if t >= 6 else [None]
    if None in dekat or None in jauh or sum(jauh) <= 0:
        vo2 = ""
    else:
        vo2 = _ln(sum(dekat) / sum(jauh))
    arah = d * (b["close"] - b["open"])
    tanda = (arah > 0) - (arah < 0)
    vo3 = "" if vo1 == "" else vo1 * tanda
    return {"VO1_vol_relatif_sentuh": vo1, "VO2_tren_vol_pendekatan": vo2, "VO3_vol_searah": vo3,
            "VO4_vol_hari_relatif": _ln(rc[t])}


def hitung_semua(events, rows):
    bars = gbf.prepare_bars(rows)
    rv, rc = relatif(bars)
    out = {}
    for e in events:
        if int(e["decision_bar_idx"]) >= len(bars):
            raise gbf.LookAheadError(f"{e['event_id']}: bar keputusan di luar data")
        out[e["event_id"]] = hitung(e, bars, rv, rc)
    return out
