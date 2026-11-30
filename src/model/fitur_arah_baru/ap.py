"""Grup AP: konfirmasi antarpasar dengan perak (RENCANA_SARING_FITUR_ARAH.md Bagian 4, definisi
`70ad613`, klarifikasi pelaksanaan `526df17`). AP3/AP5 (EURUSD) ditunda.

Bar XAGUSD dipasangkan dengan bar XAUUSD berwaktu UTC sama; sesi dan jam mengikuti bar XAUUSD. Untuk
event dengan bar keputusan t hanya bar XAUUSD 0..t dan pasangan peraknya yang dibaca.
"""
import csv
import datetime as dt

from model.gradient_boosting import fitur as gbf

KOLOM = ["AP1_perak_tembus", "AP2_perak_jarak", "AP4_ret_relatif_perak"]
BATAS = "2024-12-31"            # bar sesudah ini dibuang sebelum menghitung (penjaga data uji)
MIN_BAR_SESI, N_ATR = 10, 14
SUMBER = None                   # Path berkas XAGUSD_H1.csv, diisi CLI


def muat_perak(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or r[0][:10] > BATAS:
                continue
            waktu = dt.datetime.strptime(r[0].strip(), "%Y-%m-%d %H:%M").strftime("%Y-%m-%d %H:%M:%S")
            o, h, lo, c = (float(x) for x in r[1:5])
            if not (h >= max(o, c) and lo <= min(o, c)):
                raise ValueError(f"XAGUSD {waktu}: OHLC tidak konsisten")
            out[waktu] = {"open": o, "high": h, "low": lo, "close": c}
    return out


class Konteks:
    def __init__(self, rows, perak):
        self.bars = gbf.prepare_bars(rows)
        self.ag = [perak.get(r["ts_utc"]) for r in rows]
        self.sesi = {}
        for i, b in enumerate(self.bars):
            self.sesi.setdefault(b["session_date"], [i, i])[1] = i
        self.urut = sorted(self.sesi)
        self.pos = {s: k for k, s in enumerate(self.urut)}


def _rentang_harian(K, k_sesi, sumber):
    """Rata-rata high−low 14 sesi sebelum sesi ke-k_sesi; None bila kurang."""
    nilai = []
    for k in range(k_sesi - N_ATR, k_sesi):
        if k < 0:
            return None
        a, z = K.sesi[K.urut[k]]
        bs = [sumber[i] for i in range(a, z + 1) if sumber[i] is not None]
        if len(bs) < MIN_BAR_SESI:
            return None
        nilai.append(max(b["high"] for b in bs) - min(b["low"] for b in bs))
    return sum(nilai) / len(nilai)


def hitung(e, K):
    d, t = int(e["direction_d"]), int(e["decision_bar_idx"])
    if d not in (1, -1):
        raise ValueError(f"{e['event_id']}: d tidak dikenal")
    if abs(K.bars[t]["close"] - float(e["entry_price"])) > 1e-6:
        raise ValueError(f"{e['event_id']}: close bar keputusan != entry")
    kosong = {k: "" for k in KOLOM}
    s = K.pos[K.bars[t]["session_date"]]
    if s < 1 or K.ag[t] is None:
        return kosong
    a0, z0 = K.sesi[K.urut[s - 1]]
    lalu = [K.ag[i] for i in range(a0, z0 + 1) if K.ag[i] is not None]
    if len(lalu) < MIN_BAR_SESI:
        return kosong
    lvl = max(b["high"] for b in lalu) if d == 1 else min(b["low"] for b in lalu)
    a1 = K.sesi[K.urut[s]][0]
    kini = [K.ag[i] for i in range(a1, t + 1) if K.ag[i] is not None]
    ekstrem = max(b["high"] for b in kini) if d == 1 else min(b["low"] for b in kini)
    out = {"AP1_perak_tembus": int(d * (ekstrem - lvl) > 0)}
    seri = [i for i in range(0, t + 1) if K.ag[i] is not None][-(N_ATR + 1):]
    if len(seri) == N_ATR + 1:
        tr = [max(K.ag[j]["high"], K.ag[i]["close"]) - min(K.ag[j]["low"], K.ag[i]["close"])
              for i, j in zip(seri, seri[1:])]
        atr_ag = sum(tr) / len(tr)
        out["AP2_perak_jarak"] = d * (K.ag[t]["close"] - lvl) / atr_ag if atr_ag > 0 else ""
    else:
        out["AP2_perak_jarak"] = ""
    r_au, r_ag = _rentang_harian(K, s, K.bars), _rentang_harian(K, s, K.ag)
    open_ag = K.ag[a1]
    if r_au and r_ag and open_ag is not None:
        ret_au = (K.bars[t]["close"] - K.bars[a1]["open"]) / r_au
        ret_ag = (K.ag[t]["close"] - open_ag["open"]) / r_ag
        out["AP4_ret_relatif_perak"] = d * (ret_au - ret_ag)
    else:
        out["AP4_ret_relatif_perak"] = ""
    return out


def hitung_semua(events, rows):
    if SUMBER is None:
        raise SystemExit("berkas XAGUSD belum diberikan (--xag)")
    K = Konteks(rows, muat_perak(SUMBER))
    return {e["event_id"]: hitung(e, K) for e in events}
