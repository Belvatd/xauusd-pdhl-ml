"""Grup LK: likuiditas di luar level (RENCANA_SARING_FITUR_ARAH.md Bagian 4, definisi `70ad613`,
klarifikasi pelaksanaan `2a2930f`).

Semua perhitungan untuk event dengan bar keputusan t hanya membaca bar[0..t]. Fungsi bekerja pada
harga yang dicerminkan (x = d · harga), sehingga "di arah tembus" selalu berarti x lebih besar dan
logika PDH/PDL sama persis.
"""
from model.eksplorasi_ms.struktur import N as N_SWING, swing
from model.gradient_boosting import fitur as gbf

KOLOM = ["LK1_jarak_pw_terus", "LK2_jarak_pd_lama_terus", "LK3_equal_level", "LK4_klaster_terus",
         "LK5_jarak_likuiditas_balik", "LK6_asia_diambil"]
LOOKBACK_SWING = 120
SESI_LAMA = range(2, 11)         # D-2 .. D-10
TOL_EQUAL = 0.1                  # ATR
RADIUS_KLASTER = 1.0             # ATR
JAM_ASIA = {18, 19, 20, 21, 22, 23, 0, 1}


class Konteks:
    """Indeks sesi, minggu, dan swing untuk satu deret bar (dihitung sekali)."""

    def __init__(self, rows):
        self.bars = gbf.prepare_bars(rows)
        for i, b in enumerate(self.bars):
            if b["bar_idx"] != i:
                raise ValueError(f"bar_idx tidak berurutan di posisi {i}")
        self.sh, self.sl = swing(self.bars, N_SWING)
        self.sesi, self.minggu = {}, {}
        for i, b in enumerate(self.bars):
            self.sesi.setdefault(b["session_date"], [i, i])[1] = i
            self.minggu.setdefault(b["week_start"], [i, i])[1] = i
        self.urut_sesi = sorted(self.sesi)
        self.urut_minggu = sorted(self.minggu)


def _x(b, d, sisi):
    """Ekstrem bar yang dicerminkan: sisi +1 = ke arah tembus (high untuk d=+1), −1 = ke arah balik."""
    return d * (b["high"] if d * sisi == 1 else b["low"])


def _belum_lewat(K, x_level, d, dari, t):
    """True bila tidak ada bar dari..t yang ekstremnya (arah tembus) melewati x_level."""
    return all(_x(K.bars[i], d, 1) <= x_level for i in range(dari, t + 1))


def hitung(e, K):
    d, t = int(e["direction_d"]), int(e["decision_bar_idx"])
    if d not in (1, -1):
        raise ValueError(f"{e['event_id']}: d tidak dikenal")
    b = K.bars[t]
    atr, ent = float(e["atr14_h1"]), float(e["entry_price"])
    if abs(b["close"] - ent) > 1e-6:
        raise ValueError(f"{e['event_id']}: close bar keputusan != entry")
    xe, xl = d * ent, d * float(e["level_price"])
    sesi = b["session_date"]
    i_sesi = K.urut_sesi.index(sesi)
    out = {}

    # LK1: high/low minggu lalu di arah tembus, belum dilewati sejak minggu itu selesai
    i_mg = K.urut_minggu.index(b["week_start"])
    pw = None
    if i_mg >= 1:
        a, z = K.minggu[K.urut_minggu[i_mg - 1]]
        x_pw = max(_x(K.bars[i], d, 1) for i in range(a, z + 1))
        if x_pw > xe and _belum_lewat(K, x_pw, d, z + 1, t):
            pw = x_pw
    out["LK1_jarak_pw_terus"] = (pw - xe) / atr if pw is not None else ""

    # LK2 dan LK3: high/low harian D-2..D-10
    lama, equal = [], 0
    for k in SESI_LAMA:
        if i_sesi - k < 0:
            break
        a, z = K.sesi[K.urut_sesi[i_sesi - k]]
        x_d = max(_x(K.bars[i], d, 1) for i in range(a, z + 1))
        if abs(x_d - xl) / atr <= TOL_EQUAL:
            equal = 1
        if x_d > xe and _belum_lewat(K, x_d, d, z + 1, t):
            lama.append(x_d)
    out["LK2_jarak_pd_lama_terus"] = (min(lama) - xe) / atr if lama else ""
    out["LK3_equal_level"] = equal

    # swing H1 terkonfirmasi (j <= t − N) dalam 120 bar, belum dilewati, di dua sisi
    sw_terus, sw_balik = [], []
    for j in range(max(0, t - LOOKBACK_SWING), t - N_SWING + 1):
        for ada, sisi in ((K.sh[j], 1), (K.sl[j], -1)):
            if not ada:
                continue
            x_sw = d * (K.bars[j]["high"] if sisi == 1 else K.bars[j]["low"])
            if x_sw > xe and _belum_lewat(K, x_sw, d, j + 1, t):
                sw_terus.append(x_sw)
            elif x_sw < xe and all(_x(K.bars[i], d, -1) >= x_sw for i in range(j + 1, t + 1)):
                sw_balik.append(x_sw)

    # LK4: jumlah level likuiditas dalam 1 ATR di arah tembus
    semua = sw_terus + lama + ([pw] if pw is not None else [])
    out["LK4_klaster_terus"] = sum(1 for x in semua if (x - xe) / atr <= RADIUS_KLASTER)

    # LK5: likuiditas terdekat di sisi balik
    a_mg = K.minggu[b["week_start"]][0]
    x_mg = min(_x(K.bars[i], d, -1) for i in range(a_mg, t + 1))
    x_seberang = d * float(e["pdl"] if d == 1 else e["pdh"])
    balik = [x for x in sw_balik + [x_mg, x_seberang] if x < xe]
    out["LK5_jarak_likuiditas_balik"] = (xe - max(balik)) / atr if balik else ""

    # LK6: high/low Asia sesi berjalan sudah dilewati sebelum candle sentuhan
    a_s = K.sesi[sesi][0]
    asia = [i for i in range(a_s, t) if K.bars[i]["ny_hour"] in JAM_ASIA]
    if b["ny_hour"] in JAM_ASIA or not asia:
        out["LK6_asia_diambil"] = ""
    else:
        x_asia = max(_x(K.bars[i], d, 1) for i in asia)
        sesudah = range(asia[-1] + 1, t)
        out["LK6_asia_diambil"] = int(any(_x(K.bars[i], d, 1) > x_asia for i in sesudah))
    return out


def hitung_semua(events, rows):
    K = Konteks(rows)
    out = {}
    for e in events:
        if int(e["decision_bar_idx"]) >= len(K.bars):
            raise gbf.LookAheadError(f"{e['event_id']}: bar keputusan di luar data")
        out[e["event_id"]] = hitung(e, K)
    return out
