"""Grup MT: reaksi M5 di jam sentuhan (RENCANA_SARING_FITUR_ARAH.md Bagian 4, definisi `70ad613`,
klarifikasi pelaksanaan `526df17`).

Bar M5 jam sentuhan = bar M5 dengan waktu UTC di [awal candle H1 sentuhan, +1 jam). Semuanya sudah
selesai saat candle sentuhan ditutup (titik keputusan). MT2 juga memakai bar M5 sebelum jam itu.
"""
import bisect
import csv
import datetime as dt

from model.gradient_boosting import fitur as gbf

KOLOM = ["MT1_menit_di_luar", "MT2_kecepatan_datang", "MT3_sweep_reclaim_m5", "MT4_close_m5_akhir",
         "MT5_posisi_menit_sentuh"]
BATAS = "2024-12-31"
MULAI = "2015-12-01"
MIN_BAR = 10
SUMBER = None


def muat_m5(path):
    waktu, bar = [], []
    with open(path, encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for r in rd:
            if not r or r[0][:10] < MULAI or r[0][:10] > BATAS:
                continue
            w = dt.datetime.strptime(r[0], "%Y-%m-%d %H:%M:%S")
            if waktu and w <= waktu[-1]:
                raise ValueError(f"M5 tidak berurutan di {r[0]}")
            waktu.append(w)
            bar.append(tuple(float(x) for x in r[1:5]))
    return waktu, bar


def hitung(e, ts_utc, waktu, bar):
    d = int(e["direction_d"])
    lvl, atr = float(e["level_price"]), float(e["atr14_h1"])
    awal = dt.datetime.strptime(ts_utc, "%Y-%m-%d %H:%M:%S")
    i0 = bisect.bisect_left(waktu, awal)
    i1 = bisect.bisect_left(waktu, awal + dt.timedelta(hours=1))
    kosong = {k: "" for k in KOLOM}
    if i1 - i0 < MIN_BAR:
        return kosong
    jam = range(i0, i1)
    ekstrem = (lambda k: bar[k][1]) if d == 1 else (lambda k: bar[k][2])
    tembus = [k for k in jam if d * (ekstrem(k) - lvl) >= 0]
    if not tembus:
        return kosong                      # feed M5 tidak menyentuh level di jam ini
    k0 = tembus[0]
    luar = [d * (bar[k][3] - lvl) > 0 for k in jam]
    reclaim = int(any(luar[a] and not luar[b] for a in range(len(luar)) for b in range(a + 1, len(luar))))
    mt2 = d * (bar[k0 - 1][3] - bar[k0 - 4][3]) / atr if k0 >= 4 else ""
    return {"MT1_menit_di_luar": 5 * sum(luar), "MT2_kecepatan_datang": mt2,
            "MT3_sweep_reclaim_m5": reclaim, "MT4_close_m5_akhir": d * (bar[i1 - 1][3] - lvl) / atr,
            "MT5_posisi_menit_sentuh": waktu[k0].minute}


def hitung_semua(events, rows):
    if SUMBER is None:
        raise SystemExit("berkas M5 belum diberikan (--m5)")
    if not hasattr(hitung_semua, "_m5"):
        hitung_semua._m5 = muat_m5(SUMBER)
    waktu, bar = hitung_semua._m5
    out = {}
    for e in events:
        t = int(e["decision_bar_idx"])
        if t >= len(rows):
            raise gbf.LookAheadError(f"{e['event_id']}: bar keputusan di luar data")
        if abs(float(rows[t]["close"]) - float(e["entry_price"])) > 1e-6:
            raise ValueError(f"{e['event_id']}: close bar keputusan != entry")
        # hitung() hanya membaca indeks < bisect(awal candle sentuhan + 1 jam), yaitu bar M5 yang
        # sudah selesai saat candle sentuhan ditutup
        out[e["event_id"]] = hitung(e, rows[t]["ts_utc"], waktu, bar)
    return out
