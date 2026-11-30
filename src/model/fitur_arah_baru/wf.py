"""Grup WF: waktu fixing emas London (RENCANA_SARING_FITUR_ARAH.md Bagian 4, definisi `70ad613`,
klarifikasi pelaksanaan `1de5146`).

Fixing 10.30 dan 15.00 London dikonversi ke waktu New York pada tanggal kalender NY candle sentuhan.
Hanya waktu candle sentuhan yang dipakai (tidak ada data harga), sehingga point-in-time.
"""
import datetime as dt
from zoneinfo import ZoneInfo

KOLOM = ["WF1_jam_fix", "WF2_jam_ke_fix"]
LONDON, NY = ZoneInfo("Europe/London"), ZoneInfo("America/New_York")
FIX = (dt.time(10, 30), dt.time(15, 0))


def fix_ny(tanggal):
    """Waktu fixing (naif, waktu lokal NY) untuk tanggal kalender `tanggal`."""
    return [dt.datetime.combine(tanggal, f, tzinfo=LONDON).astimezone(NY).replace(tzinfo=None)
            for f in FIX]


def hitung(e, bar):
    awal = dt.datetime.strptime(bar["ts_ny"], "%Y-%m-%d %H:%M:%S")
    tutup = awal + dt.timedelta(hours=1)
    fx = fix_ny(awal.date())
    sisa = [f for f in fx if f >= tutup]
    return {"WF1_jam_fix": int(any(awal <= f < tutup for f in fx)),
            "WF2_jam_ke_fix": (min(sisa) - tutup).total_seconds() / 3600 if sisa else ""}
