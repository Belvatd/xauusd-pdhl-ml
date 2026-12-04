"""Fitur blok A (17 fitur model A) per event, point-in-time (`docs/RENCANA_EKSPLORASI_FVG.md` §4).

Bar dibaca lewat `PointInTime(bars, bar keputusan)`, sesi harian lewat `PointInTime(sesi, sesi
event − 1)`, sehingga hanya sesi yang sudah selesai yang terbaca. Uji pemotongan menghitung ulang
fitur dari bar yang dipotong dan menuntut hasil identik.
"""
import json
import math

from model.gradient_boosting import fitur as gbf
from model.gradient_boosting.fitur import PointInTime
from pdhl_data import common

from .spesifikasi import FITUR, MOMENTUM_LAG, TREN_SESI

SPLIT = ("dev", "calib")
META = ["event_id", "split", "session_date", "level_type", "direction_d", "decision_bar_idx"]
OUT_COLS = META + FITUR + ["b1_terpenuhi"]


# ---------------------------------------------------------------- persiapan
def _jam(raw):
    return float(raw) if raw not in ("", None) else 0.0


def siapkan_bar(rows):
    """Bar GB (`prepare_bars`) ditambah hours_since_prev (kosong pada bar pertama = 0)."""
    bars = gbf.prepare_bars(rows)
    return [{**b, "hours_since_prev": _jam(r["hours_since_prev"])} for b, r in zip(bars, rows)]


def siapkan_sesi(rows, bars):
    """Rekap sesi dari sessions_devcalib.csv; dicek terhadap bar H1."""
    out = []
    for r in rows:
        s = {"session_date": r["session_date"], "first_bar_idx": int(r["first_bar_idx"]),
             "last_bar_idx": int(r["last_bar_idx"]),
             **{k: float(r[f"s_{k}"]) for k in ("open", "high", "low", "close")},
             "atr14_d": float(r["atr14_d"]) if r["atr14_d"] not in ("", None) else None}
        if out and s["session_date"] <= out[-1]["session_date"]:
            raise ValueError(f"sesi {s['session_date']}: tidak berurutan")
        f, l = s["first_bar_idx"], s["last_bar_idx"]
        if not (0 <= f <= l < len(bars)) or bars[f]["session_date"] != s["session_date"] \
                or bars[l]["session_date"] != s["session_date"]:
            raise ValueError(f"sesi {s['session_date']}: indeks bar tidak cocok dengan bar H1")
        out.append(s)
    return out


# ---------------------------------------------------------------- per event
def _num(e, key):
    return gbf._num(e, key)


def hitung_fitur(e, bars, sesi, pos_sesi, theta):
    d = int(e["direction_d"])
    if (e["level_type"], d) not in (("PDH", 1), ("PDL", -1)):
        raise ValueError(f"{e['event_id']}: level_type dan direction_d tidak cocok")
    t, dec = int(e["touch_bar_idx"]), int(e["decision_bar_idx"])
    if not 0 <= t <= dec:
        raise ValueError(f"{e['event_id']}: touch_bar_idx harus <= decision_bar_idx")
    view = PointInTime(bars, dec)
    tb, db = view[t], view[dec]
    gbf._cek_event(e, view, tb, db, d)
    si = pos_sesi[e["session_date"]]
    if si < TREN_SESI + 1:
        raise ValueError(f"{e['event_id']}: riwayat sesi tidak cukup")
    sv = PointInTime(sesi, si - 1)
    d1 = sv[si - 1]
    lvl, atr, atr_d = _num(e, "level_price"), db["atr14_h1"], gbf._atr_harian(e)
    pdh, pdl = _num(e, "pdh"), _num(e, "pdl")
    if not (gbf._same(d1["high"], pdh) and gbf._same(d1["low"], pdl)):
        raise ValueError(f"{e['event_id']}: PDH/PDL tidak sama dengan high/low sesi sebelumnya")
    rng_d1 = d1["high"] - d1["low"]
    if not (atr > 0 and atr_d > 0 and rng_d1 > 0):
        raise ValueError(f"{e['event_id']}: ATR atau rentang D-1 harus > 0")
    close = db["close"]
    awal = t - (tb["bar_in_session"] - 1)
    extreme = tb["high"] if d == 1 else tb["low"]
    wick_d1 = (d1["high"] - max(d1["open"], d1["close"]) if d == 1
               else min(d1["open"], d1["close"]) - d1["low"])
    f13 = gbf.wick_penolakan(tb["open"], tb["high"], tb["low"], tb["close"], d)
    return {
        **{c: e[c] for c in META},
        "f01_jenis_level": 1 if d == 1 else 0,
        "c1_body_sentuhan": d * (tb["close"] - tb["open"]) / atr,
        "c2_rentang_sentuhan": (tb["high"] - tb["low"]) / atr,
        "f13_wick_penolakan": f13,
        "f10_penetrasi": d * (extreme - lvl) / atr,
        "f09_posisi_close": d * (tb["close"] - lvl) / atr,
        "f03_jarak_level_open_sesi": d * (lvl - _num(e, "session_open")) / atr,
        "f06_rezim_volatilitas": gbf._rezim_volatilitas(view, dec, atr),
        "f07_momentum_pendekatan": (d * (close - view[dec - MOMENTUM_LAG]["close"]) / atr
                                    if dec >= MOMENTUM_LAG else None),
        "d1_body_d1": d * (d1["close"] - d1["open"]) / rng_d1,
        "d2_wick_d1": wick_d1 / rng_d1,
        "f02_rentang_hari_sebelumnya": (pdh - pdl) / atr_d,
        "a1_tren_harian_5": d * (d1["close"] - sv[si - 1 - TREN_SESI]["close"]) / atr_d,
        "a6_seberang_tersentuh": int(any(view[k]["low"] <= pdl if d == 1 else view[k]["high"] >= pdh
                                         for k in range(awal, t))),
        "f04_sesi": gbf.sesi(tb["ny_hour"]),
        "f05_hari": gbf.hari(e["session_date"]),
        "f08_waktu_sejak_open_sesi": tb["bar_in_session"],
        "b1_terpenuhi": gbf.b1_terpenuhi(f13, theta),
    }


def hitung_semua(events, bars, sesi, theta):
    common.assert_no_test_data(events, source="events")
    common.assert_no_test_data(bars, source="bars")
    common.assert_no_test_data(sesi, source="sesi")
    if any(b["bar_idx"] != i for i, b in enumerate(bars)):
        raise ValueError("bar harus prefiks bar_idx yang kontinu (indeks list = bar_idx)")
    for e in events:
        if e["split"] not in SPLIT or e["split"] != common.split_of(e["session_date"]):
            raise common.TestDataLeak(f"{e['event_id']}: split {e['split']} tidak boleh dihitung")
    pos = {s["session_date"]: i for i, s in enumerate(sesi)}
    return [hitung_fitur(e, bars, sesi, pos, theta) for e in events]


def cek_kosong(rows):
    """Tidak ada fitur yang boleh kosong atau tidak berhingga."""
    kosong = [(r["event_id"], c) for r in rows for c in FITUR if r[c] is None]
    if kosong:
        raise ValueError(f"{len(kosong)} nilai fitur kosong, mis. {kosong[:5]}")
    tak_hingga = [(r["event_id"], c) for r in rows for c in FITUR
                  if isinstance(r[c], float) and not math.isfinite(r[c])]
    if tak_hingga:
        raise ValueError(f"nilai tidak berhingga: {tak_hingga[:5]}")


def uji_pemotongan(events, bars, sesi, cuts, theta):
    """Hitung ulang dari bar[:cut+1]; event dengan keputusan <= cut harus identik."""
    full = {r["event_id"]: r for r in hitung_semua(events, bars, sesi, theta)}
    out = []
    for cut in cuts:
        sub = [e for e in events if int(e["decision_bar_idx"]) <= cut]
        rows = hitung_semua(sub, bars[:cut + 1], sesi, theta)
        bad = [r["event_id"] for r in rows if r != full[r["event_id"]]]
        out.append({"cut_bar_idx": cut, "cut_ts_ny": bars[cut]["ts_ny"], "n_event": len(rows),
                    "mismatch": len(bad), "mismatch_ids": bad[:10]})
    return out


# ---------------------------------------------------------------- ringkasan
def run_fitur(paths_in, paths_out, kunci, sumber):
    """Fitur dev+calib, uji pemotongan, tulis CSV dan rekonsiliasi. Mengembalikan rekonsiliasi."""
    bar_rows = common.load_model_csv(paths_in / "bars_devcalib.csv")
    bars = siapkan_bar(bar_rows)
    sesi = siapkan_sesi(common.load_model_csv(paths_in / "sessions_devcalib.csv"), bars)
    events = [e for s in SPLIT for e in common.load_model_csv(paths_in / f"events_{s}.csv")]
    rows = hitung_semua(events, bars, sesi, kunci.theta)
    cek_kosong(rows)
    cuts = gbf.pilih_titik_potong(events, bars)
    pit = uji_pemotongan(events, bars, sesi, cuts, kunci.theta)
    if any(r["mismatch"] for r in pit):
        raise gbf.LookAheadError("uji pemotongan GAGAL: ada fitur yang memakai data sesudah keputusan")
    recon = {"theta_b1": kunci.theta,
             "n_event": {s: sum(r["split"] == s for r in rows) for s in SPLIT},
             "uji_pemotongan": pit, **sumber}
    for s in SPLIT:
        common.write_csv(paths_out / "data" / f"fitur_{s}.csv",
                         [r for r in rows if r["split"] == s], OUT_COLS)
    (paths_out / "output").mkdir(parents=True, exist_ok=True)
    (paths_out / "output" / "fitur_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False) + "\n")
    return recon


def ringkas(recon):
    n = recon["n_event"]
    lines = [f"Fitur: dev {n['dev']}, calib {n['calib']}"]
    lines += [f"  uji pemotongan {r['cut_ts_ny']}: {r['n_event']} event, mismatch {r['mismatch']}"
              for r in recon["uji_pemotongan"]]
    return "\n".join(lines)
