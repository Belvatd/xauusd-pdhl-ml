"""Fitur blok A dan blok F per event, point-in-time (`docs/RENCANA_EKSPLORASI_FVG.md` §3-4).

Bar dibaca lewat `PointInTime(bars, bar keputusan)`, sesi harian lewat `PointInTime(sesi, sesi
event − 1)`, sehingga hanya sesi yang sudah selesai yang terbaca. Uji pemotongan menghitung ulang
fitur dari bar yang dipotong dan menuntut hasil identik.
"""
import json
import math

from model.gradient_boosting import fitur as gbf
from model.gradient_boosting.fitur import PointInTime
from pdhl_data import common

from . import fvg
from .spesifikasi import (BOLEH_KOSONG, FITUR, K_ATR, LOOKBACK_D, LOOKBACK_H1, MOMENTUM_LAG,
                          STOP_ATR, TREN_SESI)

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


# ---------------------------------------------------------------- blok F
def fitur_jarak(view, dec, d, ent, atr):
    """F1, F2: jarak entry ke bibir terdekat FVG H1 fresh (dicek s.d. bar keputusan)."""
    rev, cont = [], []
    for z in fvg.zona_h1(view, dec - LOOKBACK_H1, dec):
        if fvg.masuk(view, z, z.akhir + 1, dec):
            continue
        x = d * ((z.lo if z.pol == -1 else z.hi) - ent) / atr
        (cont if x > 0 else rev).append(abs(x))
    f1 = min((x for x in rev if x <= K_ATR), default=None)
    f2 = min((x for x in cont if STOP_ATR < x <= K_ATR), default=None)
    return f1, f2


def fitur_isi(view, t, d, lvl):
    """F3, F4: FVG H1 fresh di luar level yang dimasuki candle sentuhan (kedalaman terbesar)."""
    tb, best = view[t], None
    for z in fvg.zona_h1(view, t - LOOKBACK_H1, t - 1):
        if d == 1 and not (z.pol == -1 and z.lo >= lvl):
            continue
        if d == -1 and not (z.pol == 1 and z.hi <= lvl):
            continue
        if fvg.masuk(view, z, z.akhir + 1, t - 1):
            continue
        if not (tb["high"] > z.lo if d == 1 else tb["low"] < z.hi):
            continue
        h = z.hi - z.lo
        dep = (tb["high"] - z.lo) / h if d == 1 else (z.hi - tb["low"]) / h
        pos = (tb["close"] - z.lo) / h if d == 1 else (z.hi - tb["close"]) / h
        if best is None or dep > best[0]:
            best = (dep, pos)
    return best if best else (None, None)


def level_dalam(view, zonas, t, d, lvl):
    """F5/F6: level di dalam (tegas) SIBI untuk PDH / BISI untuk PDL yang belum tertutup."""
    return int(any(z.pol == -d and z.lo < lvl < z.hi and not fvg.tertutup(view, z, z.akhir + 1, t - 1)
                   for z in zonas))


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
    close, ent = db["close"], _num(e, "entry_price")
    awal = t - (tb["bar_in_session"] - 1)
    extreme = tb["high"] if d == 1 else tb["low"]
    wick_d1 = (d1["high"] - max(d1["open"], d1["close"]) if d == 1
               else min(d1["open"], d1["close"]) - d1["low"])
    f13 = gbf.wick_penolakan(tb["open"], tb["high"], tb["low"], tb["close"], d)
    f1, f2 = fitur_jarak(view, dec, d, ent, atr)
    f3, f4 = fitur_isi(view, t, d, lvl)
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
        "F1_fvg_reversal": f1,
        "F2_fvg_cont_luar_stop": f2,
        "F3_kedalaman_isi": f3,
        "F4_posisi_close_zona": f4,
        "F5_level_dalam_fvg_h1": level_dalam(view, fvg.zona_h1(view, t - LOOKBACK_H1, t - 1),
                                             t, d, lvl),
        "F6_level_dalam_fvg_d": level_dalam(view, fvg.zona_d(sv, si - LOOKBACK_D, si - 1),
                                            t, d, lvl),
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
    """Hanya F1-F4 yang boleh kosong."""
    kosong = [(r["event_id"], c) for r in rows for c in FITUR
              if r[c] is None and c not in BOLEH_KOSONG]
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
def frekuensi(rows):
    """Porsi event dengan nilai terisi / bernilai 1 (deskriptif, tanpa label)."""
    n = len(rows)
    out = {"n": n}
    for c in ("F1_fvg_reversal", "F2_fvg_cont_luar_stop", "F3_kedalaman_isi"):
        out[c] = sum(r[c] is not None for r in rows)
    for c in ("F5_level_dalam_fvg_h1", "F6_level_dalam_fvg_d"):
        out[c] = sum(r[c] == 1 for r in rows)
    out["F1_dalam_target_2atr"] = sum(r["F1_fvg_reversal"] is not None
                                      and r["F1_fvg_reversal"] <= 2 for r in rows)
    return out


def median_k(events):
    v = sorted(float(e["atr14_d_prev"]) / float(e["atr14_h1"]) for e in events)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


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
    dev = [e for e in events if e["split"] == "dev"]
    recon = {"theta_b1": kunci.theta, "k_atr_spesifikasi": K_ATR,
             "k_atr_median_dev_dihitung": round(median_k(dev), 4),
             "frekuensi": {s: frekuensi([r for r in rows if r["split"] == s]) for s in SPLIT},
             "uji_pemotongan": pit, **sumber}
    for s in SPLIT:
        common.write_csv(paths_out / "data" / f"fitur_{s}.csv",
                         [r for r in rows if r["split"] == s], OUT_COLS)
    (paths_out / "output").mkdir(parents=True, exist_ok=True)
    (paths_out / "output" / "fitur_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False) + "\n")
    return recon


def ringkas(recon):
    f = recon["frekuensi"]["dev"]
    n = f["n"]
    pct = {k: f"{v} ({v / n:.1%})" for k, v in f.items() if k != "n"}
    lines = [f"Fitur: dev {n}, calib {recon['frekuensi']['calib']['n']}; K spesifikasi "
             f"{recon['k_atr_spesifikasi']}, median dev dihitung {recon['k_atr_median_dev_dihitung']}"]
    lines += [f"  {k}: {v}" for k, v in pct.items()]
    lines += [f"  uji pemotongan {r['cut_ts_ny']}: {r['n_event']} event, mismatch {r['mismatch']}"
              for r in recon["uji_pemotongan"]]
    return "\n".join(lines)
