"""Fitur blok MS (RENCANA_EKSPLORASI_MS.md Bagian 4) dan uji pemotongan. EKSPLORATIF.

Blok A disalin dari `eksplorasi_fvg/data/fitur_{dev,calib}.csv`; yang dihitung di sini hanya MS.
"""
import json

from model.gradient_boosting import fitur as gbf
from pdhl_data import common

from . import struktur as S

BLOK_MS = ["MS1_H4_arah_struktur", "MS1_D1_arah_struktur", "MS2_choch_terakhir", "MS3_umur_break",
           "MS4_bos_beruntun", "MS5_jarak_swing_terus", "MS6_jarak_swing_balik",
           "MS7_break_saat_sentuh", "MS8_sweep_saat_sentuh"]
BOLEH_KOSONG = frozenset(BLOK_MS[2:7])
KATEGORI_MS7 = ("tidak", "BOS", "CHoCH")
MS4_BATAS = 5
LOOKBACK_SWING = 120
SPLIT = ("dev", "calib")


def siapkan_bar(rows):
    bars = gbf.prepare_bars(rows)
    for i, b in enumerate(bars):
        if b["bar_idx"] != i:
            raise ValueError(f"bar_idx tidak berurutan di posisi {i}")
    return bars


class Struktur:
    """Status struktur H1/H4/D1 yang dihitung sekali untuk satu deret bar."""

    def __init__(self, bars):
        self.bars = bars
        self.sh, self.sl, self.breaks, self.status = S.jalankan(bars)
        self.tf = {tf: S.struktur_tf(bars, tf) for tf in S.TF}


def _jarak_swing(st, t, d, ent, atr):
    """(MS5, MS6): swing H1 terkonfirmasi (j <= t − N, dalam LOOKBACK) yang belum dilewati wick."""
    bars, terus, balik = st.bars, [], []
    maks_h = max(bars[i]["high"] for i in range(t - S.N + 1, t + 1))   # high/low sesudah j s.d. t
    min_l = min(bars[i]["low"] for i in range(t - S.N + 1, t + 1))
    for j in range(t - S.N, max(0, t - LOOKBACK_SWING) - 1, -1):
        for ada, sisi in ((st.sh[j], 1), (st.sl[j], -1)):
            if not ada:
                continue
            harga = bars[j]["high"] if sisi == 1 else bars[j]["low"]
            if (sisi == 1 and maks_h > harga) or (sisi == -1 and min_l < harga):
                continue        # sudah dilewati wick
            x = d * (harga - ent) / atr
            (terus if x > 0 else balik).append(abs(x))
        maks_h, min_l = max(maks_h, bars[j]["high"]), min(min_l, bars[j]["low"])
    return (min(terus) if terus else ""), (min(balik) if balik else "")


def hitung_fitur(e, st):
    d, t = int(e["direction_d"]), int(e["decision_bar_idx"])
    if t >= len(st.bars):
        raise gbf.LookAheadError(f"{e['event_id']}: bar keputusan di luar data")
    atr, ent = float(e["atr14_h1"]), float(e["entry_price"])
    if abs(st.bars[t]["close"] - ent) > 1e-9:
        raise ValueError(f"{e['event_id']}: entry tidak sama dengan close bar keputusan")
    out = {f"MS1_{tf}_arah_struktur": d * S.tren_tf(t, *st.tf[tf]) for tf in S.TF}
    lalu = st.breaks[:st.status[t]["n_break"]]
    if lalu:
        akhir = lalu[-1]
        k = 0
        for x in reversed(lalu):
            if x["arah"] != akhir["arah"]:
                break
            k += 1
        out.update(MS2_choch_terakhir=int(akhir["jenis"] == "CHoCH"), MS3_umur_break=t - akhir["t"],
                   MS4_bos_beruntun=max(-MS4_BATAS, min(MS4_BATAS, k * d * akhir["arah"])))
    else:
        out.update(MS2_choch_terakhir="", MS3_umur_break="", MS4_bos_beruntun="")
    out["MS5_jarak_swing_terus"], out["MS6_jarak_swing_balik"] = _jarak_swing(st, t, d, ent, atr)
    bb = st.status[t]["break_di_bar"]
    out["MS7_break_saat_sentuh"] = "tidak" if bb is None or bb["arah"] != d else bb["jenis"]
    sw = st.status[t]["sebelum"]["aktif_h" if d == 1 else "aktif_l"]
    b = st.bars[t]
    ekstrem = b["high"] if d == 1 else b["low"]
    out["MS8_sweep_saat_sentuh"] = int(sw is not None and d * (ekstrem - sw[1]) > 0
                                       and d * (b["close"] - sw[1]) <= 0)
    return out


def hitung_semua(events, bars):
    st = Struktur(bars)
    return {e["event_id"]: hitung_fitur(e, st) for e in events
            if common.parse_bool(e["is_valid"])}


def uji_pemotongan(events, bars, cuts, full):
    out = []
    for cut in cuts:
        sub = [e for e in events if int(e["decision_bar_idx"]) <= cut]
        part = hitung_semua(sub, bars[:cut + 1])
        bad = [k for k, v in part.items() if v != full[k]]
        out.append({"cut_bar_idx": cut, "n_event": len(part), "mismatch": len(bad),
                    "mismatch_ids": bad[:10]})
    return out


def gabung_blok_a(fitur_fvg_rows, ms, blok_a, meta):
    """Baris META + blok A + blok MS + b1_terpenuhi; urutan mengikuti berkas blok A."""
    if {r["event_id"] for r in fitur_fvg_rows} != set(ms):
        raise ValueError("event blok A dan blok MS tidak sama")
    return [{**{c: r[c] for c in meta + blok_a}, **ms[r["event_id"]],
             "b1_terpenuhi": r["b1_terpenuhi"]} for r in fitur_fvg_rows]


def frekuensi(rows):
    n = len(rows)
    out = {"n": n}
    for c in BLOK_MS:
        v = [r[c] for r in rows]
        isi = [x for x in v if x != ""]
        out[c] = {"terisi": len(isi)}
        if c == "MS7_break_saat_sentuh" or all(isinstance(x, int) for x in isi):
            out[c]["sebaran"] = {str(k): sum(1 for x in isi if x == k) for k in sorted(set(isi), key=str)}
        else:
            q = sorted(float(x) for x in isi)
            out[c]["median"] = q[len(q) // 2] if q else None
    return out


def run_fitur(paths_in, fvg_out, out, sumber):
    from model.eksplorasi_fvg.fitur import META
    from model.eksplorasi_fvg.spesifikasi import BLOK_A
    bars = siapkan_bar(common.load_model_csv(paths_in / "bars_devcalib.csv"))
    events = [e for s in SPLIT for e in common.load_model_csv(paths_in / f"events_{s}.csv")]
    full = hitung_semua(events, bars)
    pit = uji_pemotongan(events, bars, gbf.pilih_titik_potong(events, bars), full)
    if any(p["mismatch"] for p in pit):
        raise gbf.LookAheadError("uji pemotongan MS GAGAL")
    kol = META + BLOK_A + BLOK_MS + ["b1_terpenuhi"]
    (out / "data").mkdir(parents=True, exist_ok=True)
    recon = {"uji_pemotongan": pit, **sumber}
    for s in SPLIT:
        fv = common.load_model_csv(fvg_out / "data" / f"fitur_{s}.csv")
        rows = gabung_blok_a(fv, {k: v for k, v in full.items() if k in {r["event_id"] for r in fv}},
                             BLOK_A, META)
        for r in rows:
            for c in BLOK_MS:
                if r[c] == "" and c not in BOLEH_KOSONG:
                    raise ValueError(f"{r['event_id']}: {c} kosong")
        (out / "data" / f"fitur_ms_{s}.csv").write_text(common.csv_text(rows, kol), encoding="utf-8")
        recon[f"frekuensi_{s}"] = frekuensi(rows)
    (out / "output").mkdir(parents=True, exist_ok=True)
    (out / "output" / "fitur_ms_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False, default=str) + "\n")
    return recon
