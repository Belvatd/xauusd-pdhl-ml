"""Adendum Bagian 9: fitur FVG versi ya/tidak (F1b, F2b, F3b; F4 dibuang). PASCA-HOC, data dev saja.

F1b dihitung ulang point-in-time (batas = level seberang). F2b dan F3b diturunkan dari kolom F2/F3
yang sudah ada (terisi = 1). Blok A, F5, dan F6 disalin apa adanya. Walk-forward memakai fungsi
`ablation` yang sama tanpa perubahan.
"""
import json

from model.gradient_boosting import fitur as gbf
from model.gradient_boosting import pembanding
from model.gradient_boosting.fitur import PointInTime
from pdhl_data import common

from . import ablation, fitur, fvg
from .spesifikasi import BLOK_A, LOOKBACK_H1

BLOK_FB = ["F1b_fvg_sampai_level_seberang", "F2b_fvg_luar_stop", "F3b_sentuh_fvg",
           "F5_level_dalam_fvg_h1", "F6_level_dalam_fvg_d"]
HIMPUNAN_B = {"A": BLOK_A, "A+Fb": BLOK_A + BLOK_FB}
OUT_COLS = fitur.META + BLOK_A + BLOK_FB + ["b1_terpenuhi"]


def f1_biner(view, dec, d, ent, atr, seberang):
    """1 bila ada FVG H1 fresh dengan bibir terdekat di antara entry dan level seberang."""
    batas = d * (ent - seberang) / atr
    for z in fvg.zona_h1(view, dec - LOOKBACK_H1, dec):
        if fvg.masuk(view, z, z.akhir + 1, dec):
            continue
        x = d * ((z.lo if z.pol == -1 else z.hi) - ent) / atr
        if x <= 0 and -x <= batas:
            return 1
    return 0


def hitung_f1b(events, bars):
    out = {}
    for e in events:
        d, dec = int(e["direction_d"]), int(e["decision_bar_idx"])
        seberang = float(e["pdl"] if d == 1 else e["pdh"])
        out[e["event_id"]] = f1_biner(PointInTime(bars, dec), dec, d, float(e["entry_price"]),
                                      float(e["atr14_h1"]), seberang)
    return out


def uji_pemotongan(events, bars, cuts):
    full = hitung_f1b(events, bars)
    hasil = []
    for cut in cuts:
        sub = [e for e in events if int(e["decision_bar_idx"]) <= cut]
        part = hitung_f1b(sub, bars[:cut + 1])
        hasil.append({"cut_bar_idx": cut, "n_event": len(sub),
                      "mismatch": sum(part[k] != full[k] for k in part)})
    return hasil


def baris_biner(fitur_rows, f1b):
    rows = []
    for r in fitur_rows:
        rows.append({**{c: r[c] for c in fitur.META + BLOK_A + ["F5_level_dalam_fvg_h1",
                                                                  "F6_level_dalam_fvg_d",
                                                                  "b1_terpenuhi"]},
                     "F1b_fvg_sampai_level_seberang": f1b[r["event_id"]],
                     "F2b_fvg_luar_stop": int(r["F2_fvg_cont_luar_stop"] != ""),
                     "F3b_sentuh_fvg": int(r["F3_kedalaman_isi"] != "")})
    return rows


def laporan(hasil, put, imp, frek, label):
    a, b = hasil["A"], hasil["A+Fb"]
    L = [f"# Adendum FVG ya/tidak: A vs A+Fb, label {label} (PASCA-HOC, data dev)", "",
         "| Tahun | A | A+Fb | A+Fb − A |", "|---|---|---|---|"]
    for y in ablation.TAHUN:
        L.append(f"| {y} | {a['per_tahun'][y]:.4f} | {b['per_tahun'][y]:.4f} | "
                 f"{b['per_tahun'][y] - a['per_tahun'][y]:+.4f} |")
    L += [f"| Gabungan | {a['ll_oof']:.4f} | {b['ll_oof']:.4f} | {put['selisih_gabungan']:+.4f} |", "",
          f"Konfigurasi: A {a['terpilih']}, A+Fb {b['terpilih']}. A+Fb lebih baik pada {put['n']} dari "
          f"{len(ablation.TAHUN)} lipatan; blok Fb **{'membantu' if put['membantu'] else 'tidak membantu'}**.",
          "", f"B0 {a['banding']['gabungan']['ll_b0']:.4f}, B1 {a['banding']['gabungan']['ll_b1']:.4f}.",
          "", "Frekuensi (dev): " + ", ".join(f"{k} {v}" for k, v in frek.items()), "",
          "Porsi gain blok Fb: " + ", ".join(f"{c} {imp.get(c, 0):.1%}" for c in BLOK_FB), ""]
    return "\n".join(L)


def run(paths_in, out, paths_gb, kunci, label):
    fitur_rows = common.load_model_csv(out / "data" / "fitur_dev.csv")
    events = common.load_model_csv(paths_in / "events_dev.csv")
    bars = fitur.siapkan_bar(common.load_model_csv(paths_in / "bars_devcalib.csv"))
    f1b = hitung_f1b(events, bars)
    pit = uji_pemotongan(events, bars, gbf.pilih_titik_potong(events, bars))
    if any(p["mismatch"] for p in pit):
        raise gbf.LookAheadError("uji pemotongan F1b GAGAL")
    rows = baris_biner(fitur_rows, f1b)
    teks = common.csv_text(rows, OUT_COLS)
    (out / "data" / "fitur_biner_dev.csv").write_text(teks, encoding="utf-8")
    fr = common.load_model_csv(out / "data" / "fitur_biner_dev.csv")
    base = pembanding.gabung(fr, common.load_model_csv(paths_in / "labels_dev.csv"), kunci.theta)
    pemb = common.load_model_csv(paths_gb.data / "pembanding_oof_dev.csv")
    from model.gradient_boosting import walk_forward
    cfgs = walk_forward.konfigurasi_grid(kunci.teknis)
    hasil = {n: ablation.jalankan_himpunan(base, fr, cols, cfgs, kunci, pemb)
             for n, cols in HIMPUNAN_B.items()}
    put = ablation.putusan(hasil["A"], hasil["A+Fb"])
    imp = ablation.importance(hasil["A+Fb"], kunci)
    frek = {c: sum(int(r[c]) for r in fr) for c in BLOK_FB}
    teks_lap = laporan(hasil, put, imp, frek, label)
    recon = {"putusan": put, "importance_A+Fb": imp, "frekuensi_dev": frek, "uji_pemotongan": pit,
             **{n: {k: h[k] for k in ("terpilih", "ll_oof", "per_tahun", "banding")}
                for n, h in hasil.items()}}
    (out / "output").mkdir(parents=True, exist_ok=True)
    (out / "output" / "adendum_biner_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False, default=str) + "\n")
    (out / "output" / "laporan_adendum_biner.md").write_text(teks_lap)
    return recon, teks_lap
