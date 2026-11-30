"""Ablation walk-forward LightGBM: model A (blok A) vs A+F (blok A + FVG). EKSPLORATIF.

Grid, parameter teknis, lipatan (validasi 2019-2023, latih berjangkar dengan purging), dan aturan
pemilihan konfigurasi sama dengan GB tesis (`model.gradient_boosting.walk_forward`). Setiap
himpunan memilih konfigurasinya sendiri. Aturan bacaan (ditetapkan sebelum dihitung): blok F
"membantu" bila log loss OOF A+F lebih kecil daripada A pada >= MIN_LIPATAN_MEMBANTU lipatan.

Bedanya dengan GB tesis hanya pada encoding: F1-F4 boleh kosong dan diteruskan sebagai NaN
(LightGBM menangani nilai hilang). Hanya data dev yang dimuat.
"""
import datetime as dt
import json
import math

from model.gradient_boosting import pembanding, walk_forward
from pdhl_data import common
from pdhl_data.common import CLASSES

from .spesifikasi import BOLEH_KOSONG, HIMPUNAN, KATEGORI, MIN_LIPATAN_MEMBANTU

TAHUN = walk_forward.TAHUN_VALIDASI


def kolom(cols):
    out = []
    for c in cols:
        out += [f"{c}={v}" for v in KATEGORI[c]] if c in KATEGORI else [c]
    return out


def encode(row, cols):
    out = []
    for c in cols:
        v = row[c]
        if c in KATEGORI:
            if v not in KATEGORI[c]:
                raise ValueError(f"{c}: kategori tidak dikenal {v!r}")
            out += [1.0 if v == k else 0.0 for k in KATEGORI[c]]
        elif v in ("", None):
            if c not in BOLEH_KOSONG:
                raise ValueError(f"{row['event_id']}: {c} kosong")
            out.append(math.nan)
        else:
            x = float(v)
            if not math.isfinite(x):
                raise ValueError(f"{row['event_id']}: {c} tidak berhingga")
            out.append(x)
    return out


def _rerata(xs):
    return sum(xs) / len(xs)


def jalankan_himpunan(base, fitur_rows, cols, cfgs, kunci, pembanding_rows,
                      latih=walk_forward.latih_lgbm, prediksi=walk_forward.prediksi_lgbm):
    rows = [{**r, "x": encode(f, cols)} for r, f in zip(base, fitur_rows)]
    oof, _ = walk_forward.walk_forward_model(rows, cfgs, kunci.teknis, TAHUN, kunci.clip,
                                             latih=latih, prediksi=prediksi)
    skor = walk_forward.skor_konfigurasi(oof, cfgs)
    pil = walk_forward.ringkasan_pemilihan(skor, cfgs, kunci.toleransi_seri)
    cid = pil["terpilih"]["id"]
    oof_t = [r for r in oof if r["konfigurasi"] == cid]
    per_tahun = {y: _rerata([r["ll"] for r in oof_t if r["tahun_validasi"] == y]) for y in TAHUN}
    return {"kolom": kolom(cols), "skor": skor, "terpilih": cid, "seri": pil["seri"],
            "ll_oof": skor[cid], "per_tahun": per_tahun,
            "banding": walk_forward.banding_pembanding(oof_t, pembanding_rows),
            "rows": rows, "oof": oof_t, "cfg": pil["terpilih"]}


def importance(hasil, kunci, latih=walk_forward.latih_lgbm):
    """Porsi gain per kolom, model terpilih dilatih pada semua dev (dengan purging ke 2024)."""
    data, _ = pembanding.data_latih(hasil["rows"], dt.date(TAHUN[-1] + 1, 1, 1))
    model = latih([r["x"] for r in data], [CLASSES.index(r["label"]) for r in data],
                  hasil["cfg"], kunci.teknis)
    gain = [float(g) for g in model.feature_importance(importance_type="gain")]
    tot = sum(gain) or 1.0
    return {c: g / tot for c, g in zip(hasil["kolom"], gain)}


def putusan(a, af):
    lebih_baik = [y for y in TAHUN if af["per_tahun"][y] < a["per_tahun"][y]]
    return {"lipatan_A+F_lebih_baik": lebih_baik, "n": len(lebih_baik),
            "syarat": MIN_LIPATAN_MEMBANTU, "membantu": len(lebih_baik) >= MIN_LIPATAN_MEMBANTU,
            "selisih_gabungan": af["ll_oof"] - a["ll_oof"]}


def _f(x):
    return f"{x:.4f}"


def _d(x):
    return f"{x:+.4f}"


def laporan(hasil, put, imp, acuan_tesis):
    a, af = hasil["A"], hasil["A+F"]
    L = ["# Ablation Walk-Forward: Blok A vs A+F (EKSPLORATIF)", "",
         "Spesifikasi: `docs/RENCANA_EKSPLORASI_FVG.md`. Data pengembangan 2016–2023, label 2/1/8, "
         "validasi 2019–2023, grid dan aturan GB tesis. Probabilitas tidak dikalibrasi.", "",
         "## 1. Log loss OOF per lipatan (konfigurasi terpilih masing-masing)", "",
         "| Tahun | A | A+F | A+F − A |", "|---|---|---|---|"]
    for y in TAHUN:
        L.append(f"| {y} | {_f(a['per_tahun'][y])} | {_f(af['per_tahun'][y])} | "
                 f"{_d(af['per_tahun'][y] - a['per_tahun'][y])} |")
    L += [f"| **Gabungan** | {_f(a['ll_oof'])} | {_f(af['ll_oof'])} | {_d(put['selisih_gabungan'])} |",
          "", f"Konfigurasi terpilih: A = {a['terpilih']}, A+F = {af['terpilih']}.", "",
          f"**Bacaan aturan:** A+F lebih baik pada {put['n']} dari {len(TAHUN)} lipatan "
          f"({', '.join(map(str, put['lipatan_A+F_lebih_baik'])) or '–'}); syarat ≥ {put['syarat']}. "
          f"Blok F **{'membantu' if put['membantu'] else 'tidak membantu'}** menurut aturan.", "",
          "## 2. Terhadap pembanding (gabungan OOF)", "",
          "| Himpunan | Log loss | B0 | B1 | − B0 | − B1 |", "|---|---|---|---|---|---|"]
    for nama in ("A", "A+F"):
        g = hasil[nama]["banding"]["gabungan"]
        L.append(f"| {nama} | {_f(g['ll_model'])} | {_f(g['ll_b0'])} | {_f(g['ll_b1'])} | "
                 f"{_d(g['D_b0'])} | {_d(g['D_b1'])} |")
    if acuan_tesis:
        L += ["", f"Acuan: GB tesis (15 fitur, {acuan_tesis['id']}) log loss OOF "
              f"{_f(acuan_tesis['ll'])}."]
    L += ["", "## 3. Porsi gain model A+F (dilatih pada seluruh dev, deskriptif)", "",
          "| Kolom | Porsi gain |", "|---|---|"]
    for c, g in sorted(imp.items(), key=lambda kv: -kv[1]):
        L.append(f"| {c} | {g:.1%} |")
    blok_f = sum(g for c, g in imp.items() if c[:1] == "F")
    L += ["", f"Total porsi gain blok F: {blok_f:.1%}.", ""]
    return "\n".join(L)


def _acuan_tesis(paths_gb):
    p = paths_gb.output / "walk_forward_rekonsiliasi.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return {"id": r["terpilih"]["id"], "ll": r["skor"][r["terpilih"]["id"]]}


def run_ablation(paths_in, paths_out, paths_gb, kunci, sumber, cfgs=None,
                 latih=walk_forward.latih_lgbm, prediksi=walk_forward.prediksi_lgbm):
    fp, lp = paths_out / "data" / "fitur_dev.csv", paths_in / "labels_dev.csv"
    pp = paths_gb.data / "pembanding_oof_dev.csv"
    for p in (fp, pp):
        if not p.exists():
            raise FileNotFoundError(f"{p} belum ada")
    fitur_rows = common.load_model_csv(fp)
    base = pembanding.gabung(fitur_rows, common.load_model_csv(lp), kunci.theta)
    pemb = common.load_model_csv(pp)
    cfgs = cfgs or walk_forward.konfigurasi_grid(kunci.teknis)
    hasil = {n: jalankan_himpunan(base, fitur_rows, cols, cfgs, kunci, pemb, latih, prediksi)
             for n, cols in HIMPUNAN.items()}
    put = putusan(hasil["A"], hasil["A+F"])
    imp = importance(hasil["A+F"], kunci, latih)
    teks = laporan(hasil, put, imp, _acuan_tesis(paths_gb))
    recon = {"putusan": put, "importance_A+F": imp, "acuan_tesis": _acuan_tesis(paths_gb),
             **{n: {k: h[k] for k in ("kolom", "skor", "terpilih", "seri", "ll_oof", "per_tahun",
                                      "banding")} for n, h in hasil.items()},
             "sumber_sha256_fitur": common.sha256_file(fp), **sumber}
    for n, h in hasil.items():
        common.write_csv(paths_out / "data" / f"oof_{n.replace('+', '')}.csv", h["oof"],
                         walk_forward.OOF_COLS)
    (paths_out / "output").mkdir(parents=True, exist_ok=True)
    (paths_out / "output" / "ablation_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False, default=str) + "\n")
    (paths_out / "output" / "laporan_ablation.md").write_text(teks)
    return recon


def ringkas(recon):
    p = recon["putusan"]
    return (f"A: {recon['A']['terpilih']} log loss {recon['A']['ll_oof']:.4f} | "
            f"A+F: {recon['A+F']['terpilih']} log loss {recon['A+F']['ll_oof']:.4f} | "
            f"A+F lebih baik {p['n']}/{len(TAHUN)} lipatan -> "
            f"{'membantu' if p['membantu'] else 'tidak membantu'}")
