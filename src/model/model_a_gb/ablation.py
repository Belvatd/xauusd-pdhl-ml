"""Walk-forward LightGBM model A (17 fitur blok A). EKSPLORATIF.

Grid, parameter teknis, lipatan (validasi 2019-2023, latih berjangkar dengan purging), dan aturan
pemilihan konfigurasi sama dengan GB tesis (`model.gradient_boosting.walk_forward`). Hanya data dev
yang dimuat. Nama modul dan berkas keluaran (`ablation_*`) dipertahankan supaya run yang sudah ada
tetap terbaca.
"""
import datetime as dt
import json
import math

from model.gradient_boosting import pembanding, walk_forward
from pdhl_data import common
from pdhl_data.common import CLASSES

from .spesifikasi import HIMPUNAN, KATEGORI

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
            raise ValueError(f"{row['event_id']}: {c} kosong")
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


def _f(x):
    return f"{x:.4f}"


def _d(x):
    return f"{x:+.4f}"


def laporan(hasil, imp, acuan_tesis):
    a = hasil["A"]
    g = a["banding"]["gabungan"]
    L = ["# Walk-Forward Model A (EKSPLORATIF)", "",
         "Spesifikasi: `docs/RENCANA_EKSPLORASI_FVG.md`. Data pengembangan 2016–2023, validasi "
         "2019–2023, grid dan aturan GB tesis. Probabilitas tidak dikalibrasi.", "",
         "## 1. Log loss OOF per lipatan (konfigurasi terpilih)", "",
         "| Tahun | Log loss |", "|---|---|"]
    L += [f"| {y} | {_f(a['per_tahun'][y])} |" for y in TAHUN]
    L += [f"| **Gabungan** | {_f(a['ll_oof'])} |", "",
          f"Konfigurasi terpilih: {a['terpilih']}.", "",
          "## 2. Terhadap pembanding (gabungan OOF)", "",
          "| Log loss | B0 | B1 | − B0 | − B1 |", "|---|---|---|---|---|",
          f"| {_f(g['ll_model'])} | {_f(g['ll_b0'])} | {_f(g['ll_b1'])} | {_d(g['D_b0'])} | "
          f"{_d(g['D_b1'])} |"]
    if acuan_tesis:
        L += ["", f"Acuan: GB tesis (15 fitur, {acuan_tesis['id']}) log loss OOF "
              f"{_f(acuan_tesis['ll'])}."]
    L += ["", "## 3. Porsi gain (dilatih pada seluruh dev, deskriptif)", "",
          "| Kolom | Porsi gain |", "|---|---|"]
    L += [f"| {c} | {v:.1%} |" for c, v in sorted(imp.items(), key=lambda kv: -kv[1])]
    return "\n".join(L + [""])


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
    imp = importance(hasil["A"], kunci, latih)
    teks = laporan(hasil, imp, _acuan_tesis(paths_gb))
    recon = {"importance_A": imp, "acuan_tesis": _acuan_tesis(paths_gb),
             **{n: {k: h[k] for k in ("kolom", "skor", "terpilih", "seri", "ll_oof", "per_tahun",
                                      "banding")} for n, h in hasil.items()},
             "sumber_sha256_fitur": common.sha256_file(fp), **sumber}
    for n, h in hasil.items():
        common.write_csv(paths_out / "data" / f"oof_{n}.csv", h["oof"],
                         walk_forward.OOF_COLS)
    (paths_out / "output").mkdir(parents=True, exist_ok=True)
    (paths_out / "output" / "ablation_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False, default=str) + "\n")
    (paths_out / "output" / "laporan_ablation.md").write_text(teks)
    return recon


def ringkas(recon):
    g = recon["A"]["banding"]["gabungan"]
    return (f"A: {recon['A']['terpilih']} log loss {recon['A']['ll_oof']:.4f} "
            f"(B0 {g['ll_b0']:.4f}, B1 {g['ll_b1']:.4f})")
