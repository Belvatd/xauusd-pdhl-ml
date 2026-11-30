"""Ablation walk-forward A vs A+MS (RENCANA_EKSPLORASI_MS.md Bagian 6 butir 5). EKSPLORATIF.

Grid, lipatan, purging, dan aturan pemilihan konfigurasi sama dengan GB tesis dan eksplorasi FVG.
Bedanya hanya pada encoding: MS7 kategori (one-hot), MS2–MS6 boleh kosong (NaN). Blok MS membantu
bila log loss OOF A+MS < A pada >= 3 dari 5 lipatan.
"""
import json
import math

from model.eksplorasi_fvg import ablation as abl_fvg
from model.eksplorasi_fvg.spesifikasi import BLOK_A, KATEGORI as KATEGORI_A
from model.gradient_boosting import pembanding, walk_forward
from pdhl_data import common
from pdhl_data.common import CLASSES

from .fitur import BLOK_MS, BOLEH_KOSONG, KATEGORI_MS7

TAHUN = walk_forward.TAHUN_VALIDASI
KATEGORI = {**KATEGORI_A, "MS7_break_saat_sentuh": KATEGORI_MS7}
HIMPUNAN = {"A": BLOK_A, "A+MS": BLOK_A + BLOK_MS}
MIN_LIPATAN_MEMBANTU = 3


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
                raise ValueError(f"{row['event_id']}: {c} kategori tidak dikenal {v!r}")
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


def jalankan_himpunan(base, fitur_rows, cols, cfgs, kunci, pemb, latih=walk_forward.latih_lgbm,
                      prediksi=walk_forward.prediksi_lgbm):
    rows = [{**r, "x": encode(f, cols)} for r, f in zip(base, fitur_rows)]
    oof, _ = walk_forward.walk_forward_model(rows, cfgs, kunci.teknis, TAHUN, kunci.clip,
                                             latih=latih, prediksi=prediksi)
    skor = walk_forward.skor_konfigurasi(oof, cfgs)
    pil = walk_forward.ringkasan_pemilihan(skor, cfgs, kunci.toleransi_seri)
    cid = pil["terpilih"]["id"]
    oof_t = [r for r in oof if r["konfigurasi"] == cid]
    per_tahun = {y: sum(r["ll"] for r in oof_t if r["tahun_validasi"] == y)
                 / sum(1 for r in oof_t if r["tahun_validasi"] == y) for y in TAHUN}
    return {"kolom": kolom(cols), "skor": skor, "terpilih": cid, "seri": pil["seri"],
            "ll_oof": skor[cid], "per_tahun": per_tahun,
            "banding": walk_forward.banding_pembanding(oof_t, pemb),
            "rows": rows, "oof": oof_t, "cfg": pil["terpilih"]}


def auc(skor, pos):
    pas = sorted(zip(skor, pos))
    n1 = sum(pos)
    n0 = len(pos) - n1
    i, jum = 0, 0.0
    while i < len(pas):
        j = i
        while j < len(pas) and pas[j][0] == pas[i][0]:
            j += 1
        jum += (i + 1 + j) / 2 * sum(1 for k in range(i, j) if pas[k][1])
        i = j
    return (jum - n1 * (n1 + 1) / 2) / (n1 * n0)


def daya_beda(oof):
    p = [(float(r["p_rev"]), float(r["p_cont"]), float(r["p_net"]), r["label"]) for r in oof]
    arah = [(a / (a + b), y == "Reversal") for a, b, _, y in p if y != "Netral"]
    return {"auc_arah": auc([s for s, _ in arah], [y for _, y in arah]),
            "auc_netral": auc([n for _, _, n, _ in p], [y == "Netral" for *_, y in p])}


def putusan(a, ms):
    lebih = [y for y in TAHUN if ms["per_tahun"][y] < a["per_tahun"][y]]
    return {"lipatan_A+MS_lebih_baik": lebih, "n": len(lebih), "syarat": MIN_LIPATAN_MEMBANTU,
            "membantu": len(lebih) >= MIN_LIPATAN_MEMBANTU,
            "selisih_gabungan": ms["ll_oof"] - a["ll_oof"]}


def laporan(hasil, put, imp, db, acuan_fvg):
    a, m = hasil["A"], hasil["A+MS"]
    f = lambda x: f"{x:.4f}"  # noqa: E731
    L = ["# Ablation Walk-Forward: Blok A vs A+MS (EKSPLORATIF)", "",
         "Spesifikasi: `docs/RENCANA_EKSPLORASI_MS.md`. Dev 2016–2023, label 2/1/8, validasi "
         "2019–2023, grid dan aturan GB tesis. Probabilitas tidak dikalibrasi.", "",
         "| Tahun | A | A+MS | A+MS − A |", "|---|---|---|---|"]
    for y in TAHUN:
        L.append(f"| {y} | {f(a['per_tahun'][y])} | {f(m['per_tahun'][y])} | "
                 f"{m['per_tahun'][y] - a['per_tahun'][y]:+.4f} |")
    L += [f"| Gabungan | {f(a['ll_oof'])} | {f(m['ll_oof'])} | {put['selisih_gabungan']:+.4f} |", "",
          f"Konfigurasi: A {a['terpilih']}, A+MS {m['terpilih']}. A+MS lebih baik pada {put['n']} dari "
          f"{len(TAHUN)} lipatan; blok MS **{'membantu' if put['membantu'] else 'tidak membantu'}**.",
          "", f"Cek reproduksi: log loss A eksplorasi FVG {f(acuan_fvg)}.", "",
          "| Himpunan | B0 | B1 | AUC arah | AUC Netral |", "|---|---|---|---|---|"]
    for n, h in hasil.items():
        g = h["banding"]["gabungan"]
        L.append(f"| {n} | {f(g['ll_b0'])} | {f(g['ll_b1'])} | {db[n]['auc_arah']:.3f} | "
                 f"{db[n]['auc_netral']:.3f} |")
    L += ["", "Porsi gain A+MS (dilatih pada seluruh dev):", "", "| Kolom | Porsi |", "|---|---|"]
    for c, g in sorted(imp.items(), key=lambda kv: -kv[1]):
        L.append(f"| {c} | {g:.1%} |")
    L += ["", f"Total porsi gain blok MS: {sum(g for c, g in imp.items() if c.startswith('MS')):.1%}.", ""]
    return "\n".join(L)


def run(paths_in, out, paths_gb, fvg_out, kunci):
    fp = out / "data" / "fitur_ms_dev.csv"
    fitur_rows = common.load_model_csv(fp)
    base = pembanding.gabung(fitur_rows, common.load_model_csv(paths_in / "labels_dev.csv"), kunci.theta)
    pemb = common.load_model_csv(paths_gb.data / "pembanding_oof_dev.csv")
    cfgs = walk_forward.konfigurasi_grid(kunci.teknis)
    hasil = {n: jalankan_himpunan(base, fitur_rows, cols, cfgs, kunci, pemb)
             for n, cols in HIMPUNAN.items()}
    acuan = json.loads((fvg_out / "output" / "ablation_rekonsiliasi.json").read_text())["A"]["ll_oof"]
    if abs(hasil["A"]["ll_oof"] - acuan) > 1e-9:
        raise RuntimeError(f"model A tidak mereproduksi eksplorasi FVG: {hasil['A']['ll_oof']} ≠ {acuan}")
    put = putusan(hasil["A"], hasil["A+MS"])
    imp = abl_fvg.importance(hasil["A+MS"], kunci)
    db = {n: daya_beda(h["oof"]) for n, h in hasil.items()}
    teks = laporan(hasil, put, imp, db, acuan)
    recon = {"putusan": put, "importance_A+MS": imp, "daya_beda": db,
             "sha256_fitur": common.sha256_file(fp),
             **{n: {k: h[k] for k in ("kolom", "skor", "terpilih", "seri", "ll_oof", "per_tahun",
                                      "banding")} for n, h in hasil.items()}}
    for n, h in hasil.items():
        common.write_csv(out / "data" / f"oof_{n.replace('+', '')}.csv", h["oof"], walk_forward.OOF_COLS)
    (out / "output").mkdir(parents=True, exist_ok=True)
    (out / "output" / "ablation_ms_rekonsiliasi.json").write_text(
        json.dumps(recon, indent=2, ensure_ascii=False, default=str) + "\n")
    (out / "output" / "laporan_ablation_ms.md").write_text(teks)
    return recon, teks


__all__ = ["CLASSES", "HIMPUNAN", "encode", "kolom", "putusan", "run"]
