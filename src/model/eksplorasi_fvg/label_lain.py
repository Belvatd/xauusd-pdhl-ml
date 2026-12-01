"""Label selain Kunci-1 (RENCANA_EKSPLORASI_FVG.md Bagian 7 label 1/1/12, Bagian 10 label 2/1/12).
EKSPLORATIF.

Modul ini terpisah agar kode yang hash-nya tercatat di manifest model akhir 2/1/8 (spesifikasi,
fvg, fitur, ablation, uji) tidak berubah.

- `kunci_untuk`: Kunci-1 dimuat dan dicek manifestnya seperti biasa, lalu a/b diganti dengan label
  konfigurasi. Parameter lain (grid, seed, clip, theta, δ) tetap.
- `siapkan_pembanding`: OOF B0/B1 walk-forward untuk label konfigurasi, ditulis ke folder GB run itu
  (sama dengan keluaran tahap `pembanding` GB) bila belum ada.
"""
import dataclasses
import json
from pathlib import Path

from model.gradient_boosting import kunci as gb_kunci
from model.gradient_boosting import pembanding
from pdhl_data import common

LABEL_DIIZINKAN = ({"a": 2.0, "b": 1.0, "T": 8, "k": 0}, {"a": 1.0, "b": 1.0, "T": 12, "k": 0},
                   {"a": 2.0, "b": 1.0, "T": 12, "k": 0})
KUNCI_LABEL = ("a", "b", "T", "k")


def label_cfg(cfg):
    lab = {k: cfg["label"][k] for k in KUNCI_LABEL}
    if lab not in LABEL_DIIZINKAN:
        raise SystemExit(f"label konfigurasi {lab} bukan salah satu dari {LABEL_DIIZINKAN}")
    return lab


def kunci_untuk(cfg, kunci_dir):
    """(Kunci, sama_dengan_kunci_1)."""
    lab = label_cfg(cfg)
    k1 = json.loads((Path(kunci_dir) / gb_kunci.LABEL_JSON).read_text(encoding="utf-8"))
    sama = all(float(k1[x]) == float(lab[x]) for x in KUNCI_LABEL)
    cfg_k = {**cfg, "label": {**cfg["label"], **{x: k1[x] for x in KUNCI_LABEL}}}
    k = gb_kunci.muat_kunci(cfg_k, kunci_dir)
    if not sama:
        if int(k1["k"]) != lab["k"]:
            raise SystemExit("jeda keputusan k berbeda dari Kunci-1; tidak didukung")
        k = dataclasses.replace(k, a=float(lab["a"]), b=float(lab["b"]))
    return k, sama


def siapkan_pembanding(paths_in, fitur_dev, paths_gb, kunci, tahun):
    """Tulis OOF B0/B1 bila belum ada. Mengembalikan path dan apakah dihitung sekarang."""
    p = paths_gb.data / "pembanding_oof_dev.csv"
    if p.exists():
        return p, False
    base = pembanding.gabung(common.load_model_csv(fitur_dev),
                             common.load_model_csv(paths_in / "labels_dev.csv"), kunci.theta)
    oof, _ = pembanding.walk_forward(base, tahun, kunci.laplace, kunci.clip)
    common.write_csv(p, oof, pembanding.OOF_COLS)
    return p, True
