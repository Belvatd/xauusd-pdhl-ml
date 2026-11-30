"""CLI: `python -m model.eksplorasi_fvg <tahap> --config configs/tesis.json`.

Tahap:
    fitur         fitur blok A + F untuk dev dan calib, uji pemotongan
    ablation      walk-forward A vs A+F (data dev)
    semua         fitur -> ablation
    model-akhir   model akhir A dan A+F, τ pada 2024, m dari Netral dev; manifest SHA-256
    gladi         alur buka-uji pada kalibrasi 2024; log loss harus sama dengan model akhir
    buka-uji      buka data uji (wajib --buka-data-uji), prediksi beku sebelum label, RQ1/RQ2
    biner         adendum Bagian 9: F1-F3 ya/tidak, F4 dibuang; ablation data dev saja

Data masukan `runs/<nama>/data/` dicek terhadap `references/<nama>.json`; Kunci-1 dimuat untuk
grid LightGBM, clip, toleransi seri, dan theta B1. Label selain Kunci-1 (1/1/12): lihat `label_lain`. Keluaran: `runs/<nama>/model/eksplorasi_fvg/`.
"""
import argparse
import sys
from pathlib import Path

from model.gradient_boosting import jalur, kunci
from pdhl_data import common
from pdhl_data.config import load_config
from pdhl_data.pipeline import load_reference

from . import ablation, biner, fitur, label_lain, uji, uji_label_lain


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.eksplorasi_fvg")
    ap.add_argument("tahap", choices=("fitur", "ablation", "semua", "model-akhir", "gladi", "buka-uji", "biner"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--kunci-dir", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--tanpa-acuan", action="store_true")
    ap.add_argument("--buka-data-uji", action="store_true",
                    help="wajib untuk tahap buka-uji: membaca data uji 2025-2026")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    repo = Path(args.config).resolve().parent.parent
    kunci_dir = args.kunci_dir or kunci.kunci_dir_bawaan(args.config)
    k, label_kunci_1 = label_lain.kunci_untuk(cfg, kunci_dir)
    if not label_kunci_1:
        print(f"[label] {label_lain.label_cfg(cfg)} (bukan Kunci-1; a/b diganti, parameter lain tetap)")
    paths_gb = jalur.model_paths(cfg, args.runs_dir)
    reference = load_reference(args.reference or repo / "references" / f"{cfg['name']}.json")
    if reference is None:
        raise SystemExit("acuan reproduksi data tidak ada")
    sha = jalur.cek_data_input(paths_gb, reference)
    ses = paths_gb.input / "sessions_devcalib.csv"
    if reference["files"].get("data/sessions_devcalib.csv") != common.sha256_file(ses):
        raise SystemExit(f"{ses} berbeda dari acuan reproduksi")
    sha["sessions_devcalib.csv"] = common.sha256_file(ses)
    sumber = jalur.info_sumber(sha)
    out = paths_gb.run_root / "model" / "eksplorasi_fvg"

    if args.tahap in ("fitur", "semua"):
        print("[fitur]")
        print(fitur.ringkas(fitur.run_fitur(paths_gb.input, out, k, sumber)))
    if args.tahap in ("ablation", "semua"):
        if not label_kunci_1:
            p, baru = label_lain.siapkan_pembanding(paths_gb.input, out / "data" / "fitur_dev.csv",
                                                    paths_gb, k, ablation.TAHUN)
            print(f"[pembanding] OOF B0/B1 {'dihitung' if baru else 'sudah ada'}: {p}")
        print("[ablation]")
        print(ablation.ringkas(ablation.run_ablation(paths_gb.input, out, paths_gb, k, sumber)))
    if args.tahap == "model-akhir":
        print("[model-akhir]")
        param, _ = uji.run_model_akhir(paths_gb.input, out, k)
        print(uji.ringkas_model_akhir(param))
    label = label_lain.label_cfg(cfg)
    if args.tahap == "biner":
        print("[adendum biner, data dev]")
        print(biner.run(paths_gb.input, out, paths_gb, k, "/".join(f"{label[x]:g}" for x in
                                                                       ("a", "b", "T")))[1])
    if args.tahap == "gladi":
        print("[gladi 2024]")
        hasil = (uji.run_gladi(args, out) if label_kunci_1 else
                 uji_label_lain.run_gladi(out, paths_gb.run_root, kunci_dir, label, k.theta,
                                          k.laplace))
        for nama, g in hasil.items():
            print(f"  {nama}: n {g['n']}, log loss {g['log_loss']:.6f} (model akhir "
                  f"{g['acuan_model_akhir']:.6f})")
    if args.tahap == "buka-uji":
        print("[buka-uji]")
        if label_kunci_1:
            print(uji.ringkas_uji(*uji.run_buka_uji(args, out, args.buka_data_uji)))
        else:
            print(uji_label_lain.ringkas(*uji_label_lain.run_buka_uji(
                out, paths_gb.run_root, reference, kunci_dir, label, k.theta, k.laplace,
                args.buka_data_uji)))
    print(f"[selesai] keluaran di {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
