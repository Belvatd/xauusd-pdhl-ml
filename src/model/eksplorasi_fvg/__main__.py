"""CLI: `python -m model.eksplorasi_fvg <fitur|ablation|semua> --config configs/tesis.json`.

Data masukan `runs/<nama>/data/` dicek terhadap `references/<nama>.json`; Kunci-1 dimuat untuk
grid LightGBM, clip, toleransi seri, dan theta B1. Keluaran: `runs/<nama>/model/eksplorasi_fvg/`.
"""
import argparse
import sys
from pathlib import Path

from model.gradient_boosting import jalur, kunci
from pdhl_data import common
from pdhl_data.config import load_config
from pdhl_data.pipeline import load_reference

from . import ablation, fitur
from .spesifikasi import LABEL


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.eksplorasi_fvg")
    ap.add_argument("tahap", choices=("fitur", "ablation", "semua"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if {k: cfg["label"][k] for k in LABEL} != LABEL:
        raise SystemExit(f"label konfigurasi harus {LABEL} (spesifikasi eksplorasi FVG)")
    repo = Path(args.config).resolve().parent.parent
    k = kunci.muat_kunci(cfg, kunci.kunci_dir_bawaan(args.config))
    paths_gb = jalur.model_paths(cfg, args.runs_dir)
    reference = load_reference(repo / "references" / f"{cfg['name']}.json")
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
        print("[ablation]")
        print(ablation.ringkas(ablation.run_ablation(paths_gb.input, out, paths_gb, k, sumber)))
    print(f"[selesai] keluaran di {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
