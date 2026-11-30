"""CLI: `python -m model.eksplorasi_ms <tahap> --config configs/tesis.json`.

Tahap:
    fitur      fitur blok MS untuk dev dan calib, uji pemotongan; blok A dari eksplorasi FVG
    ablation   walk-forward A vs A+MS (data dev saja)
    semua      fitur -> ablation
    seleksi    eliminasi mundur dari A+MS (rencana Bagian 7), lalu cek di kalibrasi 2024

Keluaran: `runs/<nama>/model/eksplorasi_ms/`. Data uji tidak dibaca.
"""
import argparse
import sys
from pathlib import Path

from model.eksplorasi_fvg import label_lain
from model.gradient_boosting import jalur, kunci
from pdhl_data import common
from pdhl_data.config import load_config
from pdhl_data.pipeline import load_reference

from . import ablation, fitur, seleksi


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.eksplorasi_ms")
    ap.add_argument("tahap", choices=("fitur", "ablation", "semua", "seleksi"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--kunci-dir", type=Path)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    repo = Path(args.config).resolve().parent.parent
    kunci_dir = args.kunci_dir or kunci.kunci_dir_bawaan(args.config)
    k, label_kunci_1 = label_lain.kunci_untuk(cfg, kunci_dir)
    if not label_kunci_1:
        raise SystemExit("rencana MS hanya untuk label 2/1/8 (Kunci-1)")
    paths_gb = jalur.model_paths(cfg, args.runs_dir)
    reference = load_reference(repo / "references" / f"{cfg['name']}.json")
    if reference is None:
        raise SystemExit("acuan reproduksi data tidak ada")
    sha = jalur.cek_data_input(paths_gb, reference)
    sumber = jalur.info_sumber(sha)
    fvg_out = paths_gb.run_root / "model" / "eksplorasi_fvg"
    out = paths_gb.run_root / "model" / "eksplorasi_ms"

    if args.tahap in ("fitur", "semua"):
        r = fitur.run_fitur(paths_gb.input, fvg_out, out, sumber)
        print("[fitur] uji pemotongan:", [(p["cut_bar_idx"], p["n_event"], p["mismatch"])
                                         for p in r["uji_pemotongan"]])
        print("[fitur] sha256 fitur dev:", common.sha256_file(out / "data" / "fitur_ms_dev.csv"))
    if args.tahap in ("ablation", "semua"):
        print("[ablation]")
        print(ablation.run(paths_gb.input, out, paths_gb, fvg_out, k)[1])
    if args.tahap == "seleksi":
        print("[seleksi]")
        print(seleksi.ringkas(seleksi.run(paths_gb.input, out, paths_gb, k)))
    print(f"[selesai] keluaran di {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
