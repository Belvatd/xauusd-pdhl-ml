"""CLI: `python -m model.fitur_arah_baru <grup> --runs runs/tesis`, atau
`python -m model.fitur_arah_baru ablasi --grup lk --kolom LK2_jarak_pd_lama_terus --config configs/tesis.json`.

Menulis `<runs>/model/fitur_arah_baru/<grup>_{dev,calib}.csv` (event_id + kolom calon) dan
rekonsiliasi berisi uji pemotongan. Hanya event dev dan kalibrasi; data uji tidak dibaca.
"""
import argparse
import json
import sys
from pathlib import Path

from model.gradient_boosting import fitur as gbf
from pdhl_data import common

from . import ab, lk, vo

GRUP = {"ab": ab, "lk": lk, "vo": vo}
SPLIT = ("dev", "calib")


def hitung_semua(mod, events, bars):
    if hasattr(mod, "hitung_semua"):            # grup yang butuh konteks bar sebelumnya
        return mod.hitung_semua(events, bars)
    out = {}
    for e in events:
        t = int(e["decision_bar_idx"])
        if t >= len(bars):
            raise gbf.LookAheadError(f"{e['event_id']}: bar keputusan di luar data")
        out[e["event_id"]] = mod.hitung(e, bars[t])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.fitur_arah_baru")
    ap.add_argument("grup", choices=sorted(GRUP) + ["ablasi"])
    ap.add_argument("--runs", type=Path, default=Path("runs/tesis"))
    ap.add_argument("--grup", dest="grup_calon")
    ap.add_argument("--kolom", nargs="*")
    ap.add_argument("--config", default="configs/tesis.json")
    args = ap.parse_args(argv)
    if args.grup == "ablasi":
        return _ablasi(args)
    mod = GRUP[args.grup]
    data = args.runs / "data"
    bars = common.load_model_csv(data / "bars_devcalib.csv")
    events = {s: [e for e in common.load_model_csv(data / f"events_{s}.csv")
                  if common.parse_bool(e["is_valid"])] for s in SPLIT}
    semua = events["dev"] + events["calib"]
    full = hitung_semua(mod, semua, bars)
    pit = []
    for cut in gbf.pilih_titik_potong(semua, bars):
        sub = [e for e in semua if int(e["decision_bar_idx"]) <= cut]
        part = hitung_semua(mod, sub, bars[:cut + 1])
        pit.append({"cut_bar_idx": cut, "n_event": len(part),
                    "mismatch": sum(part[k] != full[k] for k in part)})
    if any(p["mismatch"] for p in pit):
        raise gbf.LookAheadError(f"uji pemotongan grup {args.grup} GAGAL: {pit}")
    out = args.runs / "model" / "fitur_arah_baru"
    out.mkdir(parents=True, exist_ok=True)
    for s in SPLIT:
        rows = [{"event_id": e["event_id"], **full[e["event_id"]]} for e in events[s]]
        (out / f"{args.grup}_{s}.csv").write_text(common.csv_text(rows, ["event_id"] + mod.KOLOM),
                                                  encoding="utf-8")
    (out / f"{args.grup}_rekonsiliasi.json").write_text(json.dumps(
        {"uji_pemotongan": pit, "n": {s: len(events[s]) for s in SPLIT},
         "sha256_dev": common.sha256_file(out / f"{args.grup}_dev.csv")}, indent=2) + "\n")
    print(f"[{args.grup}] uji pemotongan: {[(p['cut_bar_idx'], p['n_event'], p['mismatch']) for p in pit]}")
    print(f"[selesai] {out}")
    return 0


def _ablasi(args):
    from model.eksplorasi_fvg import label_lain
    from model.gradient_boosting import jalur, kunci
    from pdhl_data.config import load_config

    from . import ablasi
    cfg = load_config(args.config)
    k, sama = label_lain.kunci_untuk(cfg, kunci.kunci_dir_bawaan(args.config))
    if not sama:
        raise SystemExit("ablasi hanya untuk label 2/1/8 (Kunci-1)")
    paths_gb = jalur.model_paths(cfg, args.runs.parent)
    print(ablasi.ringkas(ablasi.run(args.runs, args.grup_calon, args.kolom, k, paths_gb)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
