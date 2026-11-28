"""Angka tahap pengembangan yang disandingkan di laporan uji (bukan bukti keunggulan).

Dibaca dari rekonsiliasi yang sudah ada, tanpa menghitung ulang apa pun:

- Tabel R1-4: kestabilan walk-forward 2019–2023 per tahun (`walk_forward_rekonsiliasi.json`);
- Gambar R1-1: reliabilitas 2024 sebelum dan sesudah τ (`model_akhir_rekonsiliasi.json` GB,
  `kalibrasi_rekonsiliasi.json` LSTM);
- Tabel R2-3/R2-4: proporsi kelas per tahun dan waktu hingga barrier pada data dev (`labels_dev.csv`).

Berkas yang tidak ada dilewati; bagian laporannya ditandai tidak tersedia.
"""
import json

from pdhl_data import common
from pdhl_data.common import CLASSES


def _json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rel_lstm(per_kelas):
    """Samakan bentuk reliabilitas LSTM dengan bentuk GB/evaluasi."""
    return {k: [{"bin": b["bin_idx"], "batas": [b["lo"], b["hi"]], "n": b["n"],
                 "p_rerata": b["mean_pred"], "frek": b["obs_freq"]} for b in v]
            for k, v in per_kelas.items()}


def deskriptif_dev(path_labels_dev):
    if not path_labels_dev.exists():
        return None
    rows = common.load_model_csv(path_labels_dev)
    tahun = sorted({r["session_date"][:4] for r in rows})
    offset = sorted({int(r["barrier_bar_offset"]) for r in rows if r["barrier_bar_offset"]})
    return {"n": len(rows),
            "per_tahun": {t: {"n": sum(r["session_date"][:4] == t for r in rows),
                              **{k: sum(r["session_date"][:4] == t and r["label"] == k
                                        for r in rows) for k in CLASSES}} for t in tahun},
            "waktu_hingga_barrier": {str(o): sum(r["barrier_bar_offset"] == str(o) for r in rows)
                                     for o in offset},
            "n_netral": sum(not r["barrier_bar_offset"] for r in rows)}


def muat(paths_gb, paths_lstm):
    """{"walk_forward", "kalibrasi_2024", "dev"}; unsur bernilai None bila sumbernya tidak ada."""
    wf_gb = _json(paths_gb.output / "walk_forward_rekonsiliasi.json")
    wf_lstm = _json(paths_lstm.output / "walk_forward_rekonsiliasi.json")
    ma = _json(paths_gb.output / "model_akhir_rekonsiliasi.json")
    kal = _json(paths_lstm.output / "kalibrasi_rekonsiliasi.json")
    kalibrasi = {}
    if ma is not None:
        k = ma["kalibrasi"]
        kalibrasi["GB"] = {"tau": k["tau"], "n": ma["n_calib"],
                           "sebelum": {"log_loss": k["sebelum"]["log_loss"],
                                       "reliabilitas": k["sebelum"]["reliabilitas"]},
                           "sesudah": {"log_loss": k["sesudah"]["log_loss"],
                                       "reliabilitas": k["sesudah"]["reliabilitas"]}}
    if kal is not None:
        kalibrasi["LSTM"] = {
            "tau": kal["tau"], "n": kal["n_calib"],
            "sebelum": {"log_loss": kal["metrik_raw"]["log_loss"],
                        "reliabilitas": _rel_lstm(kal["metrik_raw"]["reliabilitas_per_kelas"])},
            "sesudah": {"log_loss": kal["metrik_cal"]["log_loss"],
                        "reliabilitas": _rel_lstm(kal["metrik_cal"]["reliabilitas_per_kelas"])}}
    return {"walk_forward": {m: (r or {}).get("banding_pembanding")
                             for m, r in (("GB", wf_gb), ("LSTM", wf_lstm))},
            "kalibrasi_2024": kalibrasi, "dev": deskriptif_dev(paths_gb.input / "labels_dev.csv")}
