"""Rakit baris per event (label, peluang, aksi δ = 0,1) model GB dan LSTM tesis untuk OOF 2019–2023,
Validasi 2024, dan Uji. Hanya membaca keluaran yang sudah ada:

- OOF: `model/<m>/data/walk_forward_oof_dev.csv`, konfigurasi terpilih tesis (tanpa kalibrasi). Aksi
  dihitung dengan aturan keputusan tesis (a = 2, b = 1, m_rev/m_cont dari Netral dev, δ = 0,1).
- 2024: peluang sesudah τ dan keputusan yang tersimpan (`model_akhir_calib.csv` / `keputusan_calib_lstm.csv`).
- Uji: `eksekusi_uji_per_model/<m>/.../prediksi_uji_<m>.csv` (pembukaan per model 30 Nov), dibaca
  sebagai teks. Folder `eksekusi_uji/` tidak dibaca.

    PYTHONPATH=src python baris_tesis.py <runs/tesis> <folder keluaran>
"""
import csv
import json
import sys
from pathlib import Path

from model.gradient_boosting import model_akhir as ma

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
KOL = ["event_id", "session_date", "label", "m_p_rev", "m_p_cont", "m_p_net", "m_rek_0.1"]


def baca(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tulis(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KOL)
        w.writeheader()
        w.writerows(rows)


def aksi(p, m):
    return ma.rekomendasi(*ma.nilai_harapan(p, 2.0, 1.0, m), 0.1)


def model(nama, kode, cfg_id, m, calib, kol_cal, kol_rek, uji):
    oof = [r for r in baca(R / f"model/{nama}/data/walk_forward_oof_dev.csv") if r["konfigurasi"] == cfg_id]
    rows = []
    for r in oof:
        p = [float(r["p_rev"]), float(r["p_cont"]), float(r["p_net"])]
        rows.append({"event_id": r["event_id"], "session_date": r["session_date"], "label": r["label"],
                     "m_p_rev": p[0], "m_p_cont": p[1], "m_p_net": p[2], "m_rek_0.1": aksi(p, m)})
    tulis(OUT / kode / "baris_oof.csv", rows)
    rows, beda = [], 0
    for r in baca(R / calib):
        p = [float(r[k]) for k in kol_cal]
        a = aksi(p, m)
        beda += a != r[kol_rek]
        rows.append({"event_id": r["event_id"], "session_date": r["session_date"], "label": r["label"],
                     "m_p_rev": p[0], "m_p_cont": p[1], "m_p_net": p[2], "m_rek_0.1": r[kol_rek]})
    tulis(OUT / kode / "baris_calib.csv", rows)
    u = baca(R / uji)
    tulis(OUT / kode / "baris_uji.csv",
          [{"event_id": r["event_id"], "session_date": r["session_date"], "label": r["label"],
            "m_p_rev": r[f"{kode}_p_rev"], "m_p_cont": r[f"{kode}_p_cont"], "m_p_net": r[f"{kode}_p_net"],
            "m_rek_0.1": r[f"{kode}_rek_0.1"]} for r in u])
    print(f"{kode}: OOF {len(oof)} (konfigurasi {cfg_id}), 2024 {len(rows)} (aksi tersimpan ≠ dihitung ulang: "
          f"{beda}), uji {len(u)}")


gb = json.loads((R / "model/gradient_boosting/output/model_akhir_rekonsiliasi.json").read_text())
lk = json.loads((R / "model/lstm/output/keputusan_rekonsiliasi.json").read_text())
m_gb = {k: gb["aturan_keputusan"][k] for k in ("m_rev", "m_cont")}
m_ls = {k: lk["parameter_keputusan"][k] for k in ("m_rev", "m_cont")}
gb_id = json.loads((R / "model/gradient_boosting/output/walk_forward_rekonsiliasi.json").read_text())["terpilih"]["id"]
ls_id = json.loads((R / "model/lstm/output/walk_forward_rekonsiliasi.json").read_text())["terpilih"]["id"]
model("gradient_boosting", "gb", gb_id, m_gb, "model/gradient_boosting/data/model_akhir_calib.csv",
      ("p_rev", "p_cont", "p_net"), "rekomendasi", "eksekusi_uji_per_model/gb/20261130-100919/prediksi_uji_gb.csv")
model("lstm", "lstm", ls_id, m_ls, "model/lstm/data/keputusan_calib_lstm.csv",
      ("p_rev_cal", "p_cont_cal", "p_net_cal"), "keputusan",
      "eksekusi_uji_per_model/lstm/20261130-100924/prediksi_uji_lstm.csv")
