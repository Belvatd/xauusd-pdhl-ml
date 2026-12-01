"""Baris per event model A label 2/1/12 (run `runs/fvg_2_1_12/`) untuk laporan pengembangan. EKSPLORATIF.

- OOF 2019–2023: `data/oof_A.csv` (konfigurasi terpilih walk-forward, tanpa τ); aksi δ dihitung dengan
  aturan keputusan (a = 2, b = 1, m dari model akhir).
- Validasi 2024: model akhir A memprediksi `data/fitur_calib.csv` dengan τ (`uji.prediksi`); log loss
  dicek terhadap catatan model akhir.
- Data uji tidak dibaca (berhenti di 2024, RENCANA_EKSPLORASI_FVG Bagian 10).

    PYTHONPATH=src python baris_2_1_12.py <runs/fvg_2_1_12>
"""
import csv
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb

from model.eksplorasi_fvg import uji
from model.gradient_boosting import model_akhir as ma
from pdhl_data import common
from pdhl_data.common import CLASSES

R = Path(sys.argv[1])
E = R / "model" / "eksplorasi_fvg"
OUT = E / "evaluasi_klasifikasi"
DELTA = (0.0, 0.1, 0.2, 0.3)
KOL = (["event_id", "session_date", "label", "R_rev", "R_cont", "b1_terpenuhi", "m_p_rev", "m_p_cont",
        "m_p_net", "m_E_rev", "m_E_cont"] + [f"m_rek_{d:g}" for d in DELTA])


def tulis(nama, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / nama, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KOL)
        w.writeheader()
        w.writerows(rows)


def baris(eid, lb, b1, p):
    e_rev, e_cont = ma.nilai_harapan(p, a, b, m)
    return {"event_id": eid, "session_date": lb["session_date"], "label": lb["label"],
            "R_rev": lb["R_rev"], "R_cont": lb["R_cont"], "b1_terpenuhi": b1,
            "m_p_rev": p[0], "m_p_cont": p[1], "m_p_net": p[2], "m_E_rev": e_rev, "m_E_cont": e_cont,
            **{f"m_rek_{d:g}": ma.rekomendasi(e_rev, e_cont, d) for d in DELTA}}


param = json.loads((E / "model_akhir" / "param_model_akhir.json").read_text())
pm, a, b = param["model"]["A"], param["a"], param["b"]
m = {"m_rev": pm["m_rev"], "m_cont": pm["m_cont"]}
assert (a, b) == (2.0, 1.0), (a, b)

lab_dev = {r["event_id"]: r for r in common.load_model_csv(R / "data" / "labels_dev.csv")}
fit_dev = {r["event_id"]: r for r in common.load_model_csv(E / "data" / "fitur_dev.csv")}
oof = common.load_model_csv(E / "data" / "oof_A.csv")
rows = [baris(r["event_id"], lab_dev[r["event_id"]], fit_dev[r["event_id"]]["b1_terpenuhi"],
              [float(r["p_rev"]), float(r["p_cont"]), float(r["p_net"])]) for r in oof]
assert all(r["label"] == lab_dev[r["event_id"]]["label"] for r in oof)
tulis("baris_oof.csv", rows)

fitur = common.load_model_csv(E / "data" / "fitur_calib.csv")
lab = {r["event_id"]: r for r in common.load_model_csv(R / "data" / "labels_calib.csv")}
fb1 = {r["event_id"]: r["b1_terpenuhi"] for r in fitur}
model = lgb.Booster(model_file=str(E / "model_akhir" / pm["berkas"]))
kel = uji.prediksi(model, fitur, pm, a, b, DELTA)["events"]
rows, ll = [], []
for e in kel:
    lb = lab[e["event_id"]]
    ll.append(-math.log(max(e["p"][CLASSES.index(lb["label"])], 1e-15)))
    r = baris(e["event_id"], lb, fb1[e["event_id"]], list(e["p"]))
    assert r["m_rek_0.1"] == e["rek"]["0.1"], e["event_id"]
    rows.append(r)
tulis("baris_calib.csv", rows)
acuan = pm["calib"]["sesudah"]["log_loss"]
print(f"2024: n {len(rows)}, log loss {sum(ll) / len(ll):.6f} (acuan model akhir {acuan:.6f})")
if abs(sum(ll) / len(ll) - acuan) > 1e-9:
    raise SystemExit("log loss 2024 tidak sama dengan catatan model akhir")
print(f"OOF {len(oof)} (konfigurasi {set(r['konfigurasi'] for r in oof)})")
