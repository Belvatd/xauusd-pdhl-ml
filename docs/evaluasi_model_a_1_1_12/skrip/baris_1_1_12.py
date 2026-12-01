"""Baris per event model A label 1/1/12 (run `runs/fvg_1_1_12/`) untuk laporan klasifikasi.

- OOF 2019–2023: `data/oof_A.csv` (konfigurasi terpilih, tanpa τ); aksi δ = 0,1 dihitung dengan aturan
  keputusan (a = b = 1, m dari model akhir).
- Validasi 2024: model akhir A memprediksi `data/fitur_calib.csv` dengan τ (`uji.prediksi`); log loss
  dicek terhadap catatan model akhir.
- Uji: `uji/20261130-161021/prediksi_uji_A.csv` (pembukaan 30 Nov), dibaca sebagai teks. Data uji tidak
  dibuka ulang.

    PYTHONPATH=src python baris_1_1_12.py <runs/fvg_1_1_12>
"""
import csv
import io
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
KOL = ["event_id", "session_date", "label", "m_p_rev", "m_p_cont", "m_p_net", "m_rek_0.1"]
DELTA = (0.0, 0.1, 0.2, 0.3)


def tulis(nama, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / nama, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KOL)
        w.writeheader()
        w.writerows(rows)


param = json.loads((E / "model_akhir" / "param_model_akhir.json").read_text())
pm, a, b = param["model"]["A"], param["a"], param["b"]
m = {"m_rev": pm["m_rev"], "m_cont": pm["m_cont"]}

oof = common.load_model_csv(E / "data" / "oof_A.csv")
rows = []
for r in oof:
    p = [float(r["p_rev"]), float(r["p_cont"]), float(r["p_net"])]
    rows.append({"event_id": r["event_id"], "session_date": r["session_date"], "label": r["label"],
                 "m_p_rev": p[0], "m_p_cont": p[1], "m_p_net": p[2],
                 "m_rek_0.1": ma.rekomendasi(*ma.nilai_harapan(p, a, b, m), 0.1)})
tulis("baris_oof.csv", rows)

fitur = common.load_model_csv(E / "data" / "fitur_calib.csv")
lab = {r["event_id"]: r for r in common.load_model_csv(R / "data" / "labels_calib.csv")}
model = lgb.Booster(model_file=str(E / "model_akhir" / pm["berkas"]))
kel = uji.prediksi(model, fitur, pm, a, b, DELTA)["events"]
rows, ll = [], []
for e in kel:
    lb = lab[e["event_id"]]
    ll.append(-math.log(max(e["p"][CLASSES.index(lb["label"])], 1e-15)))
    rows.append({"event_id": e["event_id"], "session_date": lb["session_date"], "label": lb["label"],
                 "m_p_rev": e["p"][0], "m_p_cont": e["p"][1], "m_p_net": e["p"][2], "m_rek_0.1": e["rek"]["0.1"]})
tulis("baris_calib.csv", rows)
acuan = pm["calib"]["sesudah"]["log_loss"]
print(f"2024: n {len(rows)}, log loss {sum(ll) / len(ll):.6f} (acuan model akhir {acuan:.6f})")
if abs(sum(ll) / len(ll) - acuan) > 1e-9:
    raise SystemExit("log loss 2024 tidak sama dengan catatan model akhir")

teks = (E / "uji" / "20261130-161021" / "prediksi_uji_A.csv").read_text(encoding="utf-8")
u = list(csv.DictReader(io.StringIO(teks)))
tulis("baris_uji.csv", [{"event_id": r["event_id"], "session_date": r["session_date"], "label": r["label"],
                         "m_p_rev": r["gb_p_rev"], "m_p_cont": r["gb_p_cont"], "m_p_net": r["gb_p_net"],
                         "m_rek_0.1": r["gb_rek_0.1"]} for r in u])
print(f"OOF {len(oof)} (konfigurasi {set(r['konfigurasi'] for r in oof)}), uji {len(u)}")
