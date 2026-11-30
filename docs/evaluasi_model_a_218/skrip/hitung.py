"""Metrik evaluasi model A (label 2/1/8) pada OOF 2019-2023, kalibrasi 2024, dan data uji.

Ketiga set dirakit ke bentuk baris yang sama (`evaluasi_satu.rakit`) lalu dinilai dengan
`evaluasi_satu.evaluasi`, fungsi yang dipakai saat data uji dibuka. Dengan begitu definisi log loss,
Brier, ECE, konfusi, R bersih, dan bootstrap sama persis di ketiga set.

- OOF: peluang walk-forward `oof_A.csv` (tanpa kalibrasi, τ = 1); B0/B1 dari OOF walk-forward GB.
- Kalibrasi 2024: model akhir A + τ (τ dicari di set ini, jadi 1 parameter ini in-sample).
- Uji: `prediksi_uji_A.csv` yang ditulis saat data uji dibuka (tidak dibuka ulang).

Hanya membaca keluaran yang sudah ada; tidak membaca `kunci_uji/` dan tidak melatih ulang.
Jalankan dari akar repo:

    PYTHONPATH=src <python Pemodelan PDH-PDL> docs/evaluasi_model_a_218/skrip/hitung.py <runs-dir>
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb

from model.eksplorasi_fvg import uji
from model.evaluasi_uji import __main__ as utama
from model.evaluasi_uji import data_uji, evaluasi, evaluasi_satu, protokol
from model.evaluasi_uji import metrik_strategi as ms
from model.gradient_boosting import model_akhir as ma
from pdhl_data import common
from pdhl_data.common import CLASSES

FOLDER_UJI = "20261130-154649"
# Sensitivitas m_rev (PASCA-HOC, deskriptif): m_cont = −m_rev·b/a, sama dengan hubungan R Netral.
GRID_M = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.563, 0.6, 0.7, 0.8, 0.9, 1.0)
TOL = 1e-9


def _baca(p):
    return common.load_model_csv(p)


def _rows(label_rows, keluaran, pemb, prm):
    teks = common.csv_text(evaluasi_satu.rakit(label_rows, keluaran, "GB", pemb, prm.delta_grid),
                           evaluasi_satu.kolom("GB", prm.delta_grid))
    return uji._baca_teks(teks)


def keluaran_dari_p(fitur_rows, P, pm, a, b, delta_grid):
    m = {"m_rev": pm["m_rev"], "m_cont": pm["m_cont"]}
    out = []
    for r in fitur_rows:
        p = P[r["event_id"]]
        e = ma.nilai_harapan(p, a, b, m)
        out.append({"event_id": r["event_id"], "fitur": r, "z": [math.log(max(v, 1e-300)) for v in p],
                    "p": p, "E": list(e), "rek": {f"{d:g}": ma.rekomendasi(*e, d) for d in delta_grid}})
    return {"model": "GB", "events": out}


def set_oof(K, out, param, prm, pemb):
    pm = param["model"]["A"]
    oof = _baca(out / "data" / "oof_A.csv")
    P = {r["event_id"]: [float(r["p_rev"]), float(r["p_cont"]), float(r["p_net"])] for r in oof}
    fitur_rows = [r for r in _baca(out / "data" / "fitur_dev.csv") if r["event_id"] in P]
    label_rows = [r for r in _baca(K.run.data / "labels_dev.csv") if r["event_id"] in P]
    if len(fitur_rows) != len(P) or len(label_rows) != len(P):
        raise SystemExit("OOF: event tidak sejajar dengan fitur/label dev")
    kel = keluaran_dari_p(fitur_rows, P, pm, param["a"], param["b"], prm.delta_grid)
    rows = _rows(label_rows, kel, pemb, prm)
    wf = {r["event_id"]: r for r in _baca(K.p_gb.data / "pembanding_oof_dev.csv")}
    for r in rows:
        w = wf[r["event_id"]]
        for k in ("b0_p_rev", "b0_p_cont", "b0_p_net", "b1_p_rev", "b1_p_cont", "b1_p_net"):
            r[k] = w[k]
    tahun = {r["event_id"]: r["tahun_validasi"] for r in oof}
    return rows, tahun


def set_calib(K, out, param, prm, pemb):
    data = data_uji.muat_gladi(K.run.data, K.label)
    sesi_dev = _baca(K.run.data / "sessions_devcalib.csv")
    fitur_rows = uji._baca_teks(uji.fitur_uji(data, sesi_dev, [], param["theta_b1"]))
    label_rows, _ = data_uji.label_uji(data, K.label)
    pm = param["model"]["A"]
    model = lgb.Booster(model_file=str(out / "model_akhir" / pm["berkas"]))
    kel = uji.prediksi(model, fitur_rows, pm, param["a"], param["b"], prm.delta_grid)
    return _rows(label_rows, kel, pemb, prm)


def auc(skor, positif):
    """AUC Mann-Whitney (seri = 1/2)."""
    pas = sorted(zip(skor, positif))
    n1 = sum(positif)
    n0 = len(positif) - n1
    if n1 == 0 or n0 == 0:
        return None
    rank, i, jum = 0.0, 0, 0.0
    while i < len(pas):
        j = i
        while j < len(pas) and pas[j][0] == pas[i][0]:
            j += 1
        r = (i + 1 + j) / 2
        jum += r * sum(1 for k in range(i, j) if pas[k][1])
        i = j
    return (jum - n1 * (n1 + 1) / 2) / (n1 * n0)


def sensitivitas_m(ev, prm):
    """Aturan keputusan (δ utama) bila m_rev diganti; peluang model tidak berubah."""
    out = []
    for m in GRID_M:
        mm = {"m_rev": m, "m_cont": -m * prm.b / prm.a}
        rk = [ma.rekomendasi(*ma.nilai_harapan(e["P"]["GB"], prm.a, prm.b, mm), prm.delta) for e in ev]
        R, c = ms.deret(rk, ev, prm.a, prm.b)
        tr = [(k, e["label"]) for k, e in zip(rk, ev) if k != ms.ABSTAIN]
        rev = [y for k, y in tr if k == "Reversal"]
        out.append({"m_rev": m, "n_rev": len(rev), "n_cont": len(tr) - len(rev),
                    "benar": sum(k == y for k, y in tr),
                    "benar_rev": sum(y == "Reversal" for y in rev),
                    "netral_pada_rev": sum(y == "Netral" for y in rev),
                    "sum_R": {f"{S:g}": sum(ms.bersih(R, c, S)) for S in prm.spread}})
    return out


def tambahan(rows, prm, kelompok):
    """AUC per kelas, AUC arah, metrik per kelompok (tahun), dan S2 selalu continuation."""
    ev = evaluasi_satu.urai(rows, "GB", prm.delta_grid)
    lab = [e["label"] for e in ev]
    hasil = {"auc_ovr": {}, "auc_arah": {}}
    for nama in ("GB", "B0", "B1"):
        hasil["auc_ovr"][nama] = {k: auc([e["P"][nama][j] for e in ev], [x == k for x in lab])
                                  for j, k in enumerate(CLASSES)}
        arah = [(e["P"][nama][0] / (e["P"][nama][0] + e["P"][nama][1]), e["label"] == "Reversal")
                for e in ev if e["label"] != "Netral"]
        hasil["auc_arah"][nama] = auc([s for s, _ in arah], [y for _, y in arah])
    per = {}
    for g in sorted(set(kelompok[e["event_id"]] for e in ev)):
        sub = [e for e in ev if kelompok[e["event_id"]] == g]
        per[g] = {"n": len(sub), "kelas": {k: sum(e["label"] == k for e in sub) for k in CLASSES}}
        for nama in ("GB", "B0", "B1"):
            ll = [-math.log(max(e["P"][nama][CLASSES.index(e["label"])], prm.clip)) for e in sub]
            br = [sum((e["P"][nama][j] - (e["label"] == k)) ** 2 for j, k in enumerate(CLASSES))
                  for e in sub]
            per[g][nama] = {"log_loss": sum(ll) / len(ll), "brier": sum(br) / len(br)}
        rk = [e["rek"]["GB"][prm.delta] for e in sub]
        R, c = ms.deret(rk, sub, prm.a, prm.b)
        tr = [(k, e["label"]) for k, e in zip(rk, sub) if k != ms.ABSTAIN]
        per[g]["SM"] = {"n_transaksi": len(tr), "benar": sum(k == y for k, y in tr), "sum_R": sum(R)}
    hasil["per_kelompok"] = per
    s2 = ["Continuation"] * len(ev)
    R2, c2 = ms.deret(s2, ev, prm.a, prm.b)
    hasil["S2"] = {"per_spread": [{"spread": S, **ms.ringkas(s2, R2, c2, S, lab),
                                   "maks_drawdown": ms.drawdown(ms.bersih(R2, c2, S))["maks_drawdown"]}
                                  for S in prm.spread],
                   "r_kumulatif": {f"{S:g}": ms.drawdown(ms.bersih(R2, c2, S))["kurva"]
                                   for S in prm.spread_gambar}}
    hasil["sensitivitas_m"] = sensitivitas_m(ev, prm)
    net = [e["R_rev"] for e in ev if e["label"] == "Netral"]
    hasil["netral_R_rev"] = {"n": len(net), "rerata": sum(net) / len(net)}
    E = {r["event_id"]: [float(r["gb_E_rev"]), float(r["gb_E_cont"])] for r in rows}
    hasil["urutan"] = [{"event_id": e["event_id"], "session_date": e["session_date"],
                        "label": e["label"], "level": e["level"], "p": e["P"]["GB"],
                        "b0": e["P"]["B0"], "b1": e["P"]["B1"], "E": E[e["event_id"]],
                        "rek": e["rek"]["GB"][prm.delta]} for e in ev]
    return hasil


def cek(nama, nilai, acuan):
    if abs(nilai - acuan) > TOL:
        raise SystemExit(f"{nama}: {nilai:.10f} ≠ acuan {acuan:.10f}")
    print(f"  cek {nama}: {nilai:.6f} = acuan")


def main(runs_dir):
    args = SimpleNamespace(config="configs/tesis.json", runs_dir=Path(runs_dir), kunci_dir=None,
                           reference=None, tanpa_acuan=False)
    K = utama._siapkan(args)
    rantai = protokol.cek_kunci_1(K.kunci_dir)
    prm = evaluasi.muat_param(K.kunci_dir, rantai["ketetapan"])
    segel = protokol.cek_segel(K.p_gb, K.k_gb, K.sumber_gb, K.p_lstm, K.k_lstm, K.sumber_lstm,
                               K.kunci_dir)
    pemb = segel["GB"]["param"]["pembanding_akhir_dev"]
    out = K.p_gb.run_root / "model" / "eksplorasi_fvg"
    param, _ = uji.verifikasi_model_akhir(out)
    tujuan = out / "evaluasi_model_a"
    tujuan.mkdir(exist_ok=True)

    rows_oof, tahun_oof = set_oof(K, out, param, prm, pemb)
    rows_cal = set_calib(K, out, param, prm, pemb)
    # Berkas keluaran pembukaan uji (sudah dibuka 30 Nov); dibaca sebagai teks karena loader
    # `load_model_csv` menolak baris sesudah 2024 secara sengaja.
    rows_uji = uji._baca_teks((out / "uji" / FOLDER_UJI / "prediksi_uji_A.csv").read_text("utf-8"))
    sets = {"oof": (rows_oof, tahun_oof),
            "calib": (rows_cal, {r["event_id"]: "2024" for r in rows_cal}),
            "uji": (rows_uji, {r["event_id"]: r["session_date"][:4] for r in rows_uji})}
    hasil = {}
    for nama, (rows, kel) in sets.items():
        print(f"[{nama}] n={len(rows)}")
        h = evaluasi_satu.evaluasi(rows, "GB", prm)
        h["tambahan"] = tambahan(rows, prm, kel)
        hasil[nama] = h
        (tujuan / f"baris_{nama}.csv").write_text(
            common.csv_text(rows, evaluasi_satu.kolom("GB", prm.delta_grid)), encoding="utf-8")

    abl = json.loads((out / "output" / "ablation_rekonsiliasi.json").read_text())
    cek("OOF log loss vs ablation", hasil["oof"]["rq1"]["model"]["GB"]["log_loss"], abl["A"]["ll_oof"])
    cek("kalibrasi log loss vs model akhir", hasil["calib"]["rq1"]["model"]["GB"]["log_loss"],
        param["model"]["A"]["calib"]["sesudah"]["log_loss"])
    met = json.loads((out / "uji" / FOLDER_UJI / "metrik.json").read_text())["hasil"]["A"]
    for k in ("log_loss", "brier"):
        cek(f"uji {k} vs metrik.json", hasil["uji"]["rq1"]["model"]["GB"][k],
            met["rq1"]["model"]["GB"][k])
    for b_ini, b_acuan in zip(hasil["uji"]["rq2"]["model"]["GB"]["per_spread"],
                              met["rq2"]["model"]["GB"]["per_spread"]):
        for k, v in b_ini["selisih"].items():
            cek(f"uji ΔR {k} spread {b_ini['spread']:g}", v["rerata"], b_acuan["selisih"][k]["rerata"])
    hasil["meta"] = {"tau": param["model"]["A"]["tau"], "m_rev": param["model"]["A"]["m_rev"],
                     "m_cont": param["model"]["A"]["m_cont"],
                     "konfigurasi": param["model"]["A"]["konfigurasi"],
                     "calib_sebelum_tau": param["model"]["A"]["calib"]["sebelum"],
                     "spread_gambar": list(prm.spread_gambar), "folder_uji": FOLDER_UJI}
    (tujuan / "metrik_model_a.json").write_text(
        json.dumps(hasil, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"[selesai] {tujuan}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
