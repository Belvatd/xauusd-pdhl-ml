"""Pekerja prediksi Gradient Boosting (dijalankan dengan interpreter ber-LightGBM).

Meniru alur beku RM-25 persis: fitur dihitung `fitur.hitung_fitur`, ditulis sebagai teks CSV
(pembulatan 10 desimal `common.fmt`), dibaca ulang, di-encode `walk_forward.encode`, lalu
skor mentah -> softmax(z/τ) -> nilai harapan -> rekomendasi dengan fungsi `model_akhir`. Model, τ,
m_rev, m_cont, dan δ hanya diambil dari folder segel Kunci-2.

Nilai fitur kosong (docs/KETETAPAN_PENELITIAN.md §11): diteruskan ke LightGBM sebagai NaN dan dihitung.
`walk_forward.encode` tidak diubah; `encode_uji` membungkusnya.

SHAP: `Booster.predict(pred_contrib=True)` atas skor mentah per kelas; aditivitas terhadap skor
mentah dicek untuk setiap event.

Masukan JSON: {"segel_dir", "events", "bars", "fitur_dev" (opsional, path features_dev.csv)}.
Pekerja tidak menerima label.
"""
import csv
import io
import json
import math
import sys
from pathlib import Path

from pdhl_data import common
from pdhl_data.common import CLASSES

from ..gradient_boosting import fitur, kunci_2, model_akhir as ma, walk_forward as wf
from . import pekerja

TOL_SHAP = 1e-9


def encode_uji(fitur_row):
    """`walk_forward.encode` yang meneruskan nilai numerik kosong sebagai NaN.

    Mengembalikan (vektor, nama kolom yang kosong). Baris tanpa nilai kosong identik dengan
    `walk_forward.encode`."""
    kosong = [c for c in wf.NUMERIK if fitur_row[c] == ""]
    if not kosong:
        return wf.encode(fitur_row), []
    x = wf.encode({**fitur_row, **{c: "0" for c in kosong}})
    kolom = wf.kolom_fitur()
    for c in kosong:
        x[kolom.index(c)] = math.nan
    return x, kosong


def baris_fitur(events, bars_mentah, theta):
    """Fitur setiap event sebagai baris teks CSV (sama dengan isi `features_<split>.csv`)."""
    bars = fitur.prepare_bars(bars_mentah)
    if any(b["bar_idx"] != i for i, b in enumerate(bars)):
        raise ValueError("bar harus prefiks bar_idx yang kontinu (indeks list = bar_idx)")
    ctx = fitur.build_context(bars)
    rows = [fitur.hitung_fitur(e, bars, ctx, theta) for e in events]
    teks = common.csv_text(rows, fitur.OUT_COLS)
    return list(csv.DictReader(io.StringIO(teks, newline="")))


def _shap(model, np, X, Z):
    """Kontribusi per kelas, bentuk [N][kelas][kolom + 1]; unsur terakhir = nilai dasar."""
    n_kol = len(wf.kolom_fitur())
    mentah = model.predict(np.asarray(X, dtype=float), pred_contrib=True)
    arr = np.asarray(mentah, dtype=float).reshape(len(X), len(CLASSES), n_kol + 1)
    selisih = float(np.max(np.abs(arr.sum(axis=2) - np.asarray(Z, dtype=float)))) if len(X) else 0.0
    if selisih > TOL_SHAP:
        raise RuntimeError(f"SHAP tidak aditif terhadap skor mentah (selisih {selisih})")
    return [[[float(v) for v in kelas] for kelas in ev] for ev in arr], selisih


def _kelompok_fitur():
    """Fitur asal -> indeks kolom matriks (one-hot f04/f05 dijumlahkan per fitur asal)."""
    kolom = wf.kolom_fitur()
    return {c: [i for i, k in enumerate(kolom) if k == c or k.startswith(f"{c}=")]
            for c in fitur.FEATURE_COLS}


def ringkas_shap_dev(model, np, path_fitur_dev):
    """Rata-rata |SHAP| per fitur dan kelas pada dev, dan titik ketergantungan f13 -> Reversal."""
    rows = common.load_model_csv(path_fitur_dev)             # dev saja; loader ber-guard
    X = [wf.encode(r) for r in rows]
    shap, _ = _shap(model, np, X, ma.skor_mentah(model, X))
    grup = _kelompok_fitur()
    rerata = {k: {c: math.fsum(abs(math.fsum(ev[j][i] for i in idx)) for ev in shap) / len(shap)
                  for c, idx in grup.items()} for j, k in enumerate(CLASSES)}
    i13 = grup["f13_wick_penolakan"][0]
    titik = [[float(r["f13_wick_penolakan"]), ev[0][i13]] for r, ev in zip(rows, shap)]
    return {"n": len(rows), "rerata_abs": rerata, "ketergantungan_f13_reversal": titik}


def hitung(masukan):
    lgb, np = wf._impor_lgbm()
    segel_dir = Path(masukan["segel_dir"])
    param = json.loads((segel_dir / kunci_2.PARAM_NAME).read_text(encoding="utf-8"))
    lingkungan = wf._lingkungan()
    pekerja.cek_lingkungan(param["lingkungan"], lingkungan, ("python", "lightgbm", "numpy"))

    label, ak = param["kunci_1_label"], param["aturan_keputusan"]
    a, b, tau = float(label["a"]), float(label["b"]), float(param["kalibrasi"]["tau"])
    m = {"m_rev": ak["m_rev"], "m_cont": ak["m_cont"]}
    path_model = segel_dir / param["model"]["berkas_model"]
    if common.sha256_file(path_model) != param["model"]["model_sha256"]:
        raise RuntimeError("model beku berbeda dari model_sha256 di segel")
    model = lgb.Booster(model_file=str(path_model))
    kolom = param["fitur"]["kolom_fitur"]
    if (model.num_trees() != param["model"]["jumlah_pohon"] or model.feature_name() != kolom
            or kolom != wf.kolom_fitur()):
        raise RuntimeError("model beku tidak sesuai jumlah pohon atau kolom fitur di segel")

    fitur_rows = baris_fitur(masukan["events"], masukan["bars"], param["fitur"]["theta_b1"])
    terenkode = [encode_uji(r) for r in fitur_rows]
    X = [x for x, _ in terenkode]
    Z = ma.skor_mentah(model, X) if X else []
    if X:
        ma._cek_prediksi([ma.softmax(z) for z in Z], wf.prediksi_lgbm(model, X))
    shap, selisih_shap = _shap(model, np, X, Z) if X else ([], 0.0)

    events = []
    for r, (_, kosong), z, s in zip(fitur_rows, terenkode, Z, shap):
        p = ma.softmax(z, tau)
        e_rev, e_cont = ma.nilai_harapan(p, a, b, m)
        events.append({"event_id": r["event_id"], "fitur": r, "kosong": kosong, "z": z, "p": p,
                       "E": [e_rev, e_cont],
                       "rek": {f"{d:g}": ma.rekomendasi(e_rev, e_cont, d) for d in ak["delta_grid"]},
                       "shap": s})
    out = {"model": "GB", "lingkungan": lingkungan, "kolom_shap": wf.kolom_fitur() + ["dasar"],
           "selisih_aditivitas_shap": selisih_shap, "events": events}
    if masukan.get("fitur_dev"):
        out["shap_dev"] = ringkas_shap_dev(model, np, masukan["fitur_dev"])
    return out


if __name__ == "__main__":
    sys.exit(pekerja.utama(hitung, sys.argv[1:]))
