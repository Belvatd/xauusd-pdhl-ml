"""Pekerja prediksi LSTM (dijalankan dengan interpreter ber-PyTorch).

Meniru alur beku RM-25..RM-27 persis, hanya dengan fungsi dari 13 skrip LSTM yang disegel (tidak ada
yang diubah): sekuens `fitur.hitung_sekuens_event` -> rata-rata logit 5 seed
`arsitektur.prediksi_logits_lstm` -> `kalibrasi.softmax_row(z, τ)` -> peluang dibulatkan 10 desimal
(RM-27 membaca peluang dari CSV) -> `keputusan.nilai_harapan` -> `keputusan.putuskan`. Checkpoint,
scaler, τ, m_rev, m_cont, dan δ hanya diambil dari folder segel Kunci-2.

Tidak ada jalur nilai kosong: bila sekuens sebuah event tidak bisa dihitung, pekerja berhenti dengan
galat (docs/KETETAPAN_PENELITIAN.md §11). Karena pekerja berjalan sebelum pelabelan, kegagalan ini
terjadi tanpa ada label uji yang terlihat.

Masukan JSON: {"segel_dir", "events", "bars", "theta"}. Pekerja tidak menerima label.
"""
import json
import sys
from pathlib import Path

from pdhl_data import common

from ..lstm import arsitektur, fitur, kalibrasi, keputusan, kunci_2, model_akhir
from . import pekerja


def sekuens(events, bars_mentah, lookback):
    bars = fitur.prepare_bars(bars_mentah)
    if any(b["bar_idx"] != i for i, b in enumerate(bars)):
        raise ValueError("bar harus prefiks bar_idx yang kontinu (indeks list = bar_idx)")
    ctx = fitur.build_context(bars)
    return [fitur.hitung_sekuens_event(e, bars, lookback, ctx) for e in events]


def keputusan_event(z, tau, m_rev, m_cont, a, b, deltas):
    """Peluang terkalibrasi dan keputusan satu event, lewat pembulatan CSV seperti RM-26/RM-27."""
    p = kalibrasi.softmax_row(z, tau)
    p_csv = [float(common.fmt(v)) for v in p]
    e_rev, e_cont = keputusan.nilai_harapan(*p_csv, m_rev, m_cont, a, b)
    return {"p": p, "E": [e_rev, e_cont],
            "rek": {f"{d:g}": keputusan.putuskan(e_rev, e_cont, d) for d in deltas}}


def hitung(masukan):
    segel_dir = Path(masukan["segel_dir"])
    param = json.loads((segel_dir / kunci_2.PARAM_NAME).read_text(encoding="utf-8"))
    lingkungan = model_akhir._lingkungan()
    pekerja.cek_lingkungan(param["lingkungan"], lingkungan, ("python", "torch", "numpy"))

    mdl, label, ak = param["model"], param["kunci_1_label"], param["aturan_keputusan"]
    tau = float(param["kalibrasi"]["tau"])
    hasil = sekuens(masukan["events"], masukan["bars"], int(mdl["terpilih"]["lookback_L"]))
    Z = []
    if hasil:
        arsitektur.set_deterministic_seed(mdl["seeds"][0])
        bundle = arsitektur.muat_bundle(
            [segel_dir / n for n in mdl["berkas_checkpoint"]], segel_dir / mdl["berkas_scaler"],
            mdl["terpilih"], mdl["params_tetap"], seeds=mdl["seeds"], device="cpu")
        logit = arsitektur.prediksi_logits_lstm(bundle, [seq for seq, _ in hasil])
        Z = [[float(v) for v in row] for row in logit]

    events = []
    for e, (_, f13), z in zip(masukan["events"], hasil, Z):
        events.append({"event_id": e["event_id"], "z": z, "f13": f13,
                       "b1": fitur.b1_terpenuhi(f13, masukan["theta"]),
                       **keputusan_event(z, tau, ak["m_rev"], ak["m_cont"], float(label["a"]),
                                         float(label["b"]), ak["delta_grid"])})
    return {"model": "LSTM", "lingkungan": lingkungan, "events": events}


if __name__ == "__main__":
    sys.exit(pekerja.utama(hitung, sys.argv[1:]))
