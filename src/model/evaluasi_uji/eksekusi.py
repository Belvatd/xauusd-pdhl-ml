"""Alur inti eksekusi: prediksi kedua model, lalu pelabelan, lalu perakitan berkas beku.

Alur yang sama dipakai eksekusi uji dan gladi kalibrasi 2024; yang berbeda hanya sumber datanya
(`data_uji.muat_terkunci` atau `data_uji.muat_gladi`). Urutannya disengaja:

1. kedua pekerja memprediksi tanpa menerima label;
2. sidik (SHA-256) prediksi dicatat lewat `sesudah_prediksi` sebelum satu label pun dihitung;
3. baru kemudian event dilabeli dan digabung dengan prediksinya.

Dengan urutan ini, kegagalan pekerja (misalnya sekuens LSTM tidak bisa dihitung) terjadi sebelum ada
hasil uji yang terlihat.
"""
import json
import platform
from dataclasses import dataclass

from pdhl_data import common

from ..gradient_boosting import fitur as gb_fitur
from . import beku, data_uji


# Kolom event yang dibaca kode fitur GB dan LSTM. Kolom lain (mis. metadata validitas jendela label)
# tidak dikirim ke pekerja.
KOLOM_EVENT = ("event_id", "split", "session_date", "level_type", "direction_d", "level_price",
               "pdh", "pdl", "session_open", "touch_bar_idx", "decision_bar_idx", "decision_ts_ny",
               "touch_bar_in_session", "touch_open", "touch_high", "touch_low", "touch_close",
               "entry_price", "atr14_h1", "atr14_d_prev")


@dataclass(frozen=True)
class HasilAlur:
    berkas: dict               # nama berkas -> teks (isi folder beku tanpa ringkasan)
    ringkasan: dict
    baris: list                # baris prediksi (nilai asli sebelum pembulatan CSV)
    label: list
    dikeluarkan: list
    gb: dict
    lstm: dict


def sidik_prediksi(gb, lstm):
    """SHA-256 prediksi kedua model (tanpa label); dicatat sebelum pelabelan."""
    inti = {nama: [[e["event_id"], e["z"], e["p"], e["E"], e["rek"]] for e in out["events"]]
            for nama, out in (("GB", gb), ("LSTM", lstm))}
    return common.sha256_bytes(json.dumps(inti, sort_keys=True, allow_nan=False).encode())


def _cek_urutan(data, keluaran, nama):
    if [e["event_id"] for e in data.events] != [e["event_id"] for e in keluaran["events"]]:
        raise ValueError(f"pekerja {nama} tidak mengembalikan event yang sama dan seurut masukan")


def jalankan_alur(data, segel, label_params, theta, pekerja_gb, pekerja_lstm, *, fitur_dev=None,
                  sesudah_prediksi=None):
    """Prediksi -> sidik -> label -> rakit. `pekerja_*` = fungsi (masukan dict) -> keluaran dict.

    `segel` = hasil `protokol.cek_segel` (folder dan parameter beku kedua model)."""
    dasar = {"events": [{k: e[k] for k in KOLOM_EVENT} for e in data.events],
             "bars": list(data.bars)}
    gb = pekerja_gb({**dasar, "segel_dir": str(segel["GB"]["dir"]),
                     "fitur_dev": str(fitur_dev) if fitur_dev else None})
    lstm = pekerja_lstm({**dasar, "segel_dir": str(segel["LSTM"]["dir"]), "theta": theta})
    _cek_urutan(data, gb, "GB")
    _cek_urutan(data, lstm, "LSTM")
    sidik = sidik_prediksi(gb, lstm)
    if sesudah_prediksi is not None:
        sesudah_prediksi(sidik)

    label_rows, dikeluarkan = data_uji.label_uji(data, label_params)
    param_gb = segel["GB"]["param"]
    delta_grid = [float(d) for d in param_gb["aturan_keputusan"]["delta_grid"]]
    baris = beku.rakit(label_rows, gb, lstm, param_gb["pembanding_akhir_dev"], delta_grid)
    per_gb = {e["event_id"]: e for e in gb["events"]}
    kosong = {r["event_id"]: per_gb[r["event_id"]]["kosong"] for r in label_rows
              if per_gb[r["event_id"]]["kosong"]}
    berkas = {
        beku.PREDIKSI: common.csv_text(baris, beku.kolom_prediksi(delta_grid)),
        beku.LABEL: common.csv_text(label_rows, data_uji.LABEL_COLS),
        beku.FITUR_GB: common.csv_text([per_gb[r["event_id"]]["fitur"] for r in label_rows],
                                       gb_fitur.OUT_COLS),
        beku.SHAP_GB: beku.teks_shap(label_rows, gb),
    }
    ringkasan = {
        "split": data.split, "n_event_semua": data.n_event_semua,
        "n_event_valid": len(data.events), "n_berlabel": len(label_rows),
        "dikeluarkan": [{"event_id": e["event_id"], "alasan": e["purge_reason"]}
                        for e in dikeluarkan],
        "nilai_kosong_gb": kosong, "n_nilai_kosong_gb": sum(len(v) for v in kosong.values()),
        "sidik_prediksi_sebelum_label": sidik,
        "selisih_aditivitas_shap": gb.get("selisih_aditivitas_shap"),
        "lingkungan": {"GB": gb.get("lingkungan"), "LSTM": lstm.get("lingkungan"),
                       "orkestrator": {"python": platform.python_version(),
                                       "platform": platform.platform()}},
        "segel": {m: {"manifest_sha256": segel[m]["manifest_sha256"],
                      "dikunci_pada": segel[m]["dikunci_pada"]} for m in ("GB", "LSTM")},
        "shap_dev": gb.get("shap_dev"),
    }
    return HasilAlur(berkas, ringkasan, baris, label_rows, dikeluarkan, gb, lstm)


def teks_ringkasan(ringkasan):
    return json.dumps(ringkasan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
