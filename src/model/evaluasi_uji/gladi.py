"""Gladi eksekusi uji pada kalibrasi 2024.

Alur eksekusi uji dijalankan utuh dengan kalibrasi 2024 sebagai pengganti data uji, lalu setiap
keluarannya dicocokkan dengan artefak yang sudah tersimpan dari tahap pemodelan. Data 2024 sudah
pernah dilihat (dipakai untuk τ), jadi gladi tidak membuka informasi baru; gunanya membuktikan bahwa
alur baru (pelabelan, fitur, model yang dimuat dari segel, kalibrasi, aturan keputusan, metrik,
bootstrap) mereproduksi angka yang sudah ada sebelum data uji disentuh.

Status setiap cek (docs/KETETAPAN_PENELITIAN.md §11):
    COCOK     identik per teks CSV (`common.fmt`, 10 desimal) atau per angka dalam toleransi 1e-9
    DEKAT     teks berbeda tetapi selisih terbesar <= 1e-9; diterima dan dilaporkan
    BEDA      di luar toleransi, atau keputusan/label berbeda; eksekusi uji tidak boleh dilanjutkan
    DILEWATI  artefak acuan tidak ada

Gladi lolos hanya bila tidak ada BEDA dan tidak ada cek wajib yang DILEWATI: gerbang sebelum
pembukaan data uji tidak boleh kosong. Satu-satunya cek tidak wajib adalah interval bootstrap, karena
acuannya (`perbandingan_rekonsiliasi.json`) berasal dari perbandingan deskriptif di luar kedua jalur
pemodelan.
"""
import json
from pathlib import Path

from pdhl_data import common

from . import beku

COCOK, DEKAT, BEDA, DILEWATI = "COCOK", "DEKAT", "BEDA", "DILEWATI"
TOL = 1e-9
MINUS = "−"


def _cek(nama, status, ket="", wajib=True):
    return {"cek": nama, "status": status, "keterangan": ket, "wajib": wajib}


def _teks(nama, teks, path):
    path = Path(path)
    if not path.exists():
        return _cek(nama, DILEWATI, f"{path.name} tidak ada")
    acuan = path.read_text()
    if teks == acuan:
        return _cek(nama, COCOK, f"identik dengan {path.name} ({teks.count(chr(10)) - 1} baris)")
    return _cek(nama, BEDA, f"teks berbeda dari {path.name}")


def _kolom(nama, baris, acuan, pasangan, teks=()):
    """Bandingkan kolom angka (`pasangan`: kolom kini -> kolom acuan) dan kolom teks per event."""
    if [r["event_id"] for r in baris] != [r["event_id"] for r in acuan]:
        return _cek(nama, BEDA, "urutan atau himpunan event berbeda")
    beda_teks, n_beda, maks = 0, 0, 0.0
    for r, s in zip(baris, acuan):
        beda_teks += sum(str(r[a]) != s[b] for a, b in teks)
        for a, b in pasangan:
            kini = common.fmt(float(r[a]))
            if kini != s[b]:
                n_beda += 1
                maks = max(maks, abs(float(kini) - float(s[b])))
    if beda_teks:
        return _cek(nama, BEDA, f"{beda_teks} nilai teks (label/keputusan) berbeda")
    if not n_beda:
        return _cek(nama, COCOK, f"{len(baris)} event × {len(pasangan)} kolom identik per teks")
    status = DEKAT if maks <= TOL else BEDA
    return _cek(nama, status, f"{n_beda} nilai berbeda teks, selisih terbesar {maks:.3g}")


def _angka(nama, pasangan):
    """`pasangan`: daftar (keterangan, nilai kini, nilai acuan)."""
    maks, terburuk = 0.0, ""
    for ket, kini, acuan in pasangan:
        if kini is None or acuan is None:
            if kini != acuan:
                return _cek(nama, BEDA, f"{ket}: {kini} vs {acuan}")
            continue
        selisih = abs(float(kini) - float(acuan)) / max(1.0, abs(float(acuan)))
        if selisih > maks:
            maks, terburuk = selisih, ket
    if maks > TOL:
        return _cek(nama, BEDA, f"{terburuk}: selisih relatif {maks:.3g}")
    return _cek(nama, COCOK, f"{len(pasangan)} angka, selisih relatif terbesar {maks:.3g}")


def _json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cocokkan_alur(hasil, paths_gb, paths_lstm, delta):
    """Label, fitur, skor, peluang, nilai harapan, dan keputusan terhadap artefak tersimpan."""
    d = f"{delta:g}"
    baris = hasil.baris
    out = [
        _teks("label kalibrasi", hasil.berkas[beku.LABEL], paths_gb.input / "labels_calib.csv"),
        _teks("fitur GB kalibrasi", hasil.berkas[beku.FITUR_GB], paths_gb.data / "features_calib.csv"),
    ]
    p = paths_gb.data / "model_akhir_calib.csv"
    out.append(_cek("prediksi GB", DILEWATI, f"{p.name} tidak ada") if not p.exists() else _kolom(
        "prediksi GB (skor, peluang, E, rekomendasi)", baris, common.load_model_csv(p),
        [(f"gb_{k}", k) for k in ("z_rev", "z_cont", "z_net", "p_rev", "p_cont", "p_net",
                                  "E_rev", "E_cont")] + [("R_rev", "R_rev"), ("R_cont", "R_cont")],
        teks=[("label", "label"), (f"gb_rek_{d}", "rekomendasi")]))
    p = paths_lstm.data / "calib_pred_lstm.csv"
    out.append(_cek("prediksi LSTM", DILEWATI, f"{p.name} tidak ada") if not p.exists() else _kolom(
        "prediksi LSTM (logit, peluang terkalibrasi)", baris, common.load_model_csv(p),
        [(f"lstm_z_{k}", f"logit_{k}") for k in ("rev", "cont", "net")]
        + [(f"lstm_p_{k}", f"p_{k}_cal") for k in ("rev", "cont", "net")],
        teks=[("label", "label"), ("level_type", "level_type")]))
    p = paths_lstm.data / "keputusan_calib_lstm.csv"
    out.append(_cek("keputusan LSTM", DILEWATI, f"{p.name} tidak ada") if not p.exists() else _kolom(
        "keputusan LSTM (E, keputusan)", baris, common.load_model_csv(p),
        [("lstm_E_rev", "E_rev"), ("lstm_E_cont", "E_cont")],
        teks=[(f"lstm_rek_{d}", "keputusan")]))
    return out


def _sm(per_spread):
    baris = next((b for b in per_spread if b["spread"] == 0.0), None)
    if baris is None:
        raise ValueError("grid spread tidak memuat 0; strategi tanpa biaya tidak bisa dicocokkan")
    return baris["strategi"]


def _pratinjau(daftar, delta):
    baris = next((x for x in daftar if x["delta"] == delta), None)
    if baris is None:
        raise ValueError(f"rekonsiliasi GB tidak memuat pratinjau SM untuk delta {delta}")
    return baris


def cocokkan_evaluasi(ev, paths_gb, paths_lstm, run_root):
    """Metrik dan interval bootstrap evaluasi gladi terhadap rekonsiliasi tahap pemodelan."""
    out = []
    gb = _json(paths_gb.output / "model_akhir_rekonsiliasi.json")
    if gb is None:
        out.append(_cek("metrik GB 2024", DILEWATI, "model_akhir_rekonsiliasi.json tidak ada"))
    else:
        m, ses, pc = ev["rq1"]["model"]["GB"], gb["kalibrasi"]["sesudah"], gb["pembanding_calib"]
        pb = ev["rq1"]["pembanding"]
        pasangan = [("log loss", m["log_loss"], ses["log_loss"]), ("Brier", m["brier"], ses["brier"]),
                    *[(f"ECE {k}", m["ece"][k], ses["ece"][k]) for k in m["ece"]],
                    *[(f"log loss {b}", pb[b]["log_loss"], pc[b]["log_loss"]) for b in ("B0", "B1")],
                    *[(f"Brier {b}", pb[b]["brier"], pc[b]["brier"]) for b in ("B0", "B1")]]
        sm = _sm(ev["rq2"]["model"]["GB"]["per_spread"])
        acuan = {"SM": _pratinjau(gb["pratinjau_calib"]["SM"], ev["parameter"]["delta"]),
                 "S0": gb["pratinjau_calib"]["S0"], "S1": gb["pratinjau_calib"]["S1"]}
        for k, a in acuan.items():
            pasangan += [(f"{k} cakupan", sm[k]["cakupan"], a["cakupan"]),
                         (f"{k} R per event", sm[k]["r_per_event"], a["r_per_event"]),
                         (f"{k} n reversal", sm[k]["n_rev"], a["n_rev"])]
        out.append(_angka("metrik dan strategi GB 2024 vs rekonsiliasi RM-25..27", pasangan))
    kal = _json(paths_lstm.output / "kalibrasi_rekonsiliasi.json")
    if kal is None:
        out.append(_cek("metrik LSTM 2024", DILEWATI, "kalibrasi_rekonsiliasi.json tidak ada"))
    else:
        m, cal = ev["rq1"]["model"]["LSTM"], kal["metrik_cal"]
        out.append(_angka("metrik LSTM 2024 vs rekonsiliasi RM-26", [
            ("log loss", m["log_loss"], cal["log_loss"]), ("Brier", m["brier"], cal["brier"]),
            *[(f"ECE {k}", m["ece"][k], cal["ece_per_kelas"][k]) for k in m["ece"]]]))
    banding = _json(Path(run_root) / "model" / "perbandingan" / "output" / "perbandingan_rekonsiliasi.json")
    if banding is None:
        out.append(_cek("interval bootstrap", DILEWATI, "perbandingan_rekonsiliasi.json tidak ada",
                        wajib=False))
    else:
        acuan = banding["calib"]["selisih"]
        kini = {f"GB{MINUS}B0": ev["rq1"]["model"]["GB"]["selisih"]["B0"],
                f"LSTM{MINUS}B0": ev["rq1"]["model"]["LSTM"]["selisih"]["B0"],
                f"LSTM{MINUS}GB": ev["gb_vs_lstm"]["log_loss_LSTM_minus_GB"]}
        cocok_param = (banding["bootstrap"]["n"], banding["bootstrap"]["seed"]) == (
            ev["parameter"]["bootstrap"]["n"], ev["parameter"]["bootstrap"]["seed"])
        pasangan = [(f"{nama} {k}", v[k], acuan[nama][k]) for nama, v in kini.items()
                    if nama in acuan for k in ("rerata", "ik_bawah", "ik_atas")]
        out.append(_angka("interval bootstrap klaster mingguan vs rekonsiliasi perbandingan",
                          pasangan) if cocok_param and pasangan else
                   _cek("interval bootstrap", BEDA, "parameter bootstrap acuan berbeda"))
    return out


def tanpa_beda(cek):
    return all(c["status"] != BEDA for c in cek)


def lolos(cek):
    """Tidak ada BEDA, dan tidak ada cek wajib yang DILEWATI."""
    return tanpa_beda(cek) and not any(c["status"] == DILEWATI and c["wajib"] for c in cek)


def ringkas(cek):
    return "\n".join(f"  [{c['status']:8s}] {c['cek']}: {c['keterangan']}" for c in cek)
