"""Evaluasi RQ1 dan RQ2 untuk SATU model (GB atau LSTM) pada data uji.

Dipakai `buka_per_model`. Aturan, parameter, dan fungsi metriknya sama dengan `evaluasi.evaluasi`
(Kunci-1, bootstrap klaster mingguan dengan seed terkunci); bedanya hanya:

- baris prediksi hanya memuat kolom satu model (plus B0, B1, S0, S1);
- tidak ada bagian perbandingan GB vs LSTM.

Karena setiap deret bootstrap dihitung terpisah dari matriks indeks yang sama, angka per model di sini
harus identik dengan angka model itu di evaluasi gabungan. `cocokkan` memeriksa hal itu terhadap
berkas beku dan rekonsiliasi evaluasi tersegel bila keduanya ada.
"""
import json
import math

from pdhl_data import common
from pdhl_data.common import CLASSES

from . import beku, bootstrap, evaluasi as ev_mod, metrik_strategi as ms
from .beku import SINGKAT

KODE = {"GB": "gb", "LSTM": "lstm"}
COCOK, BEDA, TIDAK_ADA = "COCOK", "BEDA", "TIDAK ADA ACUAN"


def kolom(M, delta_grid):
    """Kolom `prediksi_uji_beku.csv` tanpa kolom model lain."""
    lain = tuple(f"{m}_" for m in beku.MODEL if m != KODE[M])
    return [c for c in beku.kolom_prediksi(delta_grid) if not c.startswith(lain)]


def _f13_b1(M, e):
    if M == "GB":
        return float(e["fitur"]["f13_wick_penolakan"]), common.parse_bool(e["fitur"]["b1_terpenuhi"])
    return float(e["f13"]), bool(e["b1"])


def rakit(label_rows, keluaran, M, pembanding, delta_grid):
    """Gabungkan label dan keluaran pekerja satu model per event (bentuk baris = `beku.rakit`)."""
    m = KODE[M]
    per = {e["event_id"]: e for e in keluaran["events"]}
    rows = []
    for lab in label_rows:
        eid = lab["event_id"]
        if eid not in per:
            raise ValueError(f"{eid}: berlabel tetapi tidak punya prediksi {M}")
        e = per[eid]
        f13, b1 = _f13_b1(M, e)
        p_b0, p_b1 = beku._peluang_pembanding(pembanding, b1)
        row = {"event_id": eid, "session_date": lab["session_date"],
               "minggu": bootstrap.week_start(lab["session_date"]),
               "decision_ts_ny": lab["decision_ts_ny"], "level_type": lab["level_type"],
               "direction_d": lab["direction_d"], "atr14_h1": lab["atr14_h1"],
               "label": lab["label"], "barrier_bar_offset": lab["barrier_bar_offset"],
               "R_rev": lab["R_rev"], "R_cont": lab["R_cont"], "f13_wick_penolakan": f13,
               "b1_terpenuhi": b1, "s0_rek": "Reversal", "s1_rek": "Reversal" if b1 else ms.ABSTAIN}
        for nama, p in (("b0", p_b0), ("b1", p_b1)):
            row.update({f"{nama}_p_{SINGKAT[k]}": p[j] for j, k in enumerate(CLASSES)})
        row.update({f"{m}_z_{SINGKAT[k]}": e["z"][j] for j, k in enumerate(CLASSES)})
        row.update({f"{m}_p_{SINGKAT[k]}": e["p"][j] for j, k in enumerate(CLASSES)})
        row.update({f"{m}_E_rev": e["E"][0], f"{m}_E_cont": e["E"][1]})
        row.update({f"{m}_rek_{d:g}": e["rek"][f"{d:g}"] for d in delta_grid})
        rows.append(row)
    return rows


def urai(rows, M, delta_grid):
    """Baris teks CSV satu model -> event bertipe, urut (decision_ts_ny, event_id)."""
    if not rows:
        raise ValueError("berkas prediksi kosong")
    m, out = KODE[M], []
    for r in rows:
        if r["label"] not in CLASSES or r["level_type"] not in ev_mod.LEVEL:
            raise ValueError(f"{r['event_id']}: label/level tidak dikenal")
        P = {"B0": ev_mod._peluang(r, "b0"), "B1": ev_mod._peluang(r, "b1"), M: ev_mod._peluang(r, m)}
        for nama, p in P.items():
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in p) or abs(math.fsum(p) - 1) > 1e-8:
                raise ValueError(f"{r['event_id']}: peluang {nama} tidak valid")
        out.append({"event_id": r["event_id"], "session_date": r["session_date"],
                    "ts": r["decision_ts_ny"], "level": r["level_type"], "label": r["label"],
                    "atr": float(r["atr14_h1"]), "R_rev": float(r["R_rev"]),
                    "R_cont": float(r["R_cont"]), "b1": common.parse_bool(r["b1_terpenuhi"]),
                    "offset": int(r["barrier_bar_offset"]) if r["barrier_bar_offset"] else None,
                    "P": P, "rek": {"S0": r["s0_rek"], "S1": r["s1_rek"],
                                    M: {d: r[f"{m}_rek_{d:g}"] for d in delta_grid}}})
    if len({e["event_id"] for e in out}) != len(out):
        raise ValueError("event_id ganda di berkas prediksi")
    return sorted(out, key=lambda e: (e["ts"], e["event_id"]))


def evaluasi(rows, M, prm):
    """Angka RQ1/RQ2 satu model. Kunci dict sama dengan `evaluasi.evaluasi` tanpa `gb_vs_lstm`."""
    ev = urai(rows, M, prm.delta_grid)
    tanggal = [e["session_date"] for e in ev]
    labels = [e["label"] for e in ev]
    ll = {nama: ev_mod._ll(ev, nama, prm.clip) for nama in (M, *ev_mod.PEMBANDING)}
    reks = {"S0": [e["rek"]["S0"] for e in ev], "S1": [e["rek"]["S1"] for e in ev],
            f"SM_{M}": [e["rek"][M][prm.delta] for e in ev]}
    strat = {nama: (rk, *ms.deret(rk, ev, prm.a, prm.b)) for nama, rk in reks.items()}

    seri = {f"ll:{M}-{k}": [x - y for x, y in zip(ll[M], ll[k])] for k in ev_mod.PEMBANDING}
    _, R_sm, c_sm = strat[f"SM_{M}"]
    for S in prm.spread:
        nb_sm = ms.bersih(R_sm, c_sm, S)
        for k in ev_mod.ACUAN:
            seri[f"r:{M}:SM-{k}:{S:g}"] = [x - y for x, y in zip(nb_sm, ms.bersih(*strat[k][1:], S))]

    minggu, _ = bootstrap.klaster(tanggal)
    indeks = bootstrap.indeks_bootstrap(len(minggu), prm.boot_n, prm.boot_seed)
    selang, n_minggu = bootstrap.selang(seri, tanggal, indeks, prm.tingkat,
                                        tingkat_lain=(prm.tingkat_sensitivitas,))
    kunci_sens = f"ik_{prm.tingkat_sensitivitas:g}"
    sel = {k: selang[f"ll:{M}-{k}"] for k in ev_mod.PEMBANDING}
    rq1 = {"pembanding": {k: ev_mod._ringkas_peluang(ev, k, prm) for k in ev_mod.PEMBANDING},
           "model": {M: {**ev_mod._ringkas_peluang(ev, M, prm), "selisih": sel,
                         "putusan": ev_mod._putusan_rq1(sel),
                         "putusan_sensitivitas": (
                             ev_mod.DIDUKUNG if all(sel[k][kunci_sens][1] < 0
                                                    for k in ev_mod.PEMBANDING) else ev_mod.TIDAK)}}}
    rq2 = {"model": {M: ev_mod._rq2_model(M, ev, strat, selang, prm)},
           "titik_impas_presisi_reversal": prm.b / (prm.a + prm.b)}
    return {
        "model": M, "n": len(ev), "n_minggu": n_minggu,
        "rentang_session_date": [min(tanggal), max(tanggal)],
        "jumlah_kelas": {k: labels.count(k) for k in CLASSES},
        "parameter": {"a": prm.a, "b": prm.b, "clip": prm.clip, "ece_bin": prm.n_bin,
                      "delta": prm.delta, "delta_grid": list(prm.delta_grid),
                      "spread_usd": list(prm.spread),
                      "bootstrap": {"n": prm.boot_n, "seed": prm.boot_seed, "tingkat": prm.tingkat,
                                    "tingkat_sensitivitas": prm.tingkat_sensitivitas,
                                    "klaster": "week_start (Senin dari session_date)",
                                    "n_minggu": n_minggu}},
        "rq1": rq1, "rq2": rq2, "deskriptif": ev_mod._deskriptif(ev),
        "urutan_event": [e["event_id"] for e in ev],
    }


# ---------------------------------------------------------------- pencocokan dengan hasil tersegel
def _jalur_beda(a, b, jalur=""):
    """Jalur pertama tempat dua struktur JSON berbeda; None bila sama persis."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{jalur}/{k} (hanya di satu sisi)"
            beda = _jalur_beda(a[k], b[k], f"{jalur}/{k}")
            if beda:
                return beda
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{jalur} (panjang {len(a)} vs {len(b)})"
        for i, (x, y) in enumerate(zip(a, b)):
            beda = _jalur_beda(x, y, f"{jalur}[{i}]")
            if beda:
                return beda
        return None
    return None if a == b else f"{jalur} ({a!r} vs {b!r})"


def cocokkan_prediksi(rows, rows_beku, kolom_satu):
    """Bandingkan teks CSV per event dan per kolom dengan `prediksi_uji_beku.csv`."""
    if rows_beku is None:
        return {"cek": "prediksi vs beku", "status": TIDAK_ADA}
    per_beku = {r["event_id"]: r for r in rows_beku}
    if set(per_beku) != {r["event_id"] for r in rows}:
        return {"cek": "prediksi vs beku", "status": BEDA, "rincian": "himpunan event berbeda"}
    beda = {}
    for r in rows:
        for c in kolom_satu:
            if r[c] != per_beku[r["event_id"]][c]:
                beda[c] = beda.get(c, 0) + 1
    return {"cek": "prediksi vs beku", "status": BEDA if beda else COCOK, "n_event": len(rows),
            "n_kolom": len(kolom_satu), "kolom_beda": beda}


def cocokkan_metrik(h, hasil_tersegel):
    """Bandingkan angka RQ1/RQ2 model ini dengan bagiannya di rekonsiliasi evaluasi tersegel."""
    if hasil_tersegel is None:
        return [{"cek": "metrik vs evaluasi tersegel", "status": TIDAK_ADA}]
    M = h["model"]
    h = json.loads(json.dumps(h, allow_nan=False))
    pasangan = {
        "n dan jumlah kelas": ([h["n"], h["jumlah_kelas"]],
                               [hasil_tersegel["n"], hasil_tersegel["jumlah_kelas"]]),
        "RQ1 pembanding B0/B1": (h["rq1"]["pembanding"], hasil_tersegel["rq1"]["pembanding"]),
        f"RQ1 {M}": (h["rq1"]["model"][M], hasil_tersegel["rq1"]["model"][M]),
        f"RQ2 {M}": (h["rq2"]["model"][M], hasil_tersegel["rq2"]["model"][M]),
        "deskriptif": (h["deskriptif"], hasil_tersegel["deskriptif"]),
    }
    out = []
    for nama, (a, b) in pasangan.items():
        beda = _jalur_beda(a, b)
        out.append({"cek": nama, "status": BEDA if beda else COCOK, **({"rincian": beda} if beda else {})})
    return out
