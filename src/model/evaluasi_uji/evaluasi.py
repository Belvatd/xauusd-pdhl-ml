"""Evaluasi RQ1 dan RQ2 dari berkas prediksi beku.

Masukan hanya baris `prediksi_uji_beku.csv` (teks) dan parameter terkunci; tidak ada model, fitur,
atau data uji lain yang dibaca di sini. Kriteria per model (docs/KETETAPAN_PENELITIAN.md §1, §6, §7):

    RQ1 didukung  bila batas atas interval 95% D_k < 0 untuk B0 dan B1,
                  D_k = rata-rata (log loss model − log loss B_k) pada event uji yang sama.
    RQ2 didukung pada spread S bila batas bawah interval 95% ΔR̄(S) > 0 untuk SM − S0 dan SM − S1.

Semua interval berasal dari satu matriks indeks bootstrap klaster mingguan yang dipakai bersama oleh
kedua model, kedua RQ, dan semua spread.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

from pdhl_data import common
from pdhl_data.common import CLASSES

from . import bootstrap, metrik_peluang as mp, metrik_strategi as ms
from .beku import MODEL, SINGKAT

NAMA = {"gb": "GB", "lstm": "LSTM"}
MODELS = tuple(NAMA[m] for m in MODEL)
PEMBANDING = ("B0", "B1")
ACUAN = ("S0", "S1")
LEVEL = ("PDH", "PDL")
DIDUKUNG, TIDAK = "didukung", "tidak didukung"


@dataclass(frozen=True)
class Param:
    a: float
    b: float
    clip: float
    n_bin: int
    delta: float
    delta_grid: tuple
    spread: tuple
    boot_n: int
    boot_seed: int
    tingkat: float
    tingkat_sensitivitas: float
    spread_gambar: tuple


def muat_param(kunci_dir, ketetapan):
    """Parameter evaluasi dari arsip Kunci-1 (label, analisis, dan ketetapan eksekusi)."""
    kunci_dir = Path(kunci_dir)
    label = json.loads((kunci_dir / "kunci_1.json").read_text(encoding="utf-8"))
    rq2 = json.loads((kunci_dir / "kunci_1_rq2.json").read_text(encoding="utf-8"))
    rq21, sup, boot = rq2["rq2_1"], rq2["pendukung"], rq2["rq2_1"]["bootstrap"]
    if boot["klaster"] != "week_start" or boot["interval"] != "persentil":
        raise ValueError("bootstrap Kunci-1 harus klaster week_start dengan interval persentil")
    return Param(a=float(label["a"]), b=float(label["b"]), clip=float(rq21["clip_probabilitas"]),
                 n_bin=int(rq21["ece_bin"]), delta=float(sup["delta_utama"]),
                 delta_grid=tuple(float(d) for d in sup["delta_grid"]),
                 spread=tuple(float(s) for s in sup["spread_usd"]), boot_n=int(boot["n"]),
                 boot_seed=int(boot["seed"]), tingkat=float(boot["tingkat"]),
                 tingkat_sensitivitas=float(ketetapan["bootstrap"]["tingkat_sensitivitas"]),
                 spread_gambar=tuple(float(s) for s in
                                     ketetapan["konvensi"]["spread_gambar_r_kumulatif"]))


# ---------------------------------------------------------------- urai baris beku
def _peluang(r, awalan):
    return [float(r[f"{awalan}_p_{SINGKAT[k]}"]) for k in CLASSES]


def urai(rows, delta_grid):
    """Baris teks CSV -> event bertipe, diurutkan menurut (decision_ts_ny, event_id)."""
    if not rows:
        raise ValueError("berkas prediksi beku kosong")
    out = []
    for r in rows:
        if r["label"] not in CLASSES or r["level_type"] not in LEVEL:
            raise ValueError(f"{r['event_id']}: label/level tidak dikenal")
        P = {"B0": _peluang(r, "b0"), "B1": _peluang(r, "b1"),
             **{NAMA[m]: _peluang(r, m) for m in MODEL}}
        for nama, p in P.items():
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in p) or abs(math.fsum(p) - 1) > 1e-8:
                raise ValueError(f"{r['event_id']}: peluang {nama} tidak valid")
        rek = {"S0": r["s0_rek"], "S1": r["s1_rek"],
               **{NAMA[m]: {d: r[f"{m}_rek_{d:g}"] for d in delta_grid} for m in MODEL}}
        out.append({"event_id": r["event_id"], "session_date": r["session_date"],
                    "ts": r["decision_ts_ny"], "level": r["level_type"], "label": r["label"],
                    "atr": float(r["atr14_h1"]), "R_rev": float(r["R_rev"]),
                    "R_cont": float(r["R_cont"]), "b1": common.parse_bool(r["b1_terpenuhi"]),
                    "offset": int(r["barrier_bar_offset"]) if r["barrier_bar_offset"] else None,
                    "P": P, "rek": rek})
    if len({e["event_id"] for e in out}) != len(out):
        raise ValueError("event_id ganda di berkas prediksi beku")
    return sorted(out, key=lambda e: (e["ts"], e["event_id"]))


# ---------------------------------------------------------------- RQ1
def _ll(ev, nama, clip):
    return [mp.log_loss(e["P"][nama], e["label"], clip) for e in ev]


def _ringkas_peluang(ev, nama, prm):
    labels = [e["label"] for e in ev]
    out = mp.ringkas([e["P"][nama] for e in ev], labels, prm.clip, prm.n_bin)
    out["per_level"] = {}
    for lv in LEVEL:
        sub = [e for e in ev if e["level"] == lv]
        out["per_level"][lv] = (mp.ringkas([e["P"][nama] for e in sub], [e["label"] for e in sub],
                                           prm.clip, prm.n_bin, False) if sub else None)
    out["klasifikasi"] = mp.klasifikasi([e["P"][nama] for e in ev], labels)
    return out


def _putusan_rq1(selisih):
    return DIDUKUNG if all(selisih[k]["ik_atas"] < 0 for k in PEMBANDING) else TIDAK


# ---------------------------------------------------------------- RQ2
def _strategi(ev, prm):
    """Rekomendasi, R kotor, dan koefisien biaya setiap strategi: SM per model, S0, S1."""
    reks = {"S0": [e["rek"]["S0"] for e in ev], "S1": [e["rek"]["S1"] for e in ev],
            **{f"SM_{M}": [e["rek"][M][prm.delta] for e in ev] for M in MODELS}}
    return {nama: (rk, *ms.deret(rk, ev, prm.a, prm.b)) for nama, rk in reks.items()}


def _rq2_model(M, ev, strat, selang, prm):
    labels = [e["label"] for e in ev]
    nama = {"SM": f"SM_{M}", "S0": "S0", "S1": "S1"}
    per_spread = []
    for S in prm.spread:
        baris = {"spread": S, "strategi": {}, "selisih": {}}
        for k, kunci in nama.items():
            rk, R, c = strat[kunci]
            baris["strategi"][k] = {**ms.ringkas(rk, R, c, S, labels),
                                    "maks_drawdown": ms.drawdown(ms.bersih(R, c, S))["maks_drawdown"]}
        for k in ACUAN:
            s = selang[f"r:{M}:SM-{k}:{S:g}"]
            baris["selisih"][f"SM-{k}"] = {**s, "tafsir": ms.tafsir(s["ik_bawah"], s["ik_atas"])}
        baris["putusan"] = (DIDUKUNG if all(v["tafsir"] == ms.LEBIH_BAIK
                                            for v in baris["selisih"].values()) else TIDAK)
        per_spread.append(baris)
    _, R_sm, c_sm = strat[nama["SM"]]
    impas = {k: ms.impas(*strat[kunci][1:]) for k, kunci in nama.items()}
    impas_selisih = {f"SM-{k}": ms.impas_selisih(R_sm, c_sm, *strat[k][1:]) for k in ACUAN}
    kurva = []
    for d in prm.delta_grid:
        rk = [e["rek"][M][d] for e in ev]
        R, c = ms.deret(rk, ev, prm.a, prm.b)
        kurva.append({"delta": d, "per_spread": [{"spread": S, **ms.ringkas(rk, R, c, S, labels)}
                                                 for S in prm.spread]})
    kumulatif = {f"{S:g}": {k: ms.drawdown(ms.bersih(*strat[kunci][1:], S))["kurva"]
                            for k, kunci in nama.items()} for S in prm.spread_gambar}
    return {"per_spread": per_spread, "spread_didukung": [b["spread"] for b in per_spread
                                                          if b["putusan"] == DIDUKUNG],
            "impas": impas, "impas_selisih": impas_selisih, "kurva_delta": kurva,
            "r_kumulatif": kumulatif}


# ---------------------------------------------------------------- pendukung
def _deskriptif(ev):
    tahun = sorted({e["session_date"][:4] for e in ev})
    per_tahun = {t: {"n": sum(e["session_date"][:4] == t for e in ev),
                     **{k: sum(e["session_date"][:4] == t and e["label"] == k for e in ev)
                        for k in CLASSES}} for t in tahun}
    offset = {str(o): sum(e["offset"] == o for e in ev)
              for o in sorted({e["offset"] for e in ev if e["offset"] is not None})}
    return {"per_tahun": per_tahun, "waktu_hingga_barrier": offset,
            "n_netral": sum(e["offset"] is None for e in ev),
            "per_level": {lv: sum(e["level"] == lv for e in ev) for lv in LEVEL},
            "b1_terpenuhi": sum(e["b1"] for e in ev)}


def _kesepakatan(a, b):
    m = {x: {y: 0 for y in ms.AKSI} for x in ms.AKSI}
    for x, y in zip(a, b):
        m[x][y] += 1
    return {"matriks": m, "proporsi_sepakat": sum(m[x][x] for x in ms.AKSI) / len(a),
            "n_berlawanan_arah": m["Reversal"]["Continuation"] + m["Continuation"]["Reversal"]}


# ---------------------------------------------------------------- tahap
def evaluasi(rows, prm):
    """Seluruh angka laporan dari baris prediksi beku. Mengembalikan dict siap-JSON."""
    ev = urai(rows, prm.delta_grid)
    tanggal = [e["session_date"] for e in ev]
    labels = [e["label"] for e in ev]
    ll = {nama: _ll(ev, nama, prm.clip) for nama in (*MODELS, *PEMBANDING)}
    strat = _strategi(ev, prm)

    seri = {}
    for M in MODELS:
        for k in PEMBANDING:
            seri[f"ll:{M}-{k}"] = [x - y for x, y in zip(ll[M], ll[k])]
        _, R_sm, c_sm = strat[f"SM_{M}"]
        for S in prm.spread:
            nb_sm = ms.bersih(R_sm, c_sm, S)
            for k in ACUAN:
                seri[f"r:{M}:SM-{k}:{S:g}"] = [x - y for x, y in
                                               zip(nb_sm, ms.bersih(*strat[k][1:], S))]
    seri["ll:LSTM-GB"] = [x - y for x, y in zip(ll["LSTM"], ll["GB"])]
    for S in prm.spread:
        seri[f"r:SM_GB-SM_LSTM:{S:g}"] = [x - y for x, y in zip(
            ms.bersih(*strat["SM_GB"][1:], S), ms.bersih(*strat["SM_LSTM"][1:], S))]

    minggu, _ = bootstrap.klaster(tanggal)
    indeks = bootstrap.indeks_bootstrap(len(minggu), prm.boot_n, prm.boot_seed)
    selang, n_minggu = bootstrap.selang(seri, tanggal, indeks, prm.tingkat,
                                        tingkat_lain=(prm.tingkat_sensitivitas,))
    kunci_sens = f"ik_{prm.tingkat_sensitivitas:g}"

    rq1 = {"pembanding": {k: _ringkas_peluang(ev, k, prm) for k in PEMBANDING}, "model": {}}
    rq2 = {"model": {}, "titik_impas_presisi_reversal": prm.b / (prm.a + prm.b)}
    for M in MODELS:
        sel = {k: selang[f"ll:{M}-{k}"] for k in PEMBANDING}
        rq1["model"][M] = {
            **_ringkas_peluang(ev, M, prm), "selisih": sel, "putusan": _putusan_rq1(sel),
            "putusan_sensitivitas": (DIDUKUNG if all(sel[k][kunci_sens][1] < 0 for k in PEMBANDING)
                                     else TIDAK)}
        rq2["model"][M] = _rq2_model(M, ev, strat, selang, prm)

    d_ll = selang["ll:LSTM-GB"]
    banding = {
        "log_loss_LSTM_minus_GB": {**d_ll, "tafsir": _tafsir_ll(d_ll)},
        "r_bersih_SM_GB_minus_SM_LSTM": [
            {"spread": S, **selang[f"r:SM_GB-SM_LSTM:{S:g}"],
             "tafsir": ms.tafsir(selang[f"r:SM_GB-SM_LSTM:{S:g}"]["ik_bawah"],
                                 selang[f"r:SM_GB-SM_LSTM:{S:g}"]["ik_atas"])} for S in prm.spread],
        "kesepakatan_SM": _kesepakatan(strat["SM_GB"][0], strat["SM_LSTM"][0]),
    }
    return {
        "n": len(ev), "n_minggu": n_minggu, "rentang_session_date": [min(tanggal), max(tanggal)],
        "jumlah_kelas": {k: labels.count(k) for k in CLASSES},
        "parameter": {"a": prm.a, "b": prm.b, "clip": prm.clip, "ece_bin": prm.n_bin,
                      "delta": prm.delta, "delta_grid": list(prm.delta_grid),
                      "spread_usd": list(prm.spread),
                      "bootstrap": {"n": prm.boot_n, "seed": prm.boot_seed, "tingkat": prm.tingkat,
                                    "tingkat_sensitivitas": prm.tingkat_sensitivitas,
                                    "klaster": "week_start (Senin dari session_date)",
                                    "n_minggu": n_minggu}},
        "rq1": rq1, "rq2": rq2, "gb_vs_lstm": banding, "deskriptif": _deskriptif(ev),
        "urutan_event": [e["event_id"] for e in ev],
    }


def _tafsir_ll(s):
    """Selisih log loss LSTM − GB: negatif berarti LSTM lebih baik."""
    if s["ik_atas"] < 0:
        return "LSTM lebih baik"
    if s["ik_bawah"] > 0:
        return "GB lebih baik"
    return ms.TIDAK_SIMPUL
