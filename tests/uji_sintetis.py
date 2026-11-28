"""Run sintetis untuk tes eksekusi uji (bukan berkas tes): data dev/calib, kunci uji tersegel,
segel Kunci-2 tiruan, dan pekerja prediksi palsu tanpa lightgbm maupun torch."""
import datetime as dt
import hashlib
import json
import math

import gb_sintetis

BAR_COLS = gb_sintetis.BAR_COLS + ["hours_since_prev", "missing_before"]
EVENT_COLS = gb_sintetis.EVENT_COLS + ["decision_k", "horizon_T", "is_valid"]
AWAL = dt.date(2023, 11, 1)
N_SESI = 372                       # Nov 2023 s.d. awal April 2025: ada dev, calib, dan test
DELTA_GRID = [0.0, 0.1, 0.2, 0.3]
M = {"m_rev": 0.5, "m_cont": -0.25}
PELUANG_B0 = {"Reversal": 0.22, "Continuation": 0.57, "Netral": 0.21}
PEMBANDING = {"B0": {"peluang": PELUANG_B0},
              "B1": {"terpenuhi": {"peluang": {"Reversal": 0.25, "Continuation": 0.48, "Netral": 0.27}},
                     "tidak_terpenuhi": {"peluang": {"Reversal": 0.22, "Continuation": 0.58,
                                                     "Netral": 0.20}}}}


def buat_data(seed=5):
    """(bars teks, events teks) sintetis: satu event per sesi mulai sesi ke-21, berselang level."""
    from pdhl_data import common

    bars = gb_sintetis.make_bars(N_SESI, seed=seed, start=AWAL)
    events = []
    for s in range(20, N_SESI):
        # Event sesi terakhir diletakkan 3 bar sebelum akhir data: jendela labelnya (T = 8) terpotong.
        t = 23 * s + (20 if s == N_SESI - 1 else (3, 9, 14)[s % 3])
        e = gb_sintetis.make_event(bars, t, ("PDH", "PDL")[s % 2],
                                   split=common.split_of(bars[t]["session_date"]))
        events.append({**e, "decision_k": "0", "horizon_T": "8", "is_valid": "true"})
    teks = [{**{k: common.fmt(v) for k, v in b.items()}, "hours_since_prev": "1.0",
             "missing_before": "false"} for b in bars]
    return teks, events


def tulis_run(run_paths, cfg, seed=5):
    """Tulis `data/` (bar, event, label dev/calib) dan `kunci_uji/` tersegel ke `run_paths`.

    Satu event uji ditandai tidak valid, dan event uji valid terakhir sengaja punya jendela label
    yang melewati akhir data. Mengembalikan dict berisi event uji valid dan jumlahnya."""
    from pdhl_data import common, labels, split

    bars, events = buat_data(seed)
    dc = [b for b in bars if b["session_date"] <= common.CALIB_END.isoformat()]
    uji_bars = bars[len(dc):]
    uji = [e for e in events if e["split"] == "test"]
    uji[3] = {**uji[3], "is_valid": "false"}
    data = run_paths.data
    data.mkdir(parents=True, exist_ok=True)
    berkas = {"bars_devcalib.csv": common.csv_text(dc, BAR_COLS),
              "sessions_devcalib.csv": "session_date,split\n2024-01-02,calib\n"}
    for s in ("dev", "calib"):
        berkas[f"events_{s}.csv"] = common.csv_text([e for e in events if e["split"] == s], EVENT_COLS)
    for nama, teks in berkas.items():
        (data / nama).write_text(teks)
    rows, _ = labels.label_events([e for e in events if e["split"] != "test"],
                                  common.read_csv(data / "bars_devcalib.csv"), cfg["label"])
    for s in ("dev", "calib"):
        common.write_csv(data / f"labels_{s}.csv", [r for r in rows if r["split"] == s],
                         labels.LABEL_COLS)

    valid = [e for e in uji if e["is_valid"] == "true"]
    skrip = {f"pdhl_data/{n}": common.sha256_file(split.PACKAGE_DIR / n) for n in split.SCRIPTS}
    skrip["pdhl_data/events.py"] = ("f9d9f6a7d28032fd910a477d51d379a460cc2ee25d590097f480c343065af"
                                    "3c6")                      # pengecualian yang ditetapkan
    info = {"aturan": cfg["lock"]["aturan"], "konfigurasi": cfg["name"],
            cfg["lock"]["kunci_key"]: split.lock_params(cfg),
            "event_uji": {"semua": len(uji), "valid": len(valid),
                          "valid_per_level": {lv: sum(e["level_type"] == lv for e in valid)
                                              for lv in ("PDH", "PDL")},
                          "sha256_event_id_valid": common.sha256_ids(e["event_id"] for e in valid),
                          "rentang_session_date": [uji[0]["session_date"], uji[-1]["session_date"]]},
            "bar_uji": {"jumlah": len(uji_bars)},
            "berkas_pemodelan": {n: split.file_entry(t) for n, t in berkas.items()},
            "skrip": skrip, "git": None}
    split.write_lock(run_paths.lock,
                     {"events_test.csv": common.csv_text(uji, EVENT_COLS),
                      "bars_test.csv": common.csv_text(uji_bars, BAR_COLS),
                      "sessions_test.csv": "session_date,split\n2025-01-02,test\n"},
                     info, manifest_name=cfg["lock"]["manifest"], readme="uji sintetis\n")
    return {"valid": valid, "n_semua": len(uji), "n_calib": sum(e["split"] == "calib" for e in events)}


def segel_palsu(folder):
    """Bentuk yang dikembalikan `protokol.cek_segel`, tanpa segel sungguhan."""
    param = {"aturan_keputusan": {"delta_grid": DELTA_GRID, "delta_utama": 0.1, **M},
             "pembanding_akhir_dev": PEMBANDING}
    return {m: {"dir": folder / m, "param": param, "manifest_sha256": c * 64,
                "dikunci_pada": "2026-11-28T00:00:00+07:00"} for m, c in (("GB", "a"), ("LSTM", "b"))}


def _softmax(z):
    e = [math.exp(v - max(z)) for v in z]
    return [v / sum(e) for v in e]


def _prediksi(nama, e):
    h = hashlib.sha256(f"{nama}:{e['event_id']}".encode()).digest()
    z = [h[i] / 128 - 1 for i in range(3)]
    p = _softmax(z)
    e_rev = 2 * p[0] - p[1] + p[2] * M["m_rev"]
    e_cont = 0.5 * p[1] - p[0] + p[2] * M["m_cont"]
    rek = {}
    for d in DELTA_GRID:
        if max(e_rev, e_cont) < d or e_rev == e_cont:
            rek[f"{d:g}"] = "Abstain"
        else:
            rek[f"{d:g}"] = "Reversal" if e_rev > e_cont else "Continuation"
    return {"event_id": e["event_id"], "z": z, "p": p, "E": [e_rev, e_cont], "rek": rek}


def _f13(e):
    from model.gradient_boosting import fitur

    f13 = fitur.wick_penolakan(*(float(e[f"touch_{k}"]) for k in ("open", "high", "low", "close")),
                               int(e["direction_d"]))
    return f13, fitur.b1_terpenuhi(f13, 2 / 3)


def buat_pekerja(nama, catatan=None, gagal_bila=None, benih=""):
    """Pekerja palsu (`masukan` -> keluaran). `catatan` menampung masukan yang diterima;
    `gagal_bila(masukan)` benar membuat pekerja melempar galat; `benih` lain menghasilkan prediksi
    lain dengan bentuk keluaran yang sama (meniru model yang berubah)."""
    from model.gradient_boosting import walk_forward as wf
    from pdhl_data import common

    def pekerja(masukan):
        if catatan is not None:
            catatan.append(json.loads(json.dumps(masukan)))
        if gagal_bila is not None and gagal_bila(masukan):
            raise RuntimeError(f"pekerja {nama} sengaja gagal")
        out = []
        for e in masukan["events"]:
            f13, b1 = _f13(e)
            ev = _prediksi(nama + benih, e)
            if nama == "GB":
                ev.update({"fitur": {"event_id": e["event_id"],
                                     "f13_wick_penolakan": common.fmt(f13),
                                     "b1_terpenuhi": common.fmt(b1)},
                           "kosong": [], "shap": [[0.0] * (len(wf.kolom_fitur()) + 1)] * 3})
            else:
                ev.update({"f13": f13, "b1": b1})
            out.append(ev)
        hasil = {"model": nama, "lingkungan": {"python": "uji"}, "events": out}
        if nama == "GB":
            hasil.update({"kolom_shap": wf.kolom_fitur() + ["dasar"], "selisih_aditivitas_shap": 0.0})
        return hasil

    return pekerja
