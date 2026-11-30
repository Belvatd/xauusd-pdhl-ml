"""Gladi 2024 dan pembukaan data uji untuk label selain Kunci-1 (1/1/12). EKSPLORATIF.

Aturan dicatat di `docs/RENCANA_EKSPLORASI_FVG.md` Bagian 8 sebelum data uji dibuka:

- Perbandingan utama: aturan keputusan model A (δ = 0,1) melawan S2 "selalu continuation", dalam
  R bersih per event pada setiap spread di grid Kunci-1. Model A "mengalahkan S2" bila batas bawah
  IK 95% bootstrap klaster mingguan ΔR̄ > 0 pada setiap spread.
- Pendukung: ketepatan transaksi aturan keputusan (IK Wilson 95%), RQ1/RQ2 seperti evaluasi tesis
  (B0/B1 dihitung ulang dari dev 1/1/12), dan semua angka yang sama untuk model A+F (deskriptif).

Berkas uji dibaca langsung dari `runs/<nama>/kunci_uji/` HANYA dengan bendera `--buka-data-uji`;
SHA-256 tiap berkas dicocokkan dengan manifest kunci uji dan acuan `references/<nama>.json` sebelum
diurai. Prediksi kedua model dicatat di log sebelum label dibaca.
"""
import csv
import dataclasses
import datetime as dt
import io
import json
import math

from model.evaluasi_uji import bootstrap, data_uji, evaluasi, evaluasi_satu, protokol
from model.evaluasi_uji import metrik_strategi as ms
from model.gradient_boosting import pembanding
from pdhl_data import common

from . import uji

BERKAS_UJI = ("events_test.csv", "bars_test.csv", "sessions_test.csv")
UTAMA, DELTA_UTAMA = "A", 0.1


def _baca(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def muat_uji(run_root, reference, label):
    """Data uji (DataEvaluasi) dan baris sesi uji; hash dicek sebelum diurai."""
    lock = run_root / "kunci_uji"
    man = json.loads((lock / "MANIFEST_KUNCI_UJI.json").read_text(encoding="utf-8"))
    isi = {}
    for nama in BERKAS_UJI:
        raw = (lock / nama).read_bytes()
        h = common.sha256_bytes(raw)
        if h != man["berkas"][nama]["sha256"] or h != reference["files"].get(f"kunci_uji/{nama}"):
            raise protokol.ProtokolError(f"{nama}: hash tidak sama dengan manifest/acuan")
        isi[nama] = _baca(raw)
    bars = common.load_model_csv(run_root / "data" / "bars_devcalib.csv") + isi["bars_test.csv"]
    data_uji.cek_bar_kontinu(bars)
    semua = isi["events_test.csv"]
    events = [e for e in semua if common.parse_bool(e["is_valid"])]
    data_uji.cek_event(events, "test", label, man["event_uji"])
    data = data_uji.DataEvaluasi("test", tuple(events), tuple(bars), len(semua),
                                 common.RESEARCH_END.isoformat())
    return data, isi["sessions_test.csv"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def banding_s2(rows, prm):
    """ΔR̄ bersih SM(δ utama) − S2 per spread, IK bootstrap; ketepatan transaksi."""
    ev = evaluasi_satu.urai(rows, "GB", prm.delta_grid)
    sm = [e["rek"]["GB"][DELTA_UTAMA] for e in ev]
    s2 = ["Continuation"] * len(ev)
    R_sm, c_sm = ms.deret(sm, ev, prm.a, prm.b)
    R_s2, c_s2 = ms.deret(s2, ev, prm.a, prm.b)
    seri = {f"{S:g}": [x - y for x, y in zip(ms.bersih(R_sm, c_sm, S), ms.bersih(R_s2, c_s2, S))]
            for S in prm.spread}
    tanggal = [e["session_date"] for e in ev]
    minggu, _ = bootstrap.klaster(tanggal)
    indeks = bootstrap.indeks_bootstrap(len(minggu), prm.boot_n, prm.boot_seed)
    sel, n_minggu = bootstrap.selang(seri, tanggal, indeks, prm.tingkat)
    trans = [(k, e["label"]) for k, e in zip(sm, ev) if k != ms.ABSTAIN]
    benar = sum(k == lab for k, lab in trans)
    n_cont = sum(e["label"] == "Continuation" for e in ev)
    return {
        "delta": DELTA_UTAMA, "n": len(ev), "n_minggu": n_minggu,
        "per_spread": {S: {**sel[S], "R_sm": sum(ms.bersih(R_sm, c_sm, float(S))) / len(ev),
                           "R_s2": sum(ms.bersih(R_s2, c_s2, float(S))) / len(ev)} for S in sel},
        "mengalahkan_s2": all(sel[S]["ik_bawah"] > 0 for S in sel),
        "transaksi": {"n": len(trans), "n_rev": sum(k == "Reversal" for k, _ in trans),
                      "n_cont": sum(k == "Continuation" for k, _ in trans), "benar": benar,
                      "ketepatan": benar / len(trans) if trans else None,
                      "ik_wilson": wilson(benar, len(trans))},
        "s2_ketepatan": n_cont / len(ev), "s2_ik_wilson": wilson(n_cont, len(ev)),
        "sum_R_kotor": {"SM": sum(R_sm), "S2": sum(R_s2)},
    }


def _persiapan(out, run_root, kunci_dir, label, theta, laplace):
    param, man = uji.verifikasi_model_akhir(out)
    rantai = protokol.cek_kunci_1(kunci_dir)
    prm = dataclasses.replace(evaluasi.muat_param(kunci_dir, rantai["ketetapan"]),
                              a=float(label["a"]), b=float(label["b"]))
    dev = pembanding.gabung(common.load_model_csv(out / "data" / "fitur_dev.csv"),
                            common.load_model_csv(run_root / "data" / "labels_dev.csv"), theta)
    pemb = pembanding.model_akhir(dev, laplace)
    return param, man, prm, pemb


def _evaluasi(data, sesi_test, out, run_root, param, prm, pemb, label, folder=None, catat=None):
    import lightgbm as lgb
    sesi_dev = common.load_model_csv(run_root / "data" / "sessions_devcalib.csv")
    teks_fitur = uji.fitur_uji(data, sesi_dev, sesi_test, param["theta_b1"])
    fitur_rows = uji._baca_teks(teks_fitur)
    keluaran = {}
    for nama, pm in param["model"].items():
        model = lgb.Booster(model_file=str(out / "model_akhir" / pm["berkas"]))
        keluaran[nama] = uji.prediksi(model, fitur_rows, pm, param["a"], param["b"], prm.delta_grid)
    if folder is not None:
        (folder / "fitur_uji.csv").write_text(teks_fitur, encoding="utf-8")
        sha = {}
        for nama, k in keluaran.items():
            p = folder / f"prediksi_{uji.KODE[nama]}_tanpa_label.json"
            p.write_text(json.dumps(k["events"], ensure_ascii=False, sort_keys=True, default=str),
                         encoding="utf-8")
            sha[p.name] = common.sha256_file(p)
        catat("prediksi_beku", sha256=sha)
    label_rows, dikeluarkan = data_uji.label_uji(data, label)
    hasil = {}
    for nama in param["model"]:
        teks = common.csv_text(evaluasi_satu.rakit(label_rows, keluaran[nama], "GB", pemb,
                                                   prm.delta_grid),
                               evaluasi_satu.kolom("GB", prm.delta_grid))
        rows = uji._baca_teks(teks)
        hasil[nama] = {"evaluasi": evaluasi_satu.evaluasi(rows, "GB", prm),
                       "banding_s2": banding_s2(rows, prm)}
        if folder is not None:
            (folder / f"prediksi_uji_{uji.KODE[nama]}.csv").write_text(teks, encoding="utf-8")
    if folder is not None:
        (folder / "label_uji.csv").write_text(common.csv_text(label_rows, data_uji.LABEL_COLS),
                                              encoding="utf-8")
    return hasil, label_rows, dikeluarkan


def run_gladi(out, run_root, kunci_dir, label, theta, laplace):
    """Alur yang sama pada kalibrasi 2024; log loss harus sama dengan model akhir."""
    param, _, prm, pemb = _persiapan(out, run_root, kunci_dir, label, theta, laplace)
    data = data_uji.muat_gladi(run_root / "data", label)
    hasil, _, _ = _evaluasi(data, [], out, run_root, param, prm, pemb, label)
    return {n: {"n": h["evaluasi"]["n"], "log_loss": h["evaluasi"]["rq1"]["model"]["GB"]["log_loss"],
                "acuan_model_akhir": param["model"][n]["calib"]["sesudah"]["log_loss"]}
            for n, h in hasil.items()}


def run_buka_uji(out, run_root, reference, kunci_dir, label, theta, laplace, buka_data_uji):
    if buka_data_uji is not True:
        raise protokol.ProtokolError("data uji hanya dibuka dengan bendera --buka-data-uji")
    param, man, prm, pemb = _persiapan(out, run_root, kunci_dir, label, theta, laplace)
    info_git = protokol.info_git()
    root = out / "uji"
    folder = root / dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)

    def catat(peristiwa, **isi):
        uji._catat(root, peristiwa, folder=str(folder), **isi)

    catat("mulai", commit=info_git, manifest_model=man["berkas"])
    try:
        data, sesi_test = muat_uji(run_root, reference, label)
        hasil, label_rows, dikeluarkan = _evaluasi(data, sesi_test, out, run_root, param, prm,
                                                   pemb, label, folder, catat)
        meta = {"waktu": folder.name, "commit": (info_git or {}).get("commit"),
                "label": label, "n_event_valid": len(data.events), "n_berlabel": len(label_rows),
                "dikeluarkan": [{"event_id": e["event_id"], "alasan": e["purge_reason"]}
                                for e in dikeluarkan]}
        (folder / "metrik.json").write_text(json.dumps({"hasil": hasil, "meta": meta}, indent=2,
                                                       ensure_ascii=False, default=str) + "\n",
                                            encoding="utf-8")
    except BaseException as exc:
        catat("gagal", galat=f"{type(exc).__name__}: {exc}")
        raise
    catat("selesai")
    return hasil, folder


def ringkas(hasil, folder):
    lines = []
    for nama, h in hasil.items():
        r1, b = h["evaluasi"]["rq1"]["model"]["GB"], h["banding_s2"]
        t = b["transaksi"]
        lines.append(f"{nama}: log loss {r1['log_loss']:.4f} (RQ1 {r1['putusan']}); transaksi "
                     f"{t['n']} ({t['n_rev']} rev, {t['n_cont']} cont), benar "
                     f"{(t['ketepatan'] or 0):.1%} IK {t['ik_wilson']}; S2 benar {b['s2_ketepatan']:.1%}; "
                     f"mengalahkan S2: {b['mengalahkan_s2']}")
        for S, v in b["per_spread"].items():
            lines.append(f"   spread {S}: SM {v['R_sm']:+.4f} S2 {v['R_s2']:+.4f} Δ {v['rerata']:+.4f} "
                         f"[{v['ik_bawah']:+.4f}; {v['ik_atas']:+.4f}]")
    lines.append(f"Keluaran: {folder}")
    return "\n".join(lines)
