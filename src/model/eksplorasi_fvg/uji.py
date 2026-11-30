"""Model akhir, kalibrasi τ, dan evaluasi data uji eksplorasi FVG (model A dan A+F). EKSPLORATIF.

Tahap `model-akhir` (tanpa data uji): untuk setiap himpunan, konfigurasi terpilih ablation dilatih
sekali pada dev 2016-2023 (purging seperti GB tesis). τ dicari pada kalibrasi 2024, m_rev/m_cont dari
event Netral dev. Model dan parameter ditulis ke `model_akhir/` beserta manifest SHA-256.

Tahap `buka-uji` (hanya dengan `--buka-data-uji`): cek Kunci-1, segel Kunci-2 (untuk B0/B1 dan
parameter evaluasi), dan hash kunci uji; baca event/bar/sesi uji lewat izin protokol; hitung fitur
dan prediksi KEDUA model; tulis prediksi dan SHA-256-nya ke log SEBELUM label dibaca; lalu labeli
dan hitung RQ1/RQ2 dengan `evaluasi_satu` (aturan dan bootstrap sama dengan evaluasi tesis).
Kedua model dievaluasi; tidak ada pemilihan model sesudah melihat hasil uji.
"""
import csv
import datetime as dt
import io
import json
from pathlib import Path

from model.gradient_boosting import model_akhir as ma
from model.gradient_boosting import pembanding, walk_forward as wf
from pdhl_data import common
from pdhl_data.common import CLASSES

from . import ablation, fitur
from .spesifikasi import HIMPUNAN

KODE = {"A": "A", "A+F": "AF"}
PARAM = "param_model_akhir.json"
MANIFEST = "MANIFEST_MODEL_AKHIR.json"
LOG = "log_pembukaan.jsonl"
KODE_SUMBER = ("spesifikasi.py", "fvg.py", "fitur.py", "ablation.py", "uji.py")


# ---------------------------------------------------------------- model akhir (tanpa data uji)
def muat_split(fp, lp, split, theta, cols):
    fitur_rows, label_rows = common.load_model_csv(fp), common.load_model_csv(lp)
    rows = pembanding.gabung(fitur_rows, label_rows, theta)
    out = [{**r, "level": f["level_type"], "x": ablation.encode(f, cols),
            "R_rev": float(lab["R_rev"]), "R_cont": float(lab["R_cont"])}
           for r, f, lab in zip(rows, fitur_rows, label_rows)]
    ma.cek_rentang(out, split)
    return out


def _sha_kode():
    d = Path(__file__).resolve().parent
    return {n: common.sha256_file(d / n) for n in KODE_SUMBER}


def run_model_akhir(paths_in, out, kunci, latih=ma.latih_lgbm):
    ab = json.loads((out / "output" / "ablation_rekonsiliasi.json").read_text(encoding="utf-8"))
    fdev, fcal = out / "data" / "fitur_dev.csv", out / "data" / "fitur_calib.csv"
    if ab["sumber_sha256_fitur"] != common.sha256_file(fdev):
        raise ValueError("fitur_dev.csv berubah sejak ablation")
    grid = {c["id"]: c for c in wf.konfigurasi_grid(kunci.teknis)}
    a, b, clip = kunci.a, kunci.b, kunci.clip
    folder = out / "model_akhir"
    folder.mkdir(parents=True, exist_ok=True)
    param, berkas = {"kelas": list(CLASSES), "a": a, "b": b, "theta_b1": kunci.theta,
                     "model": {}}, {}
    for nama, cols in HIMPUNAN.items():
        cfg = grid[ab[nama]["terpilih"]]
        dev = muat_split(fdev, paths_in / "labels_dev.csv", "dev", kunci.theta, cols)
        cal = muat_split(fcal, paths_in / "labels_calib.csv", "calib", kunci.theta, cols)
        model, latih_rows, purged = ma.latih_akhir(dev, cfg, kunci.teknis, ablation.kolom(cols),
                                                   latih=latih)
        Xc, Yc = [r["x"] for r in cal], [r["label"] for r in cal]
        Zc = ma.skor_mentah(model, Xc)
        ma._cek_prediksi([ma.softmax(z) for z in Zc], wf.prediksi_lgbm(model, Xc))
        tau = ma.cari_tau(Zc, Yc, kunci.teknis["temperature_rentang"], clip)
        m = ma.m_netral(latih_rows, a, b)
        P = [ma.softmax(z, tau["tau"]) for z in Zc]
        pemb = pembanding.model_akhir(dev, kunci.laplace)
        P_b = [pembanding.prediksi(pemb, r) for r in cal]
        nama_berkas = f"model_{KODE[nama]}.txt"
        teks = model.model_to_string()
        (folder / nama_berkas).write_text(teks, encoding="utf-8")
        berkas[nama_berkas] = common.sha256_file(folder / nama_berkas)
        param["model"][nama] = {
            "konfigurasi": cfg, "kolom": ablation.kolom(cols), "berkas": nama_berkas,
            "jumlah_pohon": model.num_trees(), "n_latih": len(latih_rows), "n_purged": len(purged),
            "tau": tau["tau"], "tau_di_batas": tau["di_batas"],
            "m_rev": m["m_rev"], "m_cont": m["m_cont"], "n_netral_dev": m["n_netral"],
            "calib": {"sebelum": ma.ringkas_peluang([ma.softmax(z) for z in Zc], Yc, clip,
                                                    kunci.ece_bin, False),
                      "sesudah": ma.ringkas_peluang(P, Yc, clip, kunci.ece_bin, False),
                      **{k: ma.ringkas_peluang([x[k] for x in P_b], Yc, clip, kunci.ece_bin, False)
                         for k in ("B0", "B1")}}}
    (folder / PARAM).write_text(json.dumps(param, indent=2, ensure_ascii=False) + "\n")
    berkas[PARAM] = common.sha256_file(folder / PARAM)
    manifest = {"dibuat_pada": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "berkas": berkas, "fitur": {n: common.sha256_file(p) for n, p in
                                            (("fitur_dev.csv", fdev), ("fitur_calib.csv", fcal))},
                "kode": _sha_kode()}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return param, manifest


def verifikasi_model_akhir(out):
    folder = out / "model_akhir"
    man = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    beda = [n for n, h in man["berkas"].items() if common.sha256_file(folder / n) != h]
    beda += [n for n, h in man["fitur"].items() if common.sha256_file(out / "data" / n) != h]
    beda += [n for n, h in man["kode"].items() if _sha_kode()[n] != h]
    if beda:
        raise RuntimeError(f"model akhir/fitur/kode berubah sejak disegel: {', '.join(beda)}")
    return json.loads((folder / PARAM).read_text(encoding="utf-8")), man


def ringkas_model_akhir(param):
    lines = []
    for nama, p in param["model"].items():
        c = p["calib"]
        lines.append(f"{nama}: {p['konfigurasi']['id']}, τ {p['tau']:.4f}, m_rev {p['m_rev']:.4f}, "
                     f"calib log loss {c['sebelum']['log_loss']:.4f} -> {c['sesudah']['log_loss']:.4f} "
                     f"(B0 {c['B0']['log_loss']:.4f}, B1 {c['B1']['log_loss']:.4f})")
    return "\n".join(lines)


# ---------------------------------------------------------------- prediksi uji
def _baca_teks(teks):
    return list(csv.DictReader(io.StringIO(teks, newline="")))


def prediksi(model, fitur_rows, p_model, a, b, delta_grid):
    """Keluaran berbentuk pekerja GB: z, p = softmax(z/τ), E, rekomendasi per δ."""
    X = [ablation.encode(r, _cols_dari_kolom(p_model["kolom"])) for r in fitur_rows]
    Z = ma.skor_mentah(model, X)
    ma._cek_prediksi([ma.softmax(z) for z in Z], wf.prediksi_lgbm(model, X))
    m = {"m_rev": p_model["m_rev"], "m_cont": p_model["m_cont"]}
    events = []
    for r, z in zip(fitur_rows, Z):
        p = ma.softmax(z, p_model["tau"])
        e = ma.nilai_harapan(p, a, b, m)
        events.append({"event_id": r["event_id"], "fitur": r, "z": z, "p": p, "E": list(e),
                       "rek": {f"{d:g}": ma.rekomendasi(*e, d) for d in delta_grid}})
    return {"model": "GB", "events": events}


def _cols_dari_kolom(kolom):
    for cols in HIMPUNAN.values():
        if ablation.kolom(cols) == kolom:
            return cols
    raise ValueError("kolom model tidak cocok dengan himpunan mana pun")


def fitur_uji(data, sesi_dev_rows, sesi_test_rows, theta):
    """Fitur event uji (bar dev+calib+uji kontinu), sebagai teks CSV yang dibaca ulang."""
    bars = fitur.siapkan_bar(list(data.bars))
    sesi = fitur.siapkan_sesi(list(sesi_dev_rows) + list(sesi_test_rows), bars)
    pos = {s["session_date"]: i for i, s in enumerate(sesi)}
    rows = [fitur.hitung_fitur(e, bars, sesi, pos, theta) for e in data.events]
    fitur.cek_kosong(rows)
    return common.csv_text(rows, fitur.OUT_COLS)


def selisih_af_a(rows_a, rows_af, prm):
    """Selisih log loss A+F − A per event, IK bootstrap klaster mingguan (seed Kunci-1)."""
    from model.evaluasi_uji import bootstrap
    pa = {r["event_id"]: r for r in rows_a}
    ev = sorted(rows_af, key=lambda r: (r["decision_ts_ny"], r["event_id"]))

    def ll(r):
        p = [float(r[f"gb_p_{k}"]) for k in ("rev", "cont", "net")]
        return pembanding.log_loss(p, r["label"], prm.clip)
    seri = {"ll:AF-A": [ll(r) - ll(pa[r["event_id"]]) for r in ev]}
    tanggal = [r["session_date"] for r in ev]
    minggu, _ = bootstrap.klaster(tanggal)
    indeks = bootstrap.indeks_bootstrap(len(minggu), prm.boot_n, prm.boot_seed)
    sel, n_minggu = bootstrap.selang(seri, tanggal, indeks, prm.tingkat)
    return {"n": len(ev), "n_minggu": n_minggu, "rerata": sum(seri["ll:AF-A"]) / len(ev),
            "selang": sel["ll:AF-A"]}


def run_gladi(args, out):
    """Alur buka-uji pada kalibrasi 2024 (sudah dilihat); log loss harus sama dengan model akhir."""
    from model.evaluasi_uji import __main__ as utama
    from model.evaluasi_uji import data_uji, evaluasi, evaluasi_satu, protokol
    import lightgbm as lgb

    param, _ = verifikasi_model_akhir(out)
    K = utama._siapkan(args)
    rantai = protokol.cek_kunci_1(K.kunci_dir)
    prm = evaluasi.muat_param(K.kunci_dir, rantai["ketetapan"])
    segel = protokol.cek_segel(K.p_gb, K.k_gb, K.sumber_gb, K.p_lstm, K.k_lstm, K.sumber_lstm,
                               K.kunci_dir)
    data = data_uji.muat_gladi(K.run.data, K.label)
    sesi_dev = common.load_model_csv(K.run.data / "sessions_devcalib.csv")
    fitur_rows = _baca_teks(fitur_uji(data, sesi_dev, [], param["theta_b1"]))
    label_rows, _ = data_uji.label_uji(data, K.label)
    pemb = segel["GB"]["param"]["pembanding_akhir_dev"]
    out_g = {}
    for nama, pm in param["model"].items():
        model = lgb.Booster(model_file=str(out / "model_akhir" / pm["berkas"]))
        kel = prediksi(model, fitur_rows, pm, param["a"], param["b"], prm.delta_grid)
        rows = _baca_teks(common.csv_text(evaluasi_satu.rakit(label_rows, kel, "GB", pemb,
                                                              prm.delta_grid),
                                          evaluasi_satu.kolom("GB", prm.delta_grid)))
        h = evaluasi_satu.evaluasi(rows, "GB", prm)
        acuan = pm["calib"]["sesudah"]["log_loss"]
        out_g[nama] = {"n": h["n"], "log_loss": h["rq1"]["model"]["GB"]["log_loss"],
                       "acuan_model_akhir": acuan}
    return out_g


def _catat(root, peristiwa, **isi):
    root.mkdir(parents=True, exist_ok=True)
    baris = {"waktu": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
             "peristiwa": peristiwa, **isi}
    with open(root / LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(baris, ensure_ascii=False, sort_keys=True) + "\n")


def run_buka_uji(args, out, buka_data_uji):
    """Buka data uji sekali untuk A dan A+F. Mengembalikan ringkasan."""
    import lightgbm as lgb
    from model.evaluasi_uji import __main__ as utama
    from model.evaluasi_uji import (data_uji, evaluasi, evaluasi_satu, laporan_satu, protokol)

    if buka_data_uji is not True:
        raise protokol.ProtokolError("data uji hanya dibuka dengan bendera --buka-data-uji")
    param, man = verifikasi_model_akhir(out)
    K = utama._siapkan(args)
    rantai = protokol.cek_kunci_1(K.kunci_dir)
    prm = evaluasi.muat_param(K.kunci_dir, rantai["ketetapan"])
    segel = protokol.cek_segel(K.p_gb, K.k_gb, K.sumber_gb, K.p_lstm, K.k_lstm, K.sumber_lstm,
                               K.kunci_dir)
    ku = protokol.cek_kunci_uji(K.cfg, K.run, K.reference, rantai["ketetapan"])
    info_git = protokol.info_git()
    root = out / "uji"
    folder = root / dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    _catat(root, "mulai", commit=info_git, folder=str(folder), manifest_model=man["berkas"])
    try:
        izin = protokol.terbitkan_izin(K.run, ku, buka_data_uji=True)
        data = data_uji.muat_terkunci(izin, K.run.data, K.label, ku["event_uji"])
        raw = (izin.lock_dir / "sessions_test.csv").read_bytes()
        if common.sha256_bytes(raw) != izin.berkas_sha256["sessions_test.csv"]:
            raise protokol.ProtokolError("sessions_test.csv berubah sesudah verifikasi kunci uji")
        sesi_dev = common.load_model_csv(K.run.data / "sessions_devcalib.csv")
        teks_fitur = fitur_uji(data, sesi_dev, _baca_teks(raw.decode("utf-8")), param["theta_b1"])
        fitur_rows = _baca_teks(teks_fitur)
        (folder / "fitur_uji.csv").write_text(teks_fitur, encoding="utf-8")
        keluaran, sha_pred = {}, {}
        for nama, pm in param["model"].items():
            model = lgb.Booster(model_file=str(out / "model_akhir" / pm["berkas"]))
            keluaran[nama] = prediksi(model, fitur_rows, pm, param["a"], param["b"], prm.delta_grid)
            teks = json.dumps(keluaran[nama]["events"], ensure_ascii=False, sort_keys=True,
                              default=str)
            p = folder / f"prediksi_{KODE[nama]}_tanpa_label.json"
            p.write_text(teks, encoding="utf-8")
            sha_pred[p.name] = common.sha256_file(p)
        _catat(root, "prediksi_beku", folder=str(folder), sha256=sha_pred,
               sha256_fitur_uji=common.sha256_file(folder / "fitur_uji.csv"))

        label_rows, dikeluarkan = data_uji.label_uji(data, K.label)
        (folder / "label_uji.csv").write_text(common.csv_text(label_rows, data_uji.LABEL_COLS),
                                              encoding="utf-8")
        kolom = evaluasi_satu.kolom("GB", prm.delta_grid)
        pemb = segel["GB"]["param"]["pembanding_akhir_dev"]
        hasil, baris = {}, {}
        meta = {"waktu": folder.name, "commit": (info_git or {}).get("commit"),
                "n_event_semua": data.n_event_semua, "n_event_valid": len(data.events),
                "n_dikeluarkan": len(dikeluarkan)}
        for nama in param["model"]:
            teks = common.csv_text(evaluasi_satu.rakit(label_rows, keluaran[nama], "GB", pemb,
                                                       prm.delta_grid), kolom)
            (folder / f"prediksi_uji_{KODE[nama]}.csv").write_text(teks, encoding="utf-8")
            baris[nama] = _baca_teks(teks)
            hasil[nama] = evaluasi_satu.evaluasi(baris[nama], "GB", prm)
            (folder / f"laporan_{KODE[nama]}.md").write_text(
                laporan_satu.tulis(hasil[nama], meta, []).replace(
                    "Evaluasi Data Uji per Model: GB",
                    f"Evaluasi Data Uji Eksplorasi FVG: model {nama} (EKSPLORATIF)"), encoding="utf-8")
        beda = selisih_af_a(baris["A"], baris["A+F"], prm)
        (folder / "metrik.json").write_text(json.dumps(
            {"hasil": hasil, "selisih_AF_A": beda, "meta": meta,
             "dikeluarkan": [{"event_id": e["event_id"], "alasan": e["purge_reason"]}
                             for e in dikeluarkan]},
            indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n", encoding="utf-8")
    except BaseException as exc:
        _catat(root, "gagal", galat=f"{type(exc).__name__}: {exc}")
        raise
    _catat(root, "selesai", folder=str(folder))
    return hasil, beda, folder


def ringkas_uji(hasil, beda, folder):
    lines = []
    for nama, h in hasil.items():
        r1 = h["rq1"]["model"]["GB"]
        lines.append(f"{nama}: n {h['n']}, log loss {r1['log_loss']:.4f}, RQ1 {r1['putusan']}, "
                     f"RQ2 spread didukung: {h['rq2']['model']['GB']['spread_didukung'] or 'tidak ada'}")
    s = beda["selang"]
    lines.append(f"A+F − A: {beda['rerata']:+.4f} (IK 95% {s['ik_bawah']:+.4f} s.d. {s['ik_atas']:+.4f})")
    lines.append(f"Keluaran: {folder}")
    return "\n".join(lines)
