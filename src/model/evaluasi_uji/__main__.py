"""CLI: `python -m model.evaluasi_uji jalankan --config configs/<nama>.json [pilihan]`.

Satu perintah, dijalankan dua kali (docs/KETETAPAN_PENELITIAN.md §11):

1. Tanpa bendera: cek rantai arsip Kunci-1, cek commit git, segel Kunci-2 GB bila belum ada,
   verifikasi Kunci-2 GB dan LSTM, gladi penuh pada kalibrasi 2024, cocokkan hash kunci uji, lalu
   BERHENTI. Isi data uji tidak dibaca. Periksa segel dan laporan gladi.
2. Dengan `--buka-data-uji`: ulangi semua cek, catat pembukaan di log, baca data uji, prediksi kedua
   model, catat sidik prediksi, labeli, bekukan, evaluasi, tulis laporan. Ditolak bila jalan
   pertama belum pernah selesai (segel GB atau laporan gladi baru dibuat pada pemanggilan itu), dan
   bila dipakai bersama `--tanpa-acuan`, `--kunci-dir`, atau `--reference`.

Sesudah berkas beku ada, prediksi tidak pernah dihitung ulang: perintah yang sama hanya memverifikasi
segel beku dan membuat ulang evaluasi dari berkas beku.

Pilihan:
    --gladi                 hanya gladi kalibrasi 2024 (tanpa cek git dan tanpa menyentuh kunci uji)
    --buka-data-uji         izinkan pembukaan data uji (eksekusi tunggal)
    --alasan-ulang "teks"   wajib bila pembukaan sebelumnya terputus sebelum beku; dicatat di log
    --python-gb, --python-lstm   interpreter pekerja (bawaan: PDHL_PYTHON_GB / PDHL_PYTHON_LSTM,
                            lalu interpreter yang sedang berjalan)

Tahap `segel-ketetapan` menulis ulang manifest terakhir arsip Kunci-1 sesudah naskah terakhirnya
disunting. Ditolak bila Kunci-2 GB sudah disegel atau data uji sudah dibuka.

Contoh:
    PYTHONPATH=src .venv/bin/python -m model.evaluasi_uji jalankan --config configs/tesis.json \\
        --python-gb "../Pemodelan PDH-PDL/.venv/bin/python" --python-lstm .venv/bin/python
Kode keluar: 0 = selesai, 1 = galat (pesan di stderr).
"""
import argparse
import csv
import datetime as dt
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from pdhl_data.common import TestDataLeak
from pdhl_data.config import ConfigError, load_config
from pdhl_data.pipeline import load_reference, run_paths

from .. import segel as segel_mod
from ..gradient_boosting import jalur as gb_jalur, kunci as gb_kunci, kunci_2 as gb_k2
from ..lstm import jalur as lstm_jalur, kunci as lstm_kunci
from . import beku, data_uji, eksekusi, evaluasi, gladi, konteks, laporan, pekerja, protokol

GALAT = (protokol.ProtokolError, segel_mod.SegelError, gb_kunci.KunciError, lstm_kunci.KunciError,
         gb_jalur.DataInputBerbeda, lstm_jalur.DataInputBerbeda, pekerja.PekerjaGagal, TestDataLeak,
         ConfigError, ValueError, RuntimeError, OSError, ImportError)
LAPORAN, REKON = "laporan_evaluasi_uji.md", "evaluasi_uji_rekonsiliasi.json"
LAPORAN_GLADI, REKON_GLADI = "laporan_gladi.md", "gladi_rekonsiliasi.json"
NAMA_UJI, NAMA_GLADI = "data uji", "kalibrasi 2024 (gladi)"


def _siapkan(args):
    cfg = load_config(args.config)
    repo = Path(args.config).resolve().parent.parent
    kunci_dir = args.kunci_dir or gb_kunci.kunci_dir_bawaan(args.config)
    ref_path = args.reference or repo / "references" / f"{cfg['name']}.json"
    reference = load_reference(ref_path)
    if reference is None and not args.tanpa_acuan:
        raise FileNotFoundError(f"acuan {ref_path} tidak ada; pakai --tanpa-acuan hanya untuk "
                                "konfigurasi tanpa acuan reproduksi")
    p_gb, p_lstm = gb_jalur.model_paths(cfg, args.runs_dir), lstm_jalur.model_paths(cfg, args.runs_dir)
    return SimpleNamespace(
        cfg=cfg, kunci_dir=Path(kunci_dir), reference=reference, p_gb=p_gb, p_lstm=p_lstm,
        k_gb=gb_kunci.muat_kunci(cfg, kunci_dir), k_lstm=lstm_kunci.muat_kunci(cfg, kunci_dir),
        sumber_gb=gb_jalur.info_sumber(gb_jalur.cek_data_input(p_gb, reference)),
        sumber_lstm=lstm_jalur.info_sumber(lstm_jalur.cek_data_input(p_lstm, reference)),
        run=run_paths(cfg, args.runs_dir), jalur=beku.jalur_uji(cfg, args.runs_dir),
        label={k: cfg["label"][k] for k in ("a", "b", "T", "k")})


def _pekerja(model, args, sisipan):
    if sisipan is not None:
        return sisipan
    python = (getattr(args, f"python_{model.lower()}") or os.environ.get(pekerja.VARIABEL_PYTHON[model])
              or sys.executable)
    if os.sep in str(python):
        # Mutlakkan terhadap folder kerja pemanggil (pekerja berjalan dengan cwd lain). Bukan
        # resolve(): mengikuti symlink venv membuat interpreter kehilangan pyvenv.cfg-nya.
        python = os.path.abspath(python)
    return lambda masukan: pekerja.jalankan(model, python, masukan)


def _baris_dari_teks(teks):
    return list(csv.DictReader(io.StringIO(teks, newline="")))


def _tulis_evaluasi(folder, rows, ringkasan, prm, K, meta, nama_laporan, nama_rekon, tambahan=None):
    """Evaluasi dari baris prediksi (teks CSV), lalu tulis laporan, rekonsiliasi, dan gambar."""
    from . import gambar                       # impor lokal: menarik paket gambar GB
    h = evaluasi.evaluasi(rows, prm)
    kon = konteks.muat(K.p_gb, K.p_lstm)
    folder.mkdir(parents=True, exist_ok=True)
    berkas_gambar = gambar.buat(h, ringkasan, kon, folder, meta["nama_data"])
    teks = laporan.tulis(h, ringkasan, kon, meta, berkas_gambar)
    rekon = {"judul": meta["judul"], "hasil": h, "ringkasan_eksekusi": ringkasan,
             "audit": meta.get("audit", []), "gambar": berkas_gambar, **(tambahan or {})}
    (folder / nama_rekon).write_text(
        json.dumps(rekon, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (folder / nama_laporan).write_text(teks, encoding="utf-8")
    return h


def _gladi(K, segel, prm, pk_gb, pk_lstm):
    """Alur penuh pada kalibrasi 2024 + pencocokan dengan artefak tersimpan."""
    data = data_uji.muat_gladi(K.run.data, K.label)
    hasil = eksekusi.jalankan_alur(data, segel, K.label, K.k_gb.theta, pk_gb, pk_lstm,
                                   fitur_dev=K.p_gb.data / "features_dev.csv")
    cek = gladi.cocokkan_alur(hasil, K.p_gb, K.p_lstm, prm.delta)
    folder = K.jalur.gladi
    folder.mkdir(parents=True, exist_ok=True)
    for nama, teks in hasil.berkas.items():
        (folder / nama).write_text(teks, encoding="utf-8")
    meta = {"judul": "Laporan Gladi Eksekusi Uji pada Kalibrasi 2024", "nama_data": NAMA_GLADI,
            "peringatan": "GLADI, BUKAN DATA UJI. Angka di bawah berasal dari kalibrasi 2024, yang "
                          "dipakai untuk mengestimasi τ, sehingga tidak boleh dibaca sebagai hasil "
                          "penelitian. Gladi hanya membuktikan alur eksekusi mereproduksi artefak "
                          "tahap pemodelan.",
            "audit": ["Hasil pencocokan gladi ada di `gladi_rekonsiliasi.json` (kunci `cek_gladi`)."]}
    h = _tulis_evaluasi(folder, _baris_dari_teks(hasil.berkas[beku.PREDIKSI]), hasil.ringkasan, prm,
                        K, meta, LAPORAN_GLADI, REKON_GLADI)
    cek += gladi.cocokkan_evaluasi(h, K.p_gb, K.p_lstm, K.run.root)
    rekon_path = folder / REKON_GLADI
    rekon = json.loads(rekon_path.read_text(encoding="utf-8"))
    rekon["cek_gladi"] = cek
    rekon_path.write_text(json.dumps(rekon, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cek


def _audit(K, rantai, segel, ku, info_git, manifest_beku, log):
    mulai = [b for b in log if b["peristiwa"] == "mulai"]
    return [
        f"Commit kode: `{(info_git or {}).get('commit')}`.",
        "Manifest arsip Kunci-1: " + ", ".join(f"`{n}` `{h[:12]}…`"
                                                     for n, h in rantai["manifest"].items()) + ".",
        f"Kunci uji: dikunci {ku['dikunci_pada']}, manifest `{ku['manifest_sha256'][:16]}…`; "
        f"pengecualian hash skrip: {json.dumps(ku['pengecualian_skrip'], sort_keys=True) or '-'}.",
        *[f"Kunci-2 {m}: disegel {segel[m]['dikunci_pada']}, manifest "
          f"`{segel[m]['manifest_sha256'][:16]}…`." for m in ("GB", "LSTM")],
        f"Data uji dibuka: {', '.join(b['waktu'] for b in mulai) or '-'} ({len(mulai)} kali).",
        f"Berkas beku: disegel {manifest_beku['dikunci_pada']}, "
        + ", ".join(f"`{n}` `{v['sha256'][:12]}…`"
                    for n, v in manifest_beku[segel_mod.KUNCI_BERKAS].items()) + ".",
        f"Log pembukaan: `{K.jalur.log.name}` ({len(log)} baris).",
    ]


def _evaluasi_beku(K, rantai, segel, ku, info_git, prm):
    rows, ringkasan, manifest = beku.muat_beku(K.jalur)
    beku.catat(K.jalur, "evaluasi", commit=info_git)
    meta = {"judul": "Laporan Evaluasi Data Uji 2025–2026: Metrik Evaluasi RQ1 dan RQ2",
            "nama_data": NAMA_UJI,
            "audit": _audit(K, rantai, segel, ku, info_git, manifest, beku.baca_log(K.jalur))}
    h = _tulis_evaluasi(K.jalur.evaluasi, rows, ringkasan, prm, K, meta, LAPORAN, REKON)
    print(laporan.ringkas_konsol(h))
    print(f"[selesai] laporan: {K.jalur.evaluasi / LAPORAN}")
    return 0


def _catat_sidik(K, sidik_lama, sidik):
    """Catat sidik prediksi sebelum pelabelan; pada pembukaan ulang, sidik harus sama persis."""
    if any(s != sidik for s in sidik_lama):
        raise protokol.ProtokolError(
            "prediksi pada pembukaan ulang berbeda dari sidik yang tercatat di log sebelum "
            "pelabelan; event tidak dilabeli. Model dan kode prediksi tidak boleh berubah sesudah "
            "data uji pertama kali dibuka.")
    beku.catat(K.jalur, "prediksi_selesai", sidik=sidik)


def _buka(K, rantai, segel, ku, info_git, pk_gb, pk_lstm, alasan_ulang):
    """Eksekusi tunggal: baca data uji, prediksi, catat sidik, labeli, bekukan."""
    izin = protokol.terbitkan_izin(K.run, ku, buka_data_uji=True)
    sidik_lama = [b["sidik"] for b in beku.baca_log(K.jalur) if b["peristiwa"] == "prediksi_selesai"]
    beku.catat(K.jalur, "mulai", commit=info_git, alasan_ulang=alasan_ulang,
               manifest_kunci_1=rantai["manifest"], manifest_kunci_uji=ku["manifest_sha256"],
               manifest_kunci_2={m: segel[m]["manifest_sha256"] for m in ("GB", "LSTM")})
    try:
        data = data_uji.muat_terkunci(izin, K.run.data, K.label, ku["event_uji"])
        hasil = eksekusi.jalankan_alur(
            data, segel, K.label, K.k_gb.theta, pk_gb, pk_lstm,
            fitur_dev=K.p_gb.data / "features_dev.csv",
            sesudah_prediksi=lambda sidik: _catat_sidik(K, sidik_lama, sidik))
        berkas = {**hasil.berkas, beku.RINGKASAN: eksekusi.teks_ringkasan(hasil.ringkasan)}
        manifest, _ = beku.bekukan(K.jalur, berkas, {
            "konfigurasi": K.cfg["name"], "git": info_git, "manifest_kunci_1": rantai["manifest"],
            "manifest_kunci_uji": ku["manifest_sha256"],
            "manifest_kunci_2": {m: segel[m]["manifest_sha256"] for m in ("GB", "LSTM")},
            "sidik_prediksi_sebelum_label": hasil.ringkasan["sidik_prediksi_sebelum_label"],
            "n_berlabel": hasil.ringkasan["n_berlabel"]})
    except BaseException as exc:
        # Pesan AssertionError dari pelabelan bisa memuat nilai R; hanya jenisnya yang dicatat.
        pesan = "" if isinstance(exc, AssertionError) else f": {exc}"
        beku.catat(K.jalur, "gagal", galat=f"{type(exc).__name__}{pesan}")
        raise
    beku.catat(K.jalur, "beku", n_berlabel=hasil.ringkasan["n_berlabel"],
               berkas={n: v["sha256"] for n, v in manifest[segel_mod.KUNCI_BERKAS].items()})
    print(f"[beku] {hasil.ringkasan['n_berlabel']} event dibekukan di {K.jalur.beku}")


def jalankan(args, *, pekerja_gb=None, pekerja_lstm=None, git=None):
    """Titik masuk; `pekerja_*` dan `git` dapat diganti versi palsu untuk tes."""
    K = _siapkan(args)
    rantai = protokol.cek_rantai_kunci_1(K.kunci_dir)
    prm = evaluasi.muat_param(K.kunci_dir, rantai["ketetapan"])
    info_git = (git or protokol.info_git)()
    print(f"[kunci-1] rantai manifest cocok ({len(rantai['manifest'])} manifest, "
          f"{len(rantai['berkas'])} berkas)")
    segel_baru = False
    if not args.gladi:
        protokol.cek_git(info_git)
        if (gb_k2.kunci_2_dir(K.p_gb) / gb_k2.MANIFEST_NAME).exists():
            print("[kunci-2] segel GB sudah ada; tidak disegel ulang, hanya diverifikasi")
        else:
            print(gb_k2.ringkas(gb_k2.run_kunci_2(K.p_gb, K.k_gb, K.sumber_gb, K.cfg["name"],
                                                  K.cfg["label"], K.kunci_dir)))
            segel_baru = True
    segel = protokol.cek_segel(K.p_gb, K.k_gb, K.sumber_gb, K.p_lstm, K.k_lstm, K.sumber_lstm,
                               K.kunci_dir)
    print("[kunci-2] segel GB dan LSTM utuh; label, δ, dan pembanding kedua segel sama")
    pk_gb, pk_lstm = _pekerja("GB", args, pekerja_gb), _pekerja("LSTM", args, pekerja_lstm)

    status = beku.status(K.jalur)
    if status == beku.BEKU and not args.gladi:
        ku = protokol.cek_kunci_uji(K.cfg, K.run, K.reference, rantai["ketetapan"])
        print("[beku] berkas prediksi beku sudah ada; prediksi TIDAK dihitung ulang, hanya evaluasi")
        return _evaluasi_beku(K, rantai, segel, ku, info_git, prm)

    gladi_sebelumnya = (K.jalur.gladi / REKON_GLADI).exists()
    cek = _gladi(K, segel, prm, pk_gb, pk_lstm)
    print("[gladi] kalibrasi 2024:")
    print(gladi.ringkas(cek))
    if not gladi.lolos(cek):
        raise protokol.ProtokolError("gladi tidak mereproduksi artefak tahap pemodelan; data uji "
                                     f"tidak dibuka. Lihat {K.jalur.gladi / REKON_GLADI}")
    if args.gladi:
        print(f"[selesai] gladi lolos; laporan: {K.jalur.gladi / LAPORAN_GLADI}")
        return 0

    ku = protokol.cek_kunci_uji(K.cfg, K.run, K.reference, rantai["ketetapan"])
    print(f"[kunci-uji] hash ketiga berkas cocok dengan manifest ({ku['event_uji']['valid']} event "
          "valid tercatat); isi belum dibaca")
    if not args.buka_data_uji:
        print("[siap] semua syarat terpenuhi. Data uji BELUM dibuka. Periksa segel Kunci-2 GB dan "
              f"{K.jalur.gladi / LAPORAN_GLADI}, lalu jalankan ulang dengan --buka-data-uji.")
        return 0
    if segel_baru or not gladi_sebelumnya:
        raise protokol.ProtokolError(
            "jalan pertama (tanpa --buka-data-uji) belum pernah selesai untuk run ini: "
            + ("Kunci-2 GB baru disegel" if segel_baru else "laporan gladi baru dibuat")
            + " pada pemanggilan ini. Data uji BELUM dibuka. Periksa segel dan "
            f"{K.jalur.gladi / LAPORAN_GLADI}, lalu jalankan ulang dengan --buka-data-uji.")
    if status == beku.TERPUTUS and not args.alasan_ulang:
        raise protokol.ProtokolError(
            f"{K.jalur.root} menyimpan pembukaan yang tidak sampai beku (lihat {K.jalur.log.name}). "
            "Periksa penyebabnya, lalu jalankan ulang dengan --alasan-ulang \"...\" (alasan "
            "dicatat di log).")
    _buka(K, rantai, segel, ku, info_git, pk_gb, pk_lstm, args.alasan_ulang)
    return _evaluasi_beku(K, rantai, segel, ku, info_git, prm)


def segel_ketetapan(args):
    """Tulis ulang manifest terakhir arsip Kunci-1; hanya sebelum Kunci-2 GB dan data uji dibuka."""
    cfg = load_config(args.config)
    kunci_dir = Path(args.kunci_dir or gb_kunci.kunci_dir_bawaan(args.config))
    p_gb, jalur = gb_jalur.model_paths(cfg, args.runs_dir), beku.jalur_uji(cfg, args.runs_dir)
    if gb_k2.kunci_2_dir(p_gb).exists() or beku.status(jalur) != beku.BELUM:
        raise protokol.ProtokolError("Kunci-2 GB sudah disegel atau data uji sudah dibuka; "
                                     "arsip Kunci-1 tidak boleh diubah lagi")
    waktu = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    path = kunci_dir / protokol.MANIFEST_LANJUTAN[-1]
    lama = path.read_bytes() if path.exists() else None
    try:
        protokol.tulis_manifest_terakhir(kunci_dir, waktu)
        protokol.cek_rantai_kunci_1(kunci_dir)
    except BaseException:
        if lama is not None:                   # manifest lama tidak boleh hilang bila gagal
            path.write_bytes(lama)
        raise
    print(f"[kunci-1] manifest terakhir ditulis: {path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.evaluasi_uji",
                                 description="Eksekusi tunggal data uji dan evaluasi RQ1/RQ2")
    ap.add_argument("tahap", choices=("jalankan", "segel-ketetapan"))
    ap.add_argument("--config", required=True, help="configs/<nama>.json")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--kunci-dir", type=Path, help="folder Kunci-1 (bawaan: <folder config>/kunci_1)")
    ap.add_argument("--reference", type=Path, help="acuan hash data (bawaan references/<nama>.json)")
    ap.add_argument("--tanpa-acuan", action="store_true")
    ap.add_argument("--gladi", action="store_true", help="hanya gladi kalibrasi 2024")
    ap.add_argument("--buka-data-uji", action="store_true",
                    help="izinkan pembukaan data uji (eksekusi tunggal)")
    ap.add_argument("--alasan-ulang", help="alasan mengulang pembukaan yang terputus (dicatat)")
    ap.add_argument("--python-gb", help="interpreter ber-LightGBM untuk pekerja GB")
    ap.add_argument("--python-lstm", help="interpreter ber-PyTorch untuk pekerja LSTM")
    args = ap.parse_args(argv)
    if args.gladi and args.buka_data_uji:
        ap.error("--gladi dan --buka-data-uji tidak boleh dipakai bersama")
    try:
        if args.tahap == "segel-ketetapan":
            return segel_ketetapan(args)
        protokol.cek_pilihan_pembukaan(args)
        return jalankan(args)
    except GALAT as exc:
        print(f"[galat] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
