"""CLI: buka data uji untuk SATU model (GB atau LSTM), prediksi, labeli, dan hitung metrik evaluasinya.

    PYTHONPATH=src .venv/bin/python -m model.evaluasi_uji.buka_per_model --config configs/tesis.json \\
        --model gb --python-gb "../Pemodelan PDH-PDL/.venv/bin/python"
    PYTHONPATH=src .venv/bin/python -m model.evaluasi_uji.buka_per_model --config configs/tesis.json \\
        --model lstm --python-lstm .venv/bin/python

Berbeda dari `python -m model.evaluasi_uji jalankan` (eksekusi tunggal gabungan):

- hanya pekerja satu model yang dijalankan; boleh dijalankan berapa kali pun;
- tidak ada gladi dan tidak ada cek commit git (commit tetap dicatat);
- tidak menyentuh `eksekusi_uji/` (berkas beku, evaluasi tersegel, log pembukaan asli).

Cek yang tetap dijalankan: manifest Kunci-1, segel Kunci-2 GB dan LSTM (B0/B1 dan δ diambil dari
segel), dan hash berkas kunci uji. Setiap pemanggilan menulis folder baru:

    runs/<nama>/eksekusi_uji_per_model/<gb|lstm>/<waktu>/
        prediksi_uji_<m>.csv   kolom sama dengan prediksi_uji_beku.csv, tanpa kolom model lain
        label_uji.csv          label lengkap
        metrik_<m>.json        semua angka RQ1/RQ2 + ringkasan eksekusi + hasil pencocokan
        laporan_<m>.md         laporan ringkas
    runs/<nama>/eksekusi_uji_per_model/log_pembukaan_per_model.jsonl   tambah-saja

Pencocokan: bila berkas beku dan rekonsiliasi evaluasi tersegel ada, prediksi dan metrik model ini
dibandingkan dengan keduanya. Status BEDA dilaporkan, tidak menghentikan perintah.
Kode keluar: 0 = selesai, 1 = galat (pesan di stderr).
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from pdhl_data import common

from . import __main__ as utama
from . import data_uji, eksekusi, evaluasi, evaluasi_satu, laporan_satu, protokol

FOLDER = "eksekusi_uji_per_model"
LOG = "log_pembukaan_per_model.jsonl"
REKON_TERSEGEL = utama.REKON


def _catat(root, peristiwa, **isi):
    root.mkdir(parents=True, exist_ok=True)
    baris = {"waktu": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
             "peristiwa": peristiwa, **isi}
    with open(root / LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(baris, ensure_ascii=False, sort_keys=True) + "\n")


def _masukan(M, data, segel, K):
    dasar = {"events": [{k: e[k] for k in eksekusi.KOLOM_EVENT} for e in data.events],
             "bars": list(data.bars), "segel_dir": str(segel[M]["dir"])}
    if M == "GB":
        return {**dasar, "fitur_dev": str(K.p_gb.data / "features_dev.csv")}
    return {**dasar, "theta": K.k_gb.theta}


def _acuan_tersegel(jalur):
    """(baris prediksi beku, hasil evaluasi tersegel); None untuk yang tidak ada."""
    rows = common.read_csv(jalur.beku / "prediksi_uji_beku.csv") if (
        jalur.beku / "prediksi_uji_beku.csv").exists() else None
    rekon = jalur.evaluasi / REKON_TERSEGEL
    hasil = json.loads(rekon.read_text(encoding="utf-8"))["hasil"] if rekon.exists() else None
    return rows, hasil


def _tulis(folder, berkas):
    folder.mkdir(parents=True, exist_ok=False)
    for nama, teks in berkas.items():
        (folder / nama).write_text(teks, encoding="utf-8")


def jalankan(args, *, pekerja_model=None, git=None):
    """Titik masuk; `pekerja_model` dan `git` dapat diganti versi palsu untuk tes."""
    M = args.model.upper()
    m = evaluasi_satu.KODE[M]
    K = utama._siapkan(args)
    rantai = protokol.cek_kunci_1(K.kunci_dir)
    prm = evaluasi.muat_param(K.kunci_dir, rantai["ketetapan"])
    info_git = (git or protokol.info_git)()
    segel = protokol.cek_segel(K.p_gb, K.k_gb, K.sumber_gb, K.p_lstm, K.k_lstm, K.sumber_lstm,
                               K.kunci_dir)
    pk = utama._pekerja(M, args, pekerja_model)
    ku = protokol.cek_kunci_uji(K.cfg, K.run, K.reference, rantai["ketetapan"])
    print(f"[cek] Kunci-1, segel Kunci-2, dan kunci uji utuh; membuka data uji untuk {M}")

    root = K.run.root / FOLDER
    waktu = dt.datetime.now().astimezone()
    folder, ke = root / m / waktu.strftime("%Y%m%d-%H%M%S"), 1
    while folder.exists():                      # dua pemanggilan dalam detik yang sama
        ke += 1
        folder = root / m / f"{waktu.strftime('%Y%m%d-%H%M%S')}-{ke}"
    _catat(root, "mulai", model=M, commit=info_git, folder=str(folder))
    try:
        izin = protokol.terbitkan_izin(K.run, ku, buka_data_uji=True)
        data = data_uji.muat_terkunci(izin, K.run.data, K.label, ku["event_uji"])
        keluaran = pk(_masukan(M, data, segel, K))
        eksekusi._cek_urutan(data, keluaran, M)
        label_rows, dikeluarkan = data_uji.label_uji(data, K.label)
        param = segel[M]["param"]
        kolom = evaluasi_satu.kolom(M, prm.delta_grid)
        teks = common.csv_text(evaluasi_satu.rakit(label_rows, keluaran, M,
                                                   param["pembanding_akhir_dev"], prm.delta_grid),
                               kolom)
        rows = utama._baris_dari_teks(teks)       # evaluasi dari teks CSV, sama seperti alur beku
        h = evaluasi_satu.evaluasi(rows, M, prm)
        rows_beku, hasil_tersegel = _acuan_tersegel(K.jalur)
        cek = [evaluasi_satu.cocokkan_prediksi(rows, rows_beku, kolom),
               *evaluasi_satu.cocokkan_metrik(h, hasil_tersegel)]
        meta = {"waktu": waktu.isoformat(timespec="seconds"),
                "commit": (info_git or {}).get("commit"), "n_event_semua": data.n_event_semua,
                "n_event_valid": len(data.events), "n_dikeluarkan": len(dikeluarkan)}
        ringkasan = {**meta, "dikeluarkan": [{"event_id": e["event_id"], "alasan": e["purge_reason"]}
                                             for e in dikeluarkan],
                     "lingkungan": keluaran.get("lingkungan"),
                     "segel": {"manifest_sha256": segel[M]["manifest_sha256"],
                               "dikunci_pada": segel[M]["dikunci_pada"]},
                     "nilai_kosong_gb": {e["event_id"]: e["kosong"] for e in keluaran["events"]
                                         if e.get("kosong")} if M == "GB" else None}
        _tulis(folder, {
            f"prediksi_uji_{m}.csv": teks,
            "label_uji.csv": common.csv_text(label_rows, data_uji.LABEL_COLS),
            f"metrik_{m}.json": json.dumps({"hasil": h, "ringkasan_eksekusi": ringkasan,
                                            "pencocokan": cek}, indent=2, ensure_ascii=False,
                                           allow_nan=False) + "\n",
            f"laporan_{m}.md": laporan_satu.tulis(h, meta, cek),
        })
    except BaseException as exc:
        pesan = "" if isinstance(exc, AssertionError) else f": {exc}"
        _catat(root, "gagal", model=M, galat=f"{type(exc).__name__}{pesan}")
        raise
    _catat(root, "selesai", model=M, folder=str(folder), n_berlabel=h["n"],
           pencocokan={c["cek"]: c["status"] for c in cek})
    r1 = h["rq1"]["model"][M]
    print(f"[{M}] n = {h['n']}; log loss {r1['log_loss']:.4f}; RQ1 {r1['putusan']}; RQ2 didukung "
          f"pada spread: {h['rq2']['model'][M]['spread_didukung'] or 'tidak ada'}")
    for c in cek:
        print(f"[cocok] {c['cek']}: {c['status']}" + (f" ({c['rincian']})" if c.get("rincian") else ""))
    print(f"[selesai] {folder / f'laporan_{m}.md'}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.evaluasi_uji.buka_per_model",
                                 description="Buka data uji untuk satu model dan hitung metriknya")
    ap.add_argument("--config", required=True, help="configs/<nama>.json")
    ap.add_argument("--model", required=True, choices=("gb", "lstm"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--kunci-dir", type=Path, help="folder Kunci-1 (bawaan: <folder config>/kunci_1)")
    ap.add_argument("--reference", type=Path, help="acuan hash data (bawaan references/<nama>.json)")
    ap.add_argument("--tanpa-acuan", action="store_true")
    ap.add_argument("--python-gb", help="interpreter ber-LightGBM untuk pekerja GB")
    ap.add_argument("--python-lstm", help="interpreter ber-PyTorch untuk pekerja LSTM")
    args = ap.parse_args(argv)
    try:
        return jalankan(args)
    except utama.GALAT as exc:
        print(f"[galat] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
