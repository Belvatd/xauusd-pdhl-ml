"""Menjalankan pekerja prediksi di interpreter tempat modelnya disegel.

GB disegel di Python 3.10 + LightGBM, LSTM di Python 3.13 + PyTorch. Jumlah `sum()` berbeda di bit
terakhir antara kedua versi Python, dan pembulatan 10 desimal CSV adalah bagian dari alur beku
masing-masing model. Karena itu fitur, skor, peluang, nilai harapan, dan rekomendasi dihitung
seluruhnya di dalam pekerja model itu, dengan interpreternya sendiri. Pekerja tidak pernah menerima
label.

Pertukaran data lewat berkas JSON di folder sementara yang dihapus sesudah pekerja selesai,
termasuk bila gagal.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
MODUL = {"GB": "model.evaluasi_uji._pekerja_gb", "LSTM": "model.evaluasi_uji._pekerja_lstm"}
VARIABEL_PYTHON = {"GB": "PDHL_PYTHON_GB", "LSTM": "PDHL_PYTHON_LSTM"}
BATAS_WAKTU = 1800


class PekerjaGagal(RuntimeError):
    """Pekerja prediksi berhenti dengan galat."""


def cek_lingkungan(beku, kini, kunci):
    """Versi Python dan pustaka harus sama persis dengan yang tercatat di segel Kunci-2."""
    beda = [f"{k}: segel {beku.get(k)!r}, kini {kini.get(k)!r}" for k in kunci
            if beku.get(k) != kini.get(k)]
    if beda:
        raise RuntimeError("lingkungan berbeda dari segel Kunci-2 (" + "; ".join(beda) + "). "
                           "Jalankan dengan interpreter tempat model disegel.")


def jalankan(model, python, masukan):
    """Jalankan pekerja `model` ("GB"/"LSTM") dengan interpreter `python`; kembalikan keluarannya."""
    if not python:
        raise PekerjaGagal(f"interpreter pekerja {model} belum ditentukan (--python-"
                           f"{model.lower()} atau {VARIABEL_PYTHON[model]})")
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR), "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryDirectory(prefix="pdhl_pekerja_") as tmp:
        masuk, keluar = Path(tmp) / "masukan.json", Path(tmp) / "keluaran.json"
        masuk.write_text(json.dumps(masukan, allow_nan=False), encoding="utf-8")
        try:
            res = subprocess.run([str(python), "-m", MODUL[model], str(masuk), str(keluar)],
                                 env=env, cwd=str(SRC_DIR.parent), capture_output=True, text=True,
                                 timeout=BATAS_WAKTU)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PekerjaGagal(f"pekerja {model} tidak bisa dijalankan dengan {python}: {exc}") from exc
        if res.returncode != 0 or not keluar.exists():
            raise PekerjaGagal(f"pekerja {model} gagal (kode {res.returncode}):\n"
                               f"{res.stderr.strip()[-2000:]}")
        return json.loads(keluar.read_text(encoding="utf-8"))


def utama(hitung, argv):
    """Titik masuk bersama pekerja: baca masukan JSON, hitung, tulis keluaran JSON."""
    masuk, keluar = Path(argv[0]), Path(argv[1])
    hasil = hitung(json.loads(masuk.read_text(encoding="utf-8")))
    keluar.write_text(json.dumps(hasil, allow_nan=False), encoding="utf-8")
    return 0
