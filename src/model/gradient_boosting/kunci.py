"""Parameter terkunci Kunci-1 untuk pemodelan Gradient Boosting.

`configs/kunci_1/` berisi parameter yang ditetapkan sebelum data uji dibuka, beserta manifest
SHA-256-nya. Sebelum tahap apa pun dijalankan, SHA-256 setiap berkas dicocokkan dengan manifest dan
a/b/T/k di `configs/<nama>.json` harus sama dengan `kunci_1.json`. Dengan begitu parameter fitur,
baseline, dan walk-forward tidak bisa berubah diam-diam. Penjelasannya ada di
`docs/KETETAPAN_PENELITIAN.md`.

Berkas yang dipakai:
    kunci_1.json           parameter label a/b/T/k (a/b juga dipakai nilai harapan R)
    kunci_1_fitur.json     fitur 13-15 (f13 wick penolakan, f14 CMF-21 bertanda d, f15 permutation
                           entropy 48) dan aturan B1 (theta wick)
    kunci_1_analisis.json  kelas, clip log loss, Laplace B1, bin ECE, δ dan grid δ, bootstrap,
                           grid/teknis LightGBM, seed, toleransi seri, rentang τ
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

from pdhl_data import common
from pdhl_data.common import CLASSES

MANIFEST = "MANIFEST_KUNCI_1.json"
LABEL_JSON = "kunci_1.json"
FITUR_JSON = "kunci_1_fitur.json"
ANALISIS_JSON = "kunci_1_analisis.json"
LABEL_KEYS = ("a", "b", "T", "k")
FITUR_DASAR = 12          # fitur 1-12 (docs/KETETAPAN_PENELITIAN.md §3)
NO_FITUR_TAMBAHAN = (13, 14, 15)


class KunciError(ValueError):
    """Berkas Kunci-1 tidak ada, berubah, atau tidak konsisten."""


@dataclass(frozen=True)
class Kunci:
    """Nilai Kunci-1 yang dipakai tahap pemodelan."""
    theta: float               # aturan B1: f13_wick_penolakan >= theta
    laplace: int               # koreksi Laplace B1 bila satu kelompok kehilangan kelas
    clip: float                # batas bawah peluang untuk log loss
    toleransi_seri: float      # selisih log loss yang dianggap seri saat memilih konfigurasi
    k: int                     # jeda candle keputusan (label)
    a: float                   # barrier target label (kelipatan ATR), dipakai nilai harapan R
    b: float                   # barrier stop label (kelipatan ATR)
    ece_bin: int               # jumlah bin ECE dan diagram reliabilitas
    delta: float               # ambang nilai harapan aturan keputusan (R)
    delta_grid: tuple          # δ untuk kurva cakupan (deskriptif)
    teknis: dict               # bagian `teknis` kunci_1_analisis.json (grid LightGBM, seed, rentang τ)
    fitur_tambahan: tuple      # fitur 13-15: nama dan parameter jendela
    manifest_sha256: dict      # nama berkas Kunci-1 -> SHA-256 (sudah dicek)


def _baca_json(path):
    path = Path(path)
    if not path.exists():
        raise KunciError(f"{path}: berkas Kunci-1 tidak ada")
    with open(path) as f:
        return json.load(f)


def _angka(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def kunci_dir_bawaan(config_path):
    """Folder Kunci-1 bawaan: `kunci_1/` di samping berkas konfigurasi."""
    return Path(config_path).resolve().parent / "kunci_1"


def cek_manifest(kunci_dir):
    """SHA-256 setiap berkas Kunci-1 harus sama dengan manifest; mengembalikan salinan hash."""
    kunci_dir = Path(kunci_dir)
    expected = _baca_json(kunci_dir / MANIFEST).get("sha256")
    if not isinstance(expected, dict) or not expected:
        raise KunciError(f"{kunci_dir / MANIFEST}: bagian sha256 kosong")
    tanpa_hash = [n for n in (LABEL_JSON, FITUR_JSON, ANALISIS_JSON) if n not in expected]
    if tanpa_hash:
        raise KunciError(f"{kunci_dir / MANIFEST}: berkas yang dimuat tidak tercatat di manifest: "
                         f"{', '.join(tanpa_hash)}")
    beda = _beda_hash(kunci_dir, expected)
    if beda:
        raise KunciError(f"berkas Kunci-1 berbeda dari {MANIFEST}: {', '.join(beda)}. "
                         "Berkas Kunci-1 tidak boleh diubah.")
    return dict(expected)


def _beda_hash(kunci_dir, expected):
    """Nama berkas yang tidak ada atau SHA-256-nya berbeda dari `expected`."""
    beda = []
    for name, sha in expected.items():
        p = kunci_dir / name
        if not p.exists():
            beda.append(f"{name} (tidak ada)")
        elif common.sha256_file(p) != sha:
            beda.append(name)
    return beda


def load_fitur(path):
    """Fitur 13-15 dan aturan B1 dari `kunci_1_fitur.json`."""
    raw = _baca_json(path)
    extra, b1 = raw.get("fitur_tambahan"), raw.get("B1")
    theta = b1.get("theta") if isinstance(b1, dict) else None
    checks = {
        "fitur_tambahan harus daftar fitur no. 13, 14, 15 yang bernama":
            isinstance(extra, list) and all(isinstance(e, dict) for e in extra)
            and tuple(e.get("no") for e in extra) == NO_FITUR_TAMBAHAN
            and all(isinstance(e.get("nama"), str) and e["nama"] for e in extra),
        f"jumlah_fitur_akhir harus {FITUR_DASAR + len(NO_FITUR_TAMBAHAN)}":
            raw.get("jumlah_fitur_akhir") == FITUR_DASAR + len(NO_FITUR_TAMBAHAN),
        "B1.theta harus angka di antara 0 dan 1": _angka(theta) and 0 < theta < 1,
    }
    bad = [msg for msg, ok in checks.items() if not ok]
    if bad:
        raise KunciError(f"{path}: " + "; ".join(bad))
    return raw


def load_analisis(path):
    """Parameter analisis dari `kunci_1_analisis.json`; nilai inti dicek terhadap ketetapan."""
    raw = _baca_json(path)
    rq21, sup = raw.get("rq1", {}), raw.get("rq2", {})
    teknis = raw.get("teknis", {})
    boot = raw.get("bootstrap", {})
    clip, laplace = rq21.get("clip_probabilitas"), rq21.get("B1_laplace_bila_sel_kosong")
    tol = teknis.get("toleransi_seri_logloss")
    ece_bin, rentang_tau = rq21.get("ece_bin"), teknis.get("temperature_rentang")
    grid = sup.get("delta_grid")
    checks = {
        "kelas harus [Reversal, Continuation, Netral]": tuple(raw.get("kelas", ())) == CLASSES,
        "bootstrap harus 2.000 ulangan klaster week_start":
            boot.get("n") == 2000 and boot.get("klaster") == "week_start",
        "delta_utama harus 0,1 dan ada di delta_grid":
            sup.get("delta_utama") == 0.1 and isinstance(grid, list) and 0.1 in grid,
        "clip_probabilitas harus di antara 0 dan 1": _angka(clip) and 0 < clip < 1,
        "B1_laplace_bila_sel_kosong harus bilangan bulat >= 0":
            isinstance(laplace, int) and not isinstance(laplace, bool) and laplace >= 0,
        "toleransi_seri_logloss harus >= 0": _angka(tol) and tol >= 0,
        "teknis.lightgbm harus ada": isinstance(teknis.get("lightgbm"), dict),
        "ece_bin harus bilangan bulat >= 1":
            isinstance(ece_bin, int) and not isinstance(ece_bin, bool) and ece_bin >= 1,
        "delta_grid harus daftar angka": isinstance(grid, list) and all(_angka(d) for d in grid),
        "temperature_rentang harus [bawah, atas] dengan 0 < bawah < atas":
            isinstance(rentang_tau, list) and len(rentang_tau) == 2
            and all(_angka(t) for t in rentang_tau) and 0 < rentang_tau[0] < rentang_tau[1],
    }
    bad = [msg for msg, ok in checks.items() if not ok]
    if bad:
        raise KunciError(f"{path}: " + "; ".join(bad))
    return raw


def cek_label(cfg_label, kunci_label):
    """a/b/T/k konfigurasi pipeline harus sama dengan kunci_1.json."""
    beda = [key for key in LABEL_KEYS
            if not (_angka(kunci_label.get(key)) and float(cfg_label[key]) == float(kunci_label[key]))]
    if beda:
        raise KunciError(f"parameter label konfigurasi berbeda dari {LABEL_JSON}: {', '.join(beda)}")


def muat_kunci(cfg, kunci_dir):
    """Cek manifest, cek label, lalu kembalikan nilai Kunci-1 untuk tahap pemodelan."""
    kunci_dir = Path(kunci_dir)
    sha = cek_manifest(kunci_dir)
    label = _baca_json(kunci_dir / LABEL_JSON)
    cek_label(cfg["label"], label)
    fitur = load_fitur(kunci_dir / FITUR_JSON)
    rq2 = load_analisis(kunci_dir / ANALISIS_JSON)
    rq21, sup = rq2["rq1"], rq2["rq2"]
    return Kunci(theta=float(fitur["B1"]["theta"]),
                 laplace=int(rq21["B1_laplace_bila_sel_kosong"]),
                 clip=float(rq21["clip_probabilitas"]),
                 toleransi_seri=float(rq2["teknis"]["toleransi_seri_logloss"]),
                 k=int(label["k"]), a=float(label["a"]), b=float(label["b"]),
                 ece_bin=int(rq21["ece_bin"]), delta=float(sup["delta_utama"]),
                 delta_grid=tuple(float(d) for d in sup["delta_grid"]),
                 teknis=rq2["teknis"],
                 fitur_tambahan=tuple(dict(e) for e in fitur["fitur_tambahan"]),
                 manifest_sha256=sha)
