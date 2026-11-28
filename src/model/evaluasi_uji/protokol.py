"""Protokol pembukaan data uji: rantai verifikasi dan penerbit izin baca `kunci_uji/`.

Urutan yang wajib lolos sebelum data uji boleh dibaca (docs/KETETAPAN_PENELITIAN.md §11; `configs/<nama>.json`
-> lock.aturan; README `kunci_uji/`):

1. `cek_rantai_kunci_1`  setiap manifest arsip Kunci-1 cocok dengan berkasnya dan saling
                         mencatat hash manifest sebelumnya.
2. `cek_git`             kode `src/` dan `configs/` sudah di-commit (commit dicatat di log).
3. `cek_segel`           Kunci-2 GB dan LSTM utuh; label, δ, dan peluang B0/B1 kedua segel sama.
4. `cek_kunci_uji`       SHA-256 ketiga berkas uji cocok dengan manifest kunci uji dan acuan
                         reproduksi. Hanya byte yang di-hash; isinya tidak diurai.
5. `terbitkan_izin`      hanya bila pengguna memberi `--buka-data-uji`.

`data_uji.muat_terkunci` menolak bekerja tanpa izin dari langkah 5.
"""
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pdhl_data import common, split

from ..gradient_boosting import kunci_2 as gb_k2
from ..lstm import kunci_2 as lstm_k2

MANIFEST_DASAR = "MANIFEST_KUNCI_1.json"
MANIFEST_LANJUTAN = ("MANIFEST_KUNCI_1_ADENDUM_3.json", "MANIFEST_KUNCI_1_ADENDUM_4.json",
                    "MANIFEST_KUNCI_1_ADENDUM_5.json")
EKSEKUSI_JSON = "kunci_1_adendum_5.json"
BERKAS_UJI = ("events_test.csv", "bars_test.csv", "sessions_test.csv")
MODEL = ("GB", "LSTM")
TOL_M = 1e-12            # m_rev/m_cont kedua segel dihitung di Python berbeda (bit terakhir sum())
REPO_ROOT = Path(__file__).resolve().parents[3]
JALUR_GIT = ("src", "configs", "references", "pyproject.toml")
_SAH = object()


class ProtokolError(RuntimeError):
    """Salah satu syarat pembukaan data uji tidak terpenuhi."""


@dataclass(frozen=True)
class Izin:
    """Izin baca `kunci_uji/`. Hanya dibuat oleh `terbitkan_izin`."""
    lock_dir: Path
    berkas_sha256: dict        # nama berkas uji -> SHA-256 menurut manifest kunci uji
    _tanda: object = None

    @property
    def sah(self):
        return self._tanda is _SAH


def _json(path):
    path = Path(path)
    if not path.exists():
        raise ProtokolError(f"{path} tidak ada")
    return json.loads(path.read_text(encoding="utf-8"))


def _beda_hash(folder, harapan):
    beda = []
    for name, sha in harapan.items():
        p = Path(folder) / name
        if not p.exists():
            beda.append(f"{name} (tidak ada)")
        elif common.sha256_file(p) != sha:
            beda.append(name)
    return beda


# ---------------------------------------------------------------- 1. arsip Kunci-1
def muat_ketetapan_eksekusi(path):
    """Ketetapan eksekusi terbaca mesin (`kunci_1_adendum_5.json`); menolak isi tidak lengkap."""
    raw = _json(path)
    boot, kon = raw.get("bootstrap", {}), raw.get("konvensi", {})
    cek = {
        "nomor berkas harus 5": raw.get("adendum") == 5,
        "model_dievaluasi harus [GB, LSTM]": tuple(raw.get("model_dievaluasi", ())) == MODEL,
        "bootstrap.pembangkit harus random.Random": boot.get("pembangkit") == "random.Random",
        "bootstrap.tingkat_sensitivitas harus di antara 0 dan 1":
            isinstance(boot.get("tingkat_sensitivitas"), float)
            and 0 < boot["tingkat_sensitivitas"] < 1,
        "pengecualian_hash_skrip_kunci_uji harus objek":
            isinstance(raw.get("pengecualian_hash_skrip_kunci_uji"), dict),
        "konvensi.spread_gambar_r_kumulatif harus daftar angka":
            isinstance(kon.get("spread_gambar_r_kumulatif"), list)
            and all(isinstance(s, (int, float)) for s in kon["spread_gambar_r_kumulatif"]),
        "konvensi.desimal_berkas_beku harus 10": kon.get("desimal_berkas_beku") == 10,
    }
    gagal = [pesan for pesan, ok in cek.items() if not ok]
    if gagal:
        raise ProtokolError(f"{path}: " + "; ".join(gagal))
    return raw


def cek_rantai_kunci_1(kunci_dir):
    """Manifest dasar dan setiap manifest lanjutan harus cocok dengan berkas dan manifest sebelumnya.

    Mengembalikan {"manifest": {nama manifest: sha}, "berkas": {nama berkas: sha},
    "ketetapan": ketetapan eksekusi}."""
    kunci_dir = Path(kunci_dir)
    dasar = _json(kunci_dir / MANIFEST_DASAR).get("sha256") or {}
    beda = _beda_hash(kunci_dir, dasar)
    if not dasar or beda:
        raise ProtokolError(f"berkas Kunci-1 berbeda dari {MANIFEST_DASAR}: {', '.join(beda) or '-'}")
    berkas, sebelumnya = dict(dasar), [MANIFEST_DASAR]
    for nama in MANIFEST_LANJUTAN:
        raw = _json(kunci_dir / nama)
        sha, lama = raw.get("sha256") or {}, raw.get("manifest_sebelumnya") or {}
        if set(lama) != set(sebelumnya):
            raise ProtokolError(f"{nama}: manifest_sebelumnya harus memuat tepat "
                                f"{', '.join(sebelumnya)}")
        if not set(berkas) <= set(sha):
            raise ProtokolError(f"{nama}: tidak mencatat ulang seluruh berkas manifest sebelumnya")
        if any(sha[n] != h for n, h in berkas.items()):
            raise ProtokolError(f"{nama}: hash berkas lama berbeda dari manifest sebelumnya")
        beda = _beda_hash(kunci_dir, sha) + _beda_hash(kunci_dir, lama)
        if beda:
            raise ProtokolError(f"berkas Kunci-1 berbeda dari {nama}: {', '.join(beda)}. Perubahan "
                                "arsip Kunci-1 tidak boleh diubah.")
        berkas, sebelumnya = dict(sha), sebelumnya + [nama]
    if EKSEKUSI_JSON not in berkas:
        raise ProtokolError(f"{MANIFEST_LANJUTAN[-1]}: {EKSEKUSI_JSON} tidak tercatat")
    return {"manifest": {n: common.sha256_file(kunci_dir / n) for n in sebelumnya},
            "berkas": berkas, "ketetapan": muat_ketetapan_eksekusi(kunci_dir / EKSEKUSI_JSON)}


def tulis_manifest_terakhir(kunci_dir, dibuat_utc):
    """Tulis manifest terakhir arsip Kunci-1 dari isi naskah terakhir yang sekarang.

    Manifest sebelumnya harus cocok lebih dulu. Dipanggil lewat tahap `segel-ketetapan`,
    yang menolak bila Kunci-2 GB sudah disegel atau data uji sudah dibuka."""
    kunci_dir = Path(kunci_dir)
    sebelumnya = [MANIFEST_DASAR, *MANIFEST_LANJUTAN[:-1]]
    lama = _json(kunci_dir / sebelumnya[-1])["sha256"]
    beda = _beda_hash(kunci_dir, lama)
    if beda:
        raise ProtokolError(f"berkas Kunci-1 berbeda dari {sebelumnya[-1]}: {', '.join(beda)}")
    muat_ketetapan_eksekusi(kunci_dir / EKSEKUSI_JSON)
    manifest = {
        "dibuat_utc": dibuat_utc,
        "keterangan": "Kunci-1 Adendum 5 (28 Nov 2026): GB dan LSTM sama-sama dievaluasi pada data "
                      "uji (ADENDUM_3.md 2.7 dicabut); rincian bootstrap, konvensi metrik pendukung, "
                      "dan pelaksanaan eksekusi tunggal. Manifest lama tidak ditimpa; sembilan "
                      "berkas sebelumnya tidak berubah (hash sama dengan "
                      "MANIFEST_KUNCI_1_ADENDUM_4.json).",
        "manifest_sebelumnya": {n: common.sha256_file(kunci_dir / n) for n in sebelumnya},
        "sha256": {**lama, **{n: common.sha256_file(kunci_dir / n)
                              for n in ("ADENDUM_5.md", EKSEKUSI_JSON)}},
    }
    path = kunci_dir / MANIFEST_LANJUTAN[-1]
    sementara = path.with_name(path.name + ".tmp")
    sementara.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(sementara, path)
    return path


# ---------------------------------------------------------------- 2. git
def info_git():
    """Commit HEAD dan status kode, Kunci-1, dan acuan (None bila bukan repo git)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        kotor = git("status", "--porcelain", "--", *JALUR_GIT)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return {"commit": head, "ada_perubahan_belum_commit": bool(kotor)}


def cek_git(info):
    """Kode, Kunci-1, dan acuan harus sudah di-commit (src/, configs/, references/, pyproject.toml)."""
    if info is None:
        raise ProtokolError("commit git tidak bisa dibaca; eksekusi uji harus dari repo git")
    if info.get("ada_perubahan_belum_commit"):
        raise ProtokolError(f"ada perubahan yang belum di-commit di {', '.join(JALUR_GIT)}; commit "
                            "dulu agar commit yang tercatat di log pembukaan mewakili kode yang "
                            "berjalan")
    return info


def cek_pilihan_pembukaan(args):
    """Pembukaan data uji hanya dengan Kunci-1 dan acuan bawaan repo (yang tercakup cek git)."""
    dilarang = [nama for nama, nilai in (("--tanpa-acuan", args.tanpa_acuan),
                                         ("--kunci-dir", args.kunci_dir),
                                         ("--reference", args.reference)) if nilai]
    if args.buka_data_uji and dilarang:
        raise ProtokolError(f"{', '.join(dilarang)} tidak boleh dipakai bersama --buka-data-uji: "
                            "eksekusi tunggal wajib memakai configs/kunci_1/ dan "
                            "references/<nama>.json milik repo")


# ---------------------------------------------------------------- 3. Kunci-2
def _param_lstm(paths_lstm):
    return _json(paths_lstm.kunci_2 / lstm_k2.PARAM_NAME)


def cek_konsistensi_segel(gb, lstm):
    """Kedua segel harus memakai label, δ, dan pembanding yang sama."""
    ak_g, ak_l = gb["aturan_keputusan"], lstm["aturan_keputusan"]
    cek = {
        "label a/b/T/k": gb["kunci_1_label"] == lstm["kunci_1_label"],
        "δ utama": ak_g["delta_utama"] == ak_l["delta_utama"],
        "grid δ": list(ak_g["delta_grid"]) == list(ak_l["delta_grid"]),
        "jumlah Netral dev": ak_g["n_netral_dev"] == ak_l["n_netral_dev"],
        "m_rev": abs(ak_g["m_rev"] - ak_l["m_rev"]) <= TOL_M,
        "m_cont": abs(ak_g["m_cont"] - ak_l["m_cont"]) <= TOL_M,
        "peluang B0": gb["pembanding_akhir_dev"]["B0"] == lstm["pembanding_akhir_dev"]["B0"],
        "peluang B1": gb["pembanding_akhir_dev"]["B1"] == lstm["pembanding_akhir_dev"]["B1"],
    }
    gagal = [nama for nama, ok in cek.items() if not ok]
    if gagal:
        raise ProtokolError(f"Kunci-2 GB dan LSTM tidak konsisten: {', '.join(gagal)}")


def cek_segel(paths_gb, kunci_gb, sumber_gb, paths_lstm, kunci_lstm, sumber_lstm, kunci_dir):
    """Verifikasi kedua segel Kunci-2 dan konsistensinya; mengembalikan parameter bekunya."""
    try:
        res_gb = gb_k2.verifikasi_kunci_2(paths_gb, kunci_gb, sumber_gb, kunci_dir)
        res_lstm = lstm_k2.verifikasi_kunci_2(paths_lstm, kunci_lstm, sumber_lstm)
    except (gb_k2.Kunci2Error, lstm_k2.Kunci2Error) as exc:
        raise ProtokolError(f"Kunci-2 tidak lolos verifikasi: {exc}") from exc
    param_gb, param_lstm = res_gb["param"], _param_lstm(paths_lstm)
    cek_konsistensi_segel(param_gb, param_lstm)
    return {"GB": {"dir": gb_k2.kunci_2_dir(paths_gb), "param": param_gb,
                   "manifest_sha256": res_gb["manifest_sha256"],
                   "dikunci_pada": res_gb["dikunci_pada"]},
            "LSTM": {"dir": paths_lstm.kunci_2, "param": param_lstm,
                     "manifest_sha256": res_lstm["manifest_sha256"],
                     "dikunci_pada": res_lstm["dikunci_pada"]}}


# ---------------------------------------------------------------- 4. kunci uji
def cek_kunci_uji(cfg, run_paths, reference, ketetapan):
    """Kunci uji utuh: hash berkas = manifest = acuan; parameter label dan data pemodelan sama.

    Berkas uji hanya di-hash (byte), tidak diurai. Hash skrip pipeline yang berbeda dari manifest
    hanya diterima bila tepat sama dengan pengecualian bernama (KETETAPAN_PENELITIAN.md §11)."""
    lock = run_paths.lock
    manifest = split.read_manifest(cfg, run_paths)
    if manifest is None:
        raise ProtokolError(f"manifest kunci uji tidak ada di {lock}")
    try:
        split.check_lock_params(cfg, manifest)
        split.check_data_files(manifest, run_paths.data)
    except split.LockViolation as exc:
        raise ProtokolError(str(exc)) from exc
    tercatat = {n: v["sha256"] for n, v in manifest["berkas"].items()}
    if set(tercatat) != set(BERKAS_UJI):
        raise ProtokolError(f"manifest kunci uji harus mencatat tepat {', '.join(BERKAS_UJI)}")
    beda = _beda_hash(lock, tercatat)
    if beda:
        raise ProtokolError(f"berkas uji berbeda dari manifest: {', '.join(beda)}. Kunci dianggap "
                            "rusak dan harus dilaporkan.")
    boleh = {*tercatat, cfg["lock"]["manifest"], "README.md"}
    asing = sorted(p.name for p in lock.iterdir() if p.name not in boleh)
    if asing:
        raise ProtokolError(f"berkas asing di {lock}: {', '.join(asing)}")
    if reference is not None:
        files = reference.get("files", {})
        beda = [n for n, h in tercatat.items() if files.get(f"{lock.name}/{n}") != h]
        if beda:
            raise ProtokolError(f"berkas uji berbeda dari acuan reproduksi: {', '.join(beda)}")
    skrip_beda = {n: {"manifest": h, "kini": common.sha256_file(split.PACKAGE_DIR.parent / n)}
                  for n, h in manifest.get("skrip", {}).items()
                  if common.sha256_file(split.PACKAGE_DIR.parent / n) != h}
    if skrip_beda != ketetapan["pengecualian_hash_skrip_kunci_uji"]:
        raise ProtokolError(
            "hash skrip pipeline berbeda dari manifest kunci uji di luar pengecualian yang ditetapkan: "
            f"{json.dumps(skrip_beda, sort_keys=True)}")
    return {"manifest_sha256": common.sha256_file(lock / cfg["lock"]["manifest"]),
            "dikunci_pada": manifest["dikunci_pada"], "berkas": tercatat,
            "event_uji": manifest["event_uji"], "bar_uji": manifest["bar_uji"],
            "pengecualian_skrip": skrip_beda}


# ---------------------------------------------------------------- 5. izin
def terbitkan_izin(run_paths, kunci_uji, *, buka_data_uji):
    """Izin baca data uji; hanya terbit bila pengguna meminta pembukaan secara eksplisit."""
    if buka_data_uji is not True:
        raise ProtokolError("data uji hanya dibuka dengan bendera --buka-data-uji")
    return Izin(lock_dir=Path(run_paths.lock), berkas_sha256=dict(kunci_uji["berkas"]), _tanda=_SAH)
