"""Folder segel hanya-baca dengan manifest SHA-256 (dipakai Kunci-2 GB dan berkas beku eksekusi uji).

Polanya sama dengan `pdhl_data.split.write_lock` dan `model.lstm.kunci_2`: isi ditulis di folder
sementara lalu di-rename (kegagalan di tengah jalan tidak meninggalkan segel setengah jadi), berkas
dibuat 444 dan foldernya 555. Bila segel sudah ada, isi baru harus identik; segel tidak pernah
ditimpa diam-diam.
"""
import datetime as dt
import json
import os
import shutil
import stat
from pathlib import Path

from pdhl_data import common

READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
READ_ONLY_DIR = READ_ONLY | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
KUNCI_BERKAS = "berkas_beku"


class SegelError(RuntimeError):
    """Segel rusak, berubah, tidak lengkap, atau berisi berkas asing."""


def entri(files_bytes):
    """{nama: {sha256, bytes}} dari {nama: isi bytes}."""
    return {name: {"sha256": common.sha256_bytes(raw), "bytes": len(raw)}
            for name, raw in files_bytes.items()}


def _rmtree_paksa(path):
    for p in [path, *path.rglob("*")]:
        os.chmod(p, stat.S_IRWXU)
    shutil.rmtree(path)


def baca_manifest(segel_dir, manifest_name):
    p = Path(segel_dir) / manifest_name
    if not p.exists():
        raise SegelError(f"{p} tidak ditemukan")
    manifest = json.loads(p.read_text(encoding="utf-8"))
    if not manifest.get(KUNCI_BERKAS):
        raise SegelError(f"{p}: bagian `{KUNCI_BERKAS}` kosong")
    return manifest


def verifikasi(segel_dir, manifest_name):
    """Setiap berkas beku harus ada, ber-hash dan berukuran sama, tanpa berkas asing."""
    segel_dir = Path(segel_dir)
    manifest = baca_manifest(segel_dir, manifest_name)
    locked = manifest[KUNCI_BERKAS]
    beda = []
    for name, meta in locked.items():
        p = segel_dir / name
        if not p.exists():
            beda.append(f"{name} (hilang)")
        elif common.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
            beda.append(name)
    if beda:
        raise SegelError(f"berkas beku di {segel_dir} tidak cocok {manifest_name}: {', '.join(beda)}")
    asing = sorted(p.name for p in segel_dir.iterdir() if p.name not in {*locked, manifest_name})
    if asing:
        raise SegelError(f"berkas asing di {segel_dir}: {', '.join(asing)}")
    return manifest


def tulis_atau_cek(segel_dir, files_bytes, manifest_name, manifest_info):
    """Tulis segel sekali (atomik, hanya-baca). Bila sudah ada, isi baru harus identik.

    Mengembalikan (manifest, baru_disegel)."""
    segel_dir = Path(segel_dir)
    entries = entri(files_bytes)
    if (segel_dir / manifest_name).exists():
        lama = verifikasi(segel_dir, manifest_name)
        if ({n: v["sha256"] for n, v in lama[KUNCI_BERKAS].items()}
                != {n: v["sha256"] for n, v in entries.items()}):
            raise SegelError(f"isi baru berbeda dari segel {segel_dir / manifest_name}; segel tidak "
                             "boleh ditimpa diam-diam")
        os.chmod(segel_dir, READ_ONLY_DIR)
        return lama, False
    if segel_dir.exists() and any(segel_dir.iterdir()):
        raise SegelError(f"{segel_dir} tidak kosong tetapi tidak punya {manifest_name}")

    tmp = segel_dir.with_name(segel_dir.name + ".tmp")
    if tmp.exists():
        _rmtree_paksa(tmp)                          # sisa penulisan yang gagal; belum pernah menjadi segel
    tmp.mkdir(parents=True)
    for name, raw in files_bytes.items():
        (tmp / name).write_bytes(raw)
    manifest = {"dikunci_pada": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                KUNCI_BERKAS: entries, **manifest_info}
    (tmp / manifest_name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    for p in tmp.iterdir():
        os.chmod(p, READ_ONLY)
    if segel_dir.exists():
        segel_dir.rmdir()                           # folder kosong
    tmp.rename(segel_dir)
    os.chmod(segel_dir, READ_ONLY_DIR)
    return manifest, True
