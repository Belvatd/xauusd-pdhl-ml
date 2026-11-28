"""Kunci-2 Gradient Boosting: pembekuan komponen model akhir sebelum data uji disentuh.

Mencerminkan `model.lstm.kunci_2`. Yang dibekukan (`docs/KETETAPAN_PENELITIAN.md` §11):

- `model_akhir_lgbm.txt`  model akhir LightGBM (byte yang sama dengan `model_sha256` RM-25)
- `kunci_2_gb.json`       konfigurasi, kolom fitur, τ, m_rev, m_cont, δ dan grid δ, peluang B0/B1
                          akhir, metode SHAP, versi pustaka, commit
- `KUNCI-2_gb_beku.md`    sertifikat yang bisa dibaca manusia
- `MANIFEST_KUNCI_2_GB.json`  SHA-256 berkas beku, artefak tahap, skrip GB, manifest Kunci-1, serta data masukan pipeline

Segel ditulis sekali ke `runs/<nama>/model/gradient_boosting/kunci_2/` (hanya-baca). Menjalankan
ulang aman: isi diverifikasi identik dan tidak pernah ditimpa. Hanya pustaka standar yang dipakai;
model dimuat ulang dan dicocokkan dengan prediksi 2024 pada gladi eksekusi uji
(`python -m model.evaluasi_uji jalankan`). Data uji `kunci_uji/` tidak pernah dibuka di sini.
"""
import json
from pathlib import Path

from pdhl_data import common

from .. import segel
from . import model_akhir, walk_forward as wf
from .fitur import FEATURE_COLS

PACKAGE_DIR = Path(__file__).resolve().parent
DIR_NAME = "kunci_2"
MANIFEST_NAME = "MANIFEST_KUNCI_2_GB.json"
PARAM_NAME = "kunci_2_gb.json"
CERT_NAME = "KUNCI-2_gb_beku.md"
SCRIPTS = ("__init__.py", "__main__.py", "bandingkan.py", "fitur.py", "jalur.py", "kunci.py",
           "kunci_2.py", "laporan_fitur.py", "laporan_model_akhir.py", "model_akhir.py",
           "pembanding.py", "walk_forward.py")
ARTEFAK = ("data/features_dev.csv", "data/features_calib.csv", "data/pembanding_oof_dev.csv",
           "data/walk_forward_oof_dev.csv", "data/model_akhir_calib.csv",
           "output/fitur_rekonsiliasi.json", "output/pembanding_rekonsiliasi.json",
           "output/walk_forward_rekonsiliasi.json", "output/model_akhir_rekonsiliasi.json")
ATURAN = ("Pembekuan penuh komponen Gradient Boosting sebelum menyentuh data uji (Metodologi "
          "Pemodelan §7). Perubahan komponen apa pun setelah Kunci-2 dianggap pelanggaran segel.")
METODE_SHAP = ("TreeSHAP bawaan LightGBM, `Booster.predict(pred_contrib=True)`, atas skor mentah "
               "(logit) setiap kelas; satuan skor mentah, tidak dibagi τ")


class Kunci2Error(segel.SegelError):
    """Segel Kunci-2 GB rusak, berubah, tidak lengkap, atau rantai integritasnya putus."""


def kunci_2_dir(paths):
    return paths.root / DIR_NAME


def _skrip_sha256():
    out = {}
    for name in SCRIPTS:
        p = PACKAGE_DIR / name
        if not p.exists():
            raise Kunci2Error(f"skrip {p} tidak ditemukan")
        out[f"model/gradient_boosting/{name}"] = common.sha256_file(p)
    return out


def manifest_kunci_1_sha256(kunci_dir):
    """SHA-256 manifest Kunci-1 di `kunci_dir`."""
    berkas = sorted(Path(kunci_dir).glob("MANIFEST_KUNCI_1*.json"))
    if not berkas:
        raise Kunci2Error(f"{kunci_dir}: tidak ada manifest Kunci-1")
    return {p.name: common.sha256_file(p) for p in berkas}


def _artefak_sha256(paths):
    out = {}
    for rel in ARTEFAK:
        p = paths.root / rel
        if not p.exists():
            raise Kunci2Error(f"artefak tahap hilang: {p}; jalankan tahap sebelumnya dulu")
        out[rel] = {"sha256": common.sha256_file(p), "bytes": p.stat().st_size}
    return out


def _audit_rantai(paths, kunci, sumber):
    """RM-25..RM-27 harus dihitung dari data, fitur, dan Kunci-1 yang sekarang."""
    rp = paths.output / "model_akhir_rekonsiliasi.json"
    mp = paths.model / model_akhir.MODEL_BERKAS
    if not rp.exists() or not mp.exists():
        raise FileNotFoundError(f"{rp} / {mp} belum ada; jalankan tahap `model-akhir` dulu")
    recon = json.loads(rp.read_text(encoding="utf-8"))
    masukan = model_akhir._masukan(paths)
    if not (paths.output / "fitur_rekonsiliasi.json").exists():
        raise FileNotFoundError(f"{paths.output / 'fitur_rekonsiliasi.json'} belum ada; jalankan "
                                "tahap `fitur` dulu")
    beda = [n for n, p in masukan.items() if recon["sumber_sha256"].get(n) != common.sha256_file(p)]
    if beda:
        raise Kunci2Error(f"masukan model akhir berubah sejak RM-25: {', '.join(beda)}; jalankan "
                          "ulang tahap `model-akhir`")
    teks_model = mp.read_bytes()
    if common.sha256_bytes(teks_model) != recon["model_sha256"]:
        raise Kunci2Error(f"{mp} berbeda dari model_sha256 di rekonsiliasi RM-25")
    aturan = recon["aturan_keputusan"]
    fitur_recon = json.loads((paths.output / "fitur_rekonsiliasi.json").read_text(encoding="utf-8"))
    # Nilai parameter yang dipakai model harus sama dengan Kunci-1 sekarang. Yang dibandingkan
    # nilainya, bukan hash berkas Kunci-1, sehingga tata ulang berkas tidak membatalkan model.
    cek = {
        "kolom_fitur": recon["kolom_fitur"] == wf.kolom_fitur(),
        "parameter LightGBM": recon["params"] == wf.params_lgbm(recon["konfigurasi"], kunci.teknis),
        "rentang τ": [float(v) for v in recon["kalibrasi"]["rentang"]]
                     == [float(v) for v in kunci.teknis["temperature_rentang"]],
        "theta B1": fitur_recon.get("theta_b1") == kunci.theta,
        "a/b": (aturan["a"], aturan["b"]) == (kunci.a, kunci.b),
        "delta": aturan["delta"] == kunci.delta and tuple(aturan["delta_grid"]) == kunci.delta_grid,
        "data masukan pipeline": recon.get("sumber_pipeline_sha256") == sumber.get("sumber_sha256"),
    }
    gagal = [nama for nama, ok in cek.items() if not ok]
    if gagal:
        raise Kunci2Error(f"rekonsiliasi RM-25 tidak sesuai keadaan sekarang: {', '.join(gagal)}")
    return recon, teks_model


def _param_beku(cfg_name, label, kunci, recon, sumber):
    kal, aturan = recon["kalibrasi"], recon["aturan_keputusan"]
    return {
        "konfigurasi": cfg_name, "jalur": "gradient_boosting", "aturan": ATURAN,
        "kunci_1_label": {k: label[k] for k in ("a", "b", "T", "k")},
        "fitur": {"n_fitur": len(FEATURE_COLS), "nama_fitur": list(FEATURE_COLS),
                  "kolom_fitur": list(recon["kolom_fitur"]), "theta_b1": kunci.theta},
        "model": {"terpilih": dict(recon["konfigurasi"]), "params": dict(recon["params"]),
                  "jumlah_pohon": recon["jumlah_pohon"], "berkas_model": model_akhir.MODEL_BERKAS,
                  "model_sha256": recon["model_sha256"], "n_dev_latih": recon["n_latih"],
                  "n_dev_purged": recon["n_purged"]},
        "kalibrasi": {"tau": float(kal["tau"]), "metode": "golden_section",
                      "rentang": list(kal["rentang"]), "n_calib": recon["n_calib"],
                      "log_loss_raw_2024": kal["sebelum"]["log_loss"],
                      "log_loss_cal_2024": kal["sesudah"]["log_loss"]},
        "aturan_keputusan": {"m_rev": float(aturan["m_rev"]), "m_cont": float(aturan["m_cont"]),
                             "n_netral_dev": aturan["n_netral"],
                             "delta_utama": float(aturan["delta"]),
                             "delta_grid": list(aturan["delta_grid"])},
        "pembanding_akhir_dev": dict(recon["pembanding_dev"]),
        "shap": {"metode": METODE_SHAP},
        "lingkungan": dict(recon["lingkungan"]),
        "versi_pdhl_data": sumber.get("versi_pdhl_data"),
    }


def _sertifikat(param, entries):
    m, kal, ak, env = param["model"], param["kalibrasi"], param["aturan_keputusan"], param["lingkungan"]
    lines = [
        f"# Kunci-2: Pembekuan Model Gradient Boosting (`{param['konfigurasi']}`)", "",
        "Sertifikat pembekuan komponen model LightGBM sebelum data uji `kunci_uji/` (2025 – Juli "
        f"2026) disentuh. Berkas di folder `{DIR_NAME}/` hanya-baca dan disegel dengan SHA-256 "
        f"pada `{MANIFEST_NAME}`.", "",
        "## 1. Komponen beku", "",
        f"- **Model:** `{m['terpilih']['id']}`, {m['jumlah_pohon']} pohon, "
        f"{param['fitur']['n_fitur']} fitur ({len(param['fitur']['kolom_fitur'])} kolom sesudah "
        f"one-hot), dilatih pada {m['n_dev_latih']} event dev (purge {m['n_dev_purged']}).",
        f"- **Kalibrasi:** τ = {kal['tau']:.6f} (n = {kal['n_calib']}; log loss 2024 "
        f"{kal['log_loss_raw_2024']:.4f} → {kal['log_loss_cal_2024']:.4f}).",
        f"- **Aturan keputusan:** m_rev = {ak['m_rev']:+.6f}R, m_cont = {ak['m_cont']:+.6f}R "
        f"(n Netral dev = {ak['n_netral_dev']}), δ = {ak['delta_utama']:g}R, "
        f"grid δ = {ak['delta_grid']}.",
        "- **Pembanding:** peluang B0 dan B1 akhir dari data dev (lihat `kunci_2_gb.json`).",
        f"- **SHAP:** {param['shap']['metode']}.",
        f"- **Lingkungan:** Python {env.get('python')}, LightGBM {env.get('lightgbm')}, "
        f"NumPy {env.get('numpy')} ({env.get('platform')}).",
        "- **Status data uji:** belum disentuh.", "",
        "## 2. Berkas beku", "",
        "| Berkas | Ukuran (byte) | SHA-256 |", "|---|---:|---|",
    ]
    lines += [f"| `{n}` | {entries[n]['bytes']} | `{entries[n]['sha256']}` |" for n in sorted(entries)]
    lines += ["", "## 3. Verifikasi sebelum eksekusi tunggal", "", "```bash",
              "PYTHONPATH=src python3 -m model.gradient_boosting verifikasi-kunci-2 "
              f"--config configs/{param['konfigurasi']}.json", "```", ""]
    return "\n".join(lines)


def run_kunci_2(paths, kunci, sumber, cfg_name, label, kunci_dir):
    """Audit rantai RM-25..RM-27, bekukan komponen GB, dan segel `MANIFEST_KUNCI_2_GB.json`.

    `label` = bagian `label` konfigurasi (a/b/T/k); `kunci_dir` = folder Kunci-1."""
    recon, teks_model = _audit_rantai(paths, kunci, sumber)
    # Commit git hanya dicatat di manifest (`git`), bukan di berkas beku: isi berkas beku harus
    # sama pada setiap commit agar segel bisa diverifikasi ulang sesudah commit berikutnya.
    param = _param_beku(cfg_name, label, kunci, recon, sumber)
    files = {model_akhir.MODEL_BERKAS: teks_model,
             PARAM_NAME: (json.dumps(param, indent=2, ensure_ascii=False) + "\n").encode()}
    files[CERT_NAME] = _sertifikat(param, segel.entri(files)).encode()
    info = {
        "rm": "Kunci-2", "konfigurasi": cfg_name, "jalur": "gradient_boosting", "aturan": ATURAN,
        "terpilih": dict(recon["konfigurasi"]), "tau": param["kalibrasi"]["tau"],
        "m_rev": param["aturan_keputusan"]["m_rev"], "m_cont": param["aturan_keputusan"]["m_cont"],
        "delta_utama": param["aturan_keputusan"]["delta_utama"],
        "artefak_tahap": _artefak_sha256(paths),
        "kunci_1_sha256": dict(kunci.manifest_sha256),
        "manifest_kunci_1_sha256": manifest_kunci_1_sha256(kunci_dir),
        "sumber_pipeline_sha256": dict(sumber.get("sumber_sha256", {})),
        "skrip_gb_sha256": _skrip_sha256(),
        "lingkungan": dict(recon["lingkungan"]),
        "versi_pdhl_data": sumber.get("versi_pdhl_data"), "git": sumber.get("commit"),
    }
    try:
        manifest, baru = segel.tulis_atau_cek(kunci_2_dir(paths), files, MANIFEST_NAME, info)
    except segel.SegelError as exc:
        raise Kunci2Error(str(exc)) from exc
    return {"manifest": manifest, "baru_disegel": baru, "dir": str(kunci_2_dir(paths))}


def verifikasi_kunci_2(paths, kunci, sumber=None, kunci_dir=None):
    """Segel di disk harus utuh dan masih sesuai Kunci-1, data masukan, dan skrip GB."""
    d = kunci_2_dir(paths)
    try:
        manifest = segel.verifikasi(d, MANIFEST_NAME)
    except segel.SegelError as exc:
        raise Kunci2Error(f"{exc}; jalankan tahap `kunci-2` bila segel belum dibuat") from exc
    if manifest.get("kunci_1_sha256") != kunci.manifest_sha256:
        raise Kunci2Error("hash Kunci-1 di manifest Kunci-2 berbeda dari configs/kunci_1/ saat ini")
    if kunci_dir is not None:
        kini = manifest_kunci_1_sha256(kunci_dir)
        beda = [n for n, h in manifest.get("manifest_kunci_1_sha256", {}).items() if kini.get(n) != h]
        if beda:
            raise Kunci2Error(f"manifest Kunci-1 berubah sejak Kunci-2 disegel: {', '.join(beda)}")
    if sumber is not None and manifest.get("sumber_pipeline_sha256") != sumber.get("sumber_sha256"):
        raise Kunci2Error("hash data pipeline di manifest Kunci-2 berbeda dari runs/<cfg>/data/")
    skrip = _skrip_sha256()
    if manifest.get("skrip_gb_sha256") != skrip:
        beda = [k for k, v in skrip.items() if manifest.get("skrip_gb_sha256", {}).get(k) != v]
        raise Kunci2Error(f"skrip GB berubah sejak Kunci-2 disegel: {', '.join(beda)}")
    param = json.loads((d / PARAM_NAME).read_text(encoding="utf-8"))
    if common.sha256_file(d / model_akhir.MODEL_BERKAS) != param["model"]["model_sha256"]:
        raise Kunci2Error("model beku berbeda dari model_sha256 di kunci_2_gb.json")
    return {"ok": True, "dikunci_pada": manifest["dikunci_pada"],
            "n_berkas_beku": len(manifest[segel.KUNCI_BERKAS]), "n_skrip": len(skrip),
            "terpilih": manifest["terpilih"]["id"], "tau": manifest["tau"],
            "m_rev": manifest["m_rev"], "delta_utama": manifest["delta_utama"],
            "manifest_sha256": common.sha256_file(d / MANIFEST_NAME), "param": param}


def ringkas(res):
    m = res["manifest"]
    status = "BARU DISEGEL (hanya-baca)" if res["baru_disegel"] else "sudah disegel, isi identik"
    return "\n".join([
        f"Kunci-2 GB [{status}] di {res['dir']}",
        f"  Dikunci pada : {m['dikunci_pada']} | {len(m[segel.KUNCI_BERKAS])} berkas beku + "
        f"{MANIFEST_NAME}",
        f"  Komponen     : {m['terpilih']['id']}, τ = {m['tau']:.6f}, m_rev = {m['m_rev']:+.4f}R, "
        f"δ = {m['delta_utama']:g}R"])


def ringkas_verifikasi(res):
    return (f"Verifikasi Kunci-2 GB: OK ({res['n_berkas_beku']} berkas beku, {res['n_skrip']} skrip, "
            f"Kunci-1 dan data masukan cocok) | {res['terpilih']}, τ={res['tau']:.6f}, "
            f"m_rev={res['m_rev']:+.4f}R, δ={res['delta_utama']:g}R | manifest SHA-256 "
            f"{res['manifest_sha256'][:16]}…")
