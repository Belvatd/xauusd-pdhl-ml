"""Tes segel Kunci-2 Gradient Boosting (tanpa lightgbm: model akhir dilatih dengan pelatih palsu)."""
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_gb_model_akhir as tma  # noqa: E402
from model import segel  # noqa: E402
from model.evaluasi_uji import protokol  # noqa: E402
from model.gradient_boosting import __main__ as cli  # noqa: E402
from model.gradient_boosting import jalur, kunci_2, model_akhir as ma  # noqa: E402
from pdhl_data import common  # noqa: E402
from pdhl_data.config import load_config  # noqa: E402

KUNCI_DIR = ROOT / "configs" / "kunci_1"
CFG = load_config(ROOT / "configs" / "tesis.json")
SUMBER = {"versi_pdhl_data": "uji", "commit": {"commit": "abc", "ada_perubahan_belum_commit": False},
          "sumber_sha256": {"bars_devcalib.csv": "0" * 64}}


def bersihkan(root):
    for p in [Path(root), *Path(root).rglob("*")]:
        if p.exists() and not p.is_symlink():
            os.chmod(p, stat.S_IRWXU)
    shutil.rmtree(root, ignore_errors=True)


def buat_run(tmp):
    """Run sintetis sampai RM-25..27 dengan pelatih palsu, plus artefak tahap sebelumnya."""
    paths = jalur.ModelPaths(Path(tmp) / "tesis")
    tma.buat_run_sintetis(paths)
    ma.run_model_akhir(paths, tma.KUNCI, SUMBER, latih=tma.latih_palsu, skor=tma.skor_palsu,
                       prediksi=tma.prediksi_palsu)
    (paths.data / "pembanding_oof_dev.csv").write_text("event_id,session_date\n")
    (paths.output / "fitur_rekonsiliasi.json").write_text(json.dumps({"theta_b1": tma.KUNCI.theta}))
    (paths.output / "pembanding_rekonsiliasi.json").write_text("{}\n")
    return paths


class TestKunci2Gb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(bersihkan, self.tmp)
        self.paths = buat_run(self.tmp)

    def _segel(self, **kw):
        return kunci_2.run_kunci_2(self.paths, tma.KUNCI, kw.get("sumber", SUMBER), "tesis",
                                   CFG["label"], kw.get("kunci_dir", KUNCI_DIR))

    def test_segel_membekukan_komponen_dan_hanya_baca(self):
        res = self._segel()
        self.assertTrue(res["baru_disegel"])
        d = kunci_2.kunci_2_dir(self.paths)
        self.assertEqual({p.name for p in d.iterdir()},
                         {ma.MODEL_BERKAS, kunci_2.PARAM_NAME, kunci_2.CERT_NAME, kunci_2.MANIFEST_NAME})
        self.assertEqual(stat.S_IMODE((d / ma.MODEL_BERKAS).stat().st_mode), 0o444)
        recon = json.loads((self.paths.output / "model_akhir_rekonsiliasi.json").read_text())
        param = json.loads((d / kunci_2.PARAM_NAME).read_text())
        self.assertEqual(param["kalibrasi"]["tau"], recon["kalibrasi"]["tau"])
        self.assertEqual(param["aturan_keputusan"]["m_rev"], recon["aturan_keputusan"]["m_rev"])
        self.assertEqual(param["aturan_keputusan"]["delta_grid"], [0.0, 0.1, 0.2, 0.3])
        self.assertEqual(param["pembanding_akhir_dev"], recon["pembanding_dev"])
        self.assertEqual(param["kunci_1_label"], {"a": 2.0, "b": 1.0, "T": 8, "k": 0})
        self.assertEqual(param["model"]["model_sha256"], common.sha256_file(d / ma.MODEL_BERKAS))
        self.assertEqual(len(param["fitur"]["kolom_fitur"]), 21)
        m = res["manifest"]
        self.assertEqual(set(m["manifest_kunci_1_sha256"]), {protokol.MANIFEST_KUNCI_1})
        self.assertEqual(len(m["skrip_gb_sha256"]), len(kunci_2.SCRIPTS))
        self.assertEqual(set(m["artefak_tahap"]), set(kunci_2.ARTEFAK))
        self.assertIn("τ", (d / kunci_2.CERT_NAME).read_text())
        self.assertIn("BARU DISEGEL", kunci_2.ringkas(res))

    def test_segel_ulang_identik_dan_verifikasi(self):
        pertama = self._segel()
        kedua = self._segel()
        self.assertFalse(kedua["baru_disegel"])
        self.assertEqual(kedua["manifest"]["dikunci_pada"], pertama["manifest"]["dikunci_pada"])
        res = kunci_2.verifikasi_kunci_2(self.paths, tma.KUNCI, SUMBER, KUNCI_DIR)
        self.assertTrue(res["ok"])
        self.assertEqual(res["terpilih"], tma.CFG_ID)
        self.assertIn("OK", kunci_2.ringkas_verifikasi(res))

    def test_segel_ulang_sesudah_commit_lain_tetap_identik(self):
        """Commit git hanya ada di manifest; berkas beku tidak berubah bila HEAD berpindah."""
        pertama = self._segel()
        lain = {**SUMBER, "commit": {"commit": "def456", "ada_perubahan_belum_commit": False}}
        kedua = self._segel(sumber=lain)
        self.assertFalse(kedua["baru_disegel"])
        self.assertEqual(kedua["manifest"]["git"], SUMBER["commit"])      # manifest lama bertahan
        self.assertEqual(kedua["manifest"]["berkas_beku"], pertama["manifest"]["berkas_beku"])
        param = json.loads((kunci_2.kunci_2_dir(self.paths) / kunci_2.PARAM_NAME).read_text())
        self.assertNotIn("commit", param)
        self.assertTrue(kunci_2.verifikasi_kunci_2(self.paths, tma.KUNCI, lain, KUNCI_DIR)["ok"])

    def test_verifikasi_tanpa_segel_ditolak(self):
        with self.assertRaises(kunci_2.Kunci2Error):
            kunci_2.verifikasi_kunci_2(self.paths, tma.KUNCI, SUMBER, KUNCI_DIR)

    def test_berkas_beku_diubah_terdeteksi(self):
        self._segel()
        d = kunci_2.kunci_2_dir(self.paths)
        os.chmod(d, stat.S_IRWXU)
        os.chmod(d / kunci_2.PARAM_NAME, stat.S_IRWXU)
        (d / kunci_2.PARAM_NAME).write_text("{}")
        with self.assertRaises(kunci_2.Kunci2Error):
            kunci_2.verifikasi_kunci_2(self.paths, tma.KUNCI, SUMBER, KUNCI_DIR)

    def test_model_dilatih_ulang_tidak_menimpa_segel(self):
        self._segel()
        (self.paths.model / ma.MODEL_BERKAS).write_bytes(b"model lain")
        with self.assertRaises(kunci_2.Kunci2Error):          # model != model_sha256 rekonsiliasi
            self._segel()

    def test_masukan_berubah_sejak_model_akhir_ditolak(self):
        p = self.paths.data / "features_calib.csv"
        p.write_text(p.read_text() + "\n")
        with self.assertRaises(kunci_2.Kunci2Error) as cm:
            self._segel()
        self.assertIn("features_calib.csv", str(cm.exception))

    def test_data_pipeline_atau_kunci_1_berubah_sesudah_segel_ditolak(self):
        self._segel()
        lain = {**SUMBER, "sumber_sha256": {"bars_devcalib.csv": "1" * 64}}
        with self.assertRaises(kunci_2.Kunci2Error):
            kunci_2.verifikasi_kunci_2(self.paths, tma.KUNCI, lain, KUNCI_DIR)
        salinan = Path(self.tmp) / "kunci_1"
        shutil.copytree(KUNCI_DIR, salinan)
        m = salinan / protokol.MANIFEST_KUNCI_1
        m.write_text(m.read_text() + " ")
        with self.assertRaises(kunci_2.Kunci2Error) as cm:
            kunci_2.verifikasi_kunci_2(self.paths, tma.KUNCI, SUMBER, salinan)
        self.assertIn(protokol.MANIFEST_KUNCI_1, str(cm.exception))

    def test_parameter_model_berbeda_dari_kunci_1_ditolak(self):
        """Yang dibandingkan nilai parameternya: theta, parameter LightGBM, rentang τ."""
        p = self.paths.output / "fitur_rekonsiliasi.json"
        p.write_text(json.dumps({"theta_b1": 0.5}))
        with self.assertRaises(kunci_2.Kunci2Error) as cm:
            self._segel()
        self.assertIn("theta B1", str(cm.exception))
        p.write_text(json.dumps({"theta_b1": tma.KUNCI.theta}))
        rp = self.paths.output / "model_akhir_rekonsiliasi.json"
        recon = json.loads(rp.read_text())
        recon["params"]["learning_rate"] = 0.1
        rp.write_text(json.dumps(recon))
        with self.assertRaises(kunci_2.Kunci2Error) as cm:
            self._segel()
        self.assertIn("parameter LightGBM", str(cm.exception))

    def test_tanpa_model_akhir_ditolak(self):
        (self.paths.output / "model_akhir_rekonsiliasi.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self._segel()

    def test_artefak_tahap_hilang_ditolak(self):
        (self.paths.data / "pembanding_oof_dev.csv").unlink()
        with self.assertRaises(kunci_2.Kunci2Error):
            self._segel()

    def test_segel_adalah_segel_error_dan_tahap_cli_terdaftar(self):
        self.assertTrue(issubclass(kunci_2.Kunci2Error, segel.SegelError))
        self.assertIn("kunci-2", cli.TAHAP)
        self.assertIn("verifikasi-kunci-2", cli.TAHAP)
        self.assertIn(kunci_2.Kunci2Error, cli.GALAT)
        self.assertNotIn("kunci-2", cli.URUTAN)                # tidak ikut tahap `semua`


if __name__ == "__main__":
    unittest.main()
