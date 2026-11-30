"""Tes pembukaan data uji per model pada run sintetis dengan pekerja palsu (tanpa lightgbm/torch)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import uji_sintetis  # noqa: E402
from test_uji_eksekusi import CFG, GIT, bersihkan  # noqa: E402
from model.evaluasi_uji import __main__ as utama  # noqa: E402
from model.evaluasi_uji import beku, buka_per_model as bpm, evaluasi_satu, gladi  # noqa: E402
from pdhl_data.pipeline import run_paths  # noqa: E402


class TestBukaPerModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(bersihkan, self.tmp)
        self.rp = run_paths(CFG, self.tmp)
        uji_sintetis.tulis_run(self.rp, CFG)
        self.jalur = beku.jalur_uji(CFG, self.tmp)
        segel_palsu = uji_sintetis.segel_palsu(Path(self.tmp) / "segel")
        manifest_gb = (utama.gb_k2.kunci_2_dir(utama.gb_jalur.model_paths(CFG, self.tmp))
                       / utama.gb_k2.MANIFEST_NAME)
        manifest_gb.parent.mkdir(parents=True)
        manifest_gb.write_text("{}")
        for p in (mock.patch.object(utama.protokol, "cek_segel", return_value=segel_palsu),
                  mock.patch.object(utama.gladi, "lolos", side_effect=gladi.tanpa_beda),
                  mock.patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def _args(self, **ubah):
        dasar = dict(config=ROOT / "configs" / "tesis.json", runs_dir=Path(self.tmp), kunci_dir=None,
                     reference=Path(self.tmp) / "tanpa_acuan.json", tanpa_acuan=True,
                     python_gb=None, python_lstm=None)
        return SimpleNamespace(**{**dasar, **ubah})

    def _gabungan(self):
        """Eksekusi tunggal gabungan (dua jalan) agar berkas beku dan evaluasi tersegel ada."""
        pk = dict(pekerja_gb=uji_sintetis.buat_pekerja("GB"),
                  pekerja_lstm=uji_sintetis.buat_pekerja("LSTM"), git=lambda: GIT)
        dasar = dict(tahap="jalankan", gladi=False, alasan_ulang=None)
        self.assertEqual(utama.jalankan(self._args(**dasar, buka_data_uji=False), **pk), 0)
        self.assertEqual(utama.jalankan(self._args(**dasar, buka_data_uji=True), **pk), 0)

    def _per_model(self, model, benih=""):
        self.assertEqual(bpm.jalankan(self._args(model=model), git=lambda: GIT,
                                      pekerja_model=uji_sintetis.buat_pekerja(model.upper(),
                                                                              benih=benih)), 0)
        folder = sorted((self.rp.root / bpm.FOLDER / model).iterdir())[-1]
        return folder, json.loads((folder / f"metrik_{model}.json").read_text())

    def _isi_eksekusi_uji(self):
        return {p.relative_to(self.jalur.root): p.read_bytes()
                for p in self.jalur.root.rglob("*") if p.is_file()}

    def test_sama_persis_dengan_eksekusi_gabungan(self):
        self._gabungan()
        sebelum = self._isi_eksekusi_uji()
        for model in ("gb", "lstm"):
            folder, metrik = self._per_model(model)
            for nama in (f"prediksi_uji_{model}.csv", "label_uji.csv", f"laporan_{model}.md"):
                self.assertTrue((folder / nama).exists(), nama)
            self.assertEqual({c["status"] for c in metrik["pencocokan"]}, {evaluasi_satu.COCOK},
                             metrik["pencocokan"])
            M = model.upper()
            self.assertEqual(set(metrik["hasil"]["rq1"]["model"]), {M})
            self.assertNotIn("gb_vs_lstm", metrik["hasil"])
            kepala = (folder / f"prediksi_uji_{model}.csv").read_text().splitlines()[0]
            lain = "lstm_" if model == "gb" else "gb_"
            self.assertNotIn(lain, kepala)
            self.assertIn(f"{model}_p_rev", kepala)
        # folder eksekusi tunggal (beku, evaluasi, log asli) tidak tersentuh
        self.assertEqual(self._isi_eksekusi_uji(), sebelum)

    def test_boleh_berulang_dan_tercatat_di_log_sendiri(self):
        self._per_model("gb")
        self._per_model("gb")
        self._per_model("lstm")
        self.assertEqual(len(list((self.rp.root / bpm.FOLDER / "gb").iterdir())), 2)
        log = [json.loads(b) for b in
               (self.rp.root / bpm.FOLDER / bpm.LOG).read_text().splitlines()]
        self.assertEqual([b["peristiwa"] for b in log], ["mulai", "selesai"] * 3)
        self.assertFalse(self.jalur.root.exists())           # eksekusi tunggal tidak dibuat

    def test_tanpa_acuan_tersegel(self):
        _, metrik = self._per_model("lstm")
        self.assertEqual({c["status"] for c in metrik["pencocokan"]}, {evaluasi_satu.TIDAK_ADA})

    def test_prediksi_berbeda_dilaporkan_beda(self):
        self._gabungan()
        _, metrik = self._per_model("gb", benih="lain")
        status = {c["cek"]: c["status"] for c in metrik["pencocokan"]}
        self.assertEqual(status["prediksi vs beku"], evaluasi_satu.BEDA)
        self.assertEqual(status["RQ1 GB"], evaluasi_satu.BEDA)
        self.assertEqual(status["RQ1 pembanding B0/B1"], evaluasi_satu.COCOK)

    def test_galat_pekerja_tercatat(self):
        gagal = uji_sintetis.buat_pekerja("GB", gagal_bila=lambda m: True)
        with self.assertRaises(RuntimeError):
            bpm.jalankan(self._args(model="gb"), git=lambda: GIT, pekerja_model=gagal)
        log = [json.loads(b) for b in
               (self.rp.root / bpm.FOLDER / bpm.LOG).read_text().splitlines()]
        self.assertEqual([b["peristiwa"] for b in log], ["mulai", "gagal"])


class TestJalurBeda(unittest.TestCase):
    def test_jalur_pertama_yang_berbeda(self):
        f = evaluasi_satu._jalur_beda
        self.assertIsNone(f({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2}]}))
        self.assertEqual(f({"a": [1, {"b": 2}]}, {"a": [1, {"b": 3}]}), "/a[1]/b (2 vs 3)")
        self.assertIn("hanya di satu sisi", f({"a": 1}, {"b": 1}))
        self.assertIn("panjang", f([1], [1, 2]))


if __name__ == "__main__":
    unittest.main()
