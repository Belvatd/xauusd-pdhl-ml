"""Tes tahap `gambar` LSTM: kait `pantau` pelatihan dan subperintah CLI.

Tes yang membutuhkan PyTorch dilewati otomatis bila `torch` belum terpasang (CI).
"""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model.lstm import __main__ as cli  # noqa: E402
from model.lstm import arsitektur, fitur, kunci  # noqa: E402
from pdhl_data.config import load_config  # noqa: E402

ADA_TORCH = importlib.util.find_spec("torch") is not None
CFG = load_config(ROOT / "configs" / "tesis.json")
KUNCI = kunci.muat_kunci(CFG, ROOT / "configs" / "kunci_1")


class TestCli(unittest.TestCase):
    def test_gambar_ada_tetapi_tidak_termasuk_semua(self):
        self.assertIn("gambar", cli.TAHAP)
        self.assertNotIn("gambar", cli.URUTAN)


@unittest.skipUnless(ADA_TORCH, "PyTorch belum terpasang (pip install -e '.[lstm]')")
class TestPantau(unittest.TestCase):
    def _data(self):
        import numpy as np

        n_f = len(fitur.FEATURE_NAMES)
        rng = np.random.default_rng(11)
        X = rng.normal(size=(48, 10, n_f)).astype(np.float32)
        y = np.array([i % 3 for i in range(48)], dtype=np.int64)
        return X, y

    def test_pantau_tidak_mengubah_hasil_pelatihan(self):
        import torch

        X, y = self._data()
        teknis = {**KUNCI.lstm_teknis, "max_epochs": 6, "patience": 3, "batch_size": 16}
        tanpa = arsitektur.latih_satu_seed(X, y, hidden_size=8, teknis=teknis, seed=20261119)
        catatan = []
        dengan = arsitektur.latih_satu_seed(X, y, hidden_size=8, teknis=teknis, seed=20261119,
                                            pantau=catatan.append)

        self.assertEqual(tanpa["best_epoch"], dengan["best_epoch"])
        self.assertEqual(tanpa["best_es_loss"], dengan["best_es_loss"])
        s1, s2 = tanpa["model"].state_dict(), dengan["model"].state_dict()
        self.assertEqual(s1.keys(), s2.keys())
        for k in s1:
            self.assertTrue(torch.equal(s1[k], s2[k]), k)

        self.assertEqual([c["epoch"] for c in catatan], list(range(1, len(catatan) + 1)))
        self.assertIn(dengan["best_es_loss"], [c["es_loss"] for c in catatan])
        info = catatan[0]
        for kunci_info in ("model", "scaler", "X_in_tr", "y_in_tr", "X_in_es", "y_in_es",
                           "device"):
            self.assertIn(kunci_info, info)
        self.assertEqual(len(info["X_in_tr"]) + len(info["X_in_es"]), len(X))


if __name__ == "__main__":
    unittest.main()
