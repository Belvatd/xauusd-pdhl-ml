"""Tes penyaring calon fitur arah dengan data sintetis."""
import csv
import datetime as dt
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import penyaring_fitur as P  # noqa: E402


def tulis(path, rows, kolom):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, kolom)
        w.writeheader()
        w.writerows(rows)


class TestStatistik(unittest.TestCase):
    def test_auc_sama_dengan_hitung_pasangan(self):
        rng = random.Random(1)
        x = [round(rng.random(), 1) for _ in range(200)]          # banyak nilai seri
        y = [rng.random() < .3 for _ in range(200)]
        pos = [a for a, b in zip(x, y) if b]
        neg = [a for a, b in zip(x, y) if not b]
        brute = sum(1 if a > b else .5 if a == b else 0 for a in pos for b in neg) / (len(pos) * len(neg))
        self.assertAlmostEqual(P.auc(x, y), brute, places=12)
        self.assertIsNone(P.auc([1, 2], [True, True]))

    def test_wilson_dan_kuintil(self):
        lo, hi = P.wilson(30, 100)
        self.assertLess(lo, .3)
        self.assertGreater(hi, .3)
        x = list(range(500))
        y = [i >= 250 for i in x]
        k = P.kuintil(x, y)
        self.assertEqual(len(k), 5)
        self.assertEqual(sum(q["n"] for q in k), 500)
        self.assertEqual(k[0]["porsi"], 0.0)
        self.assertEqual(k[-1]["porsi"], 1.0)
        xb = [i % 4 == 0 for i in range(400)]                       # biner: 25% bernilai 1
        yb = [(i % 4 == 0) or (i % 7 == 0) for i in range(400)]
        kb = P.kuintil([float(v) for v in xb], yb)
        self.assertEqual([q["label"] for q in kb], ["=0", "=1"])
        self.assertEqual(kb[1]["porsi"], 1.0)
        self.assertGreater(kb[1]["porsi"] - kb[0]["porsi"], .5)


class TestPenyaring(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.tmp = tempfile.TemporaryDirectory()
        runs = Path(self.tmp.name) / "runs"
        lab, fa, kand = [], [], []
        hari = dt.date(2016, 1, 4)
        for i in range(1800):
            d = (hari + dt.timedelta(days=int(i * 2920 / 1800))).isoformat()
            u = rng.random()
            label = "Reversal" if u < .25 else "Netral" if u < .45 else "Continuation"
            eid = f"{d}_{i}"
            lab.append({"event_id": eid, "session_date": d, "label": label})
            f07 = rng.gauss(0, 1) + (1.0 if label == "Reversal" else 0.0)
            fa.append({"event_id": eid, **{c: rng.gauss(0, 1) for c in P.BLOK_A_NUMERIK},
                       "f07_momentum_pendekatan": f07})
            kand.append({"event_id": eid, "kuat": rng.gauss(0, 1) + (0.8 if label == "Reversal" else 0),
                         "acak": rng.gauss(0, 1), "duplikat": f07,
                         "kosong_sebagian": "" if i % 3 == 0 else rng.gauss(0, 1)})
        kand.append({"event_id": "2025-01-02_X", "kuat": 9, "acak": 9, "duplikat": 9,
                     "kosong_sebagian": 9})                      # bukan event dev: diabaikan
        tulis(runs / P.LABEL, lab, ["event_id", "session_date", "label"])
        tulis(runs / P.FITUR_A, fa, ["event_id"] + P.BLOK_A_NUMERIK)
        self.kandidat = Path(self.tmp.name) / "calon.csv"
        tulis(self.kandidat, kand, ["event_id", "kuat", "acak", "duplikat", "kosong_sebagian"])
        self.runs = runs

    def tearDown(self):
        self.tmp.cleanup()

    def nilai(self, c):
        label, blok_a, calon, _ = P.muat(self.runs, self.kandidat, [c])
        self.assertNotIn("2025-01-02_X", calon)
        return P.nilai_satu(c, label, blok_a, calon)

    def test_fitur_kuat_lolos(self):
        h = self.nilai("kuat")
        self.assertGreater(h["auc_arah"], .6)
        self.assertTrue(h["layak_ablation"], h["lolos"])

    def test_fitur_acak_tidak_lolos(self):
        h = self.nilai("acak")
        self.assertFalse(h["lolos"]["memisahkan"])
        self.assertFalse(h["layak_ablation"])

    def test_duplikat_ditolak(self):
        h = self.nilai("duplikat")
        self.assertTrue(h["lolos"]["memisahkan"])
        self.assertFalse(h["lolos"]["bukan_duplikat"])
        self.assertEqual(h["korelasi_tertinggi"][0], "f07_momentum_pendekatan")

    def test_null_maks(self):
        label, _, calon, _ = P.muat(self.runs, self.kandidat, ["kuat", "acak", "kosong_sebagian"])
        n = P.null_maks(label, calon, ["kuat", "acak", "kosong_sebagian"], 100)
        self.assertLess(n["p"]["kuat"], .05)
        self.assertGreater(n["p"]["acak"], .05)
        self.assertGreater(n["p"]["kosong_sebagian"], .05)

    def test_nilai_kosong_dan_cli(self):
        h = self.nilai("kosong_sebagian")
        self.assertAlmostEqual(h["terisi"], 2 / 3, places=2)
        keluar = Path(self.tmp.name) / "hasil"
        P.main(["--kandidat", str(self.kandidat), "--kolom", "kuat", "acak", "--runs", str(self.runs),
                "--keluar", str(keluar), "--tanpa-gambar", "--null", "50"])
        teks = (keluar / "laporan_saring.md").read_text(encoding="utf-8")
        self.assertIn("| kuat |", teks)
        self.assertIn("| acak |", teks)
        self.assertIn("p banyak-uji", teks)

    def test_beberapa_kandidat_dan_label_run_lain(self):
        rows = list(csv.DictReader(open(self.kandidat, encoding="utf-8")))
        k1, k2 = Path(self.tmp.name) / "k1.csv", Path(self.tmp.name) / "k2.csv"
        tulis(k1, [{"event_id": r["event_id"], "kuat": r["kuat"]} for r in rows], ["event_id", "kuat"])
        tulis(k2, [{"event_id": r["event_id"], "acak": r["acak"]} for r in rows], ["event_id", "acak"])
        _, _, gab, kol = P.muat(self.runs, [k1, k2], None)
        _, _, asli, _ = P.muat(self.runs, self.kandidat, ["kuat", "acak"])
        self.assertEqual(kol, ["kuat", "acak"])
        self.assertEqual(gab, asli)
        with self.assertRaises(SystemExit):
            P.muat(self.runs, [k1, k1], None)                    # kolom ganda ditolak
        # label dari run lain: subset event, label berbeda; blok A tetap dari --runs
        lain = Path(self.tmp.name) / "runs_lain"
        lab = list(csv.DictReader(open(self.runs / P.LABEL, encoding="utf-8")))[::2]
        for r in lab:
            r.update(a="2.0", b="1.0", T="12")
        tulis(lain / P.LABEL, lab, ["event_id", "session_date", "label", "a", "b", "T"])
        label, blok_a, calon, _ = P.muat(self.runs, [k1, k2], None, lain)
        self.assertEqual(set(calon), {r["event_id"] for r in lab})
        self.assertEqual(len(blok_a), 1800)
        self.assertEqual(P.nama_label(lain), "2/1/12")
        keluar = Path(self.tmp.name) / "hasil_lain"
        P.main(["--kandidat", str(k1), str(k2), "--runs", str(self.runs), "--runs-label", str(lain),
                "--keluar", str(keluar), "--tanpa-gambar"])
        self.assertIn("Label 2/1/12", (keluar / "laporan_saring.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
