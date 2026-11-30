"""Tes calon fitur arah baru: grup AB (angka bulat)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.fitur_arah_baru import ab  # noqa: E402

S = ab.SKALA


def ev(level, d, entry, atr=2.0):
    return {"event_id": "e", "level_price": str(level), "direction_d": str(d), "atr14_h1": str(atr),
            "entry_price": str(entry)}


class TestAB(unittest.TestCase):
    def test_kelipatan_terus_dan_balik(self):
        self.assertEqual(ab.bulat_terus(1234 * S, 1, 50), 1250 * S)
        self.assertEqual(ab.bulat_terus(1250 * S, 1, 50), 1300 * S)          # ketat
        self.assertEqual(ab.bulat_terus(1234 * S, -1, 50), 1200 * S)
        self.assertEqual(ab.bulat_terus(1200 * S, -1, 50), 1150 * S)         # ketat
        self.assertEqual(ab.bulat_balik(1234 * S, 1, 50), 1200 * S)
        self.assertEqual(ab.bulat_balik(1250 * S, 1, 50), 1250 * S)          # boleh sama
        self.assertEqual(ab.bulat_balik(1234 * S, -1, 50), 1250 * S)
        self.assertEqual(ab.bulat_terus(int(1999.999 * S), 1, 100), 2000 * S)

    def test_nilai_pdh(self):
        r = ab.hitung(ev(1246.5, 1, 1247.0), {"open": 1244.0, "close": 1247.0})
        self.assertAlmostEqual(r["AB1_jarak_b50_terus"], 3.5 / 2)
        self.assertAlmostEqual(r["AB2_jarak_b50_balik"], 46.5 / 2)
        self.assertAlmostEqual(r["AB3_jarak_b100_terus"], 53.5 / 2)
        self.assertAlmostEqual(r["AB4_jarak_b10_terus"], 3.5 / 2)
        self.assertEqual(r["AB5_lewat_bulat_sentuh"], 0)                      # 1244 -> 1247
        self.assertAlmostEqual(r["AB6_posisi_kisi10"], 0.65)

    def test_lewat_bulat(self):
        self.assertEqual(ab.lewat(1248 * S, 1251 * S, 1), 1)
        self.assertEqual(ab.lewat(1248 * S, 1250 * S, 1), 1)                 # tepat di 1250
        self.assertEqual(ab.lewat(1250 * S, 1253 * S, 1), 0)                 # sudah di 1250 saat buka
        self.assertEqual(ab.lewat(1252 * S, 1249 * S, -1), 1)
        self.assertEqual(ab.lewat(1252 * S, 1250 * S, -1), 1)
        self.assertEqual(ab.lewat(1250 * S, 1247 * S, -1), 0)
        self.assertEqual(ab.lewat(1252 * S, 1249 * S, 1), 0)                 # arah lawan

    def test_cermin_pdh_pdl(self):
        for level, o, c in ((1246.5, 1244.0, 1251.2), (1300.0, 1297.3, 1302.0), (1199.99, 1195, 1201)):
            a = ab.hitung(ev(level, 1, c), {"open": o, "close": c})
            b = ab.hitung(ev(-level, -1, -c), {"open": -o, "close": -c})
            for k in ab.KOLOM:
                self.assertAlmostEqual(a[k], b[k], places=9, msg=k)

    def test_entry_harus_close(self):
        with self.assertRaises(ValueError):
            ab.hitung(ev(1246.5, 1, 1250.0), {"open": 1244.0, "close": 1247.0})


if __name__ == "__main__":
    unittest.main()
