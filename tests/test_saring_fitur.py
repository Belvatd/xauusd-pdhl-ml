"""Tes penyaring fitur model A: aturan bacaan, AUC, permutasi, buang satu fitur, patokan acak,
kandidat. Memakai pelatih palsu (tanpa LightGBM)."""
import datetime as dt
import math
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.model_a_gb import saring_fitur as sf  # noqa: E402
from pdhl_data import common  # noqa: E402
from pdhl_data.common import CLASSES  # noqa: E402

COLS = ["kuat", "lemah", "f04_sesi"]
TAHUN = (2021, 2022, 2023)
PAR = {"cfg": {"id": "palsu"}, "teknis": {}, "clip": 1e-15, "tau": 1.0,
       "m": {"m_rev": 0.5, "m_cont": -0.25}, "a": 2.0, "b": 1.0, "delta": 0.1}


def latih_tunggul(X, y, cfg, teknis):
    """Pelatih palsu: pilih satu kolom yang tandanya paling memisahkan kelas (log loss latih
    terkecil), lalu simpan frekuensi kelas (Laplace) per sisi."""
    terbaik = None
    for j in range(len(X[0])):
        sisi = {s: Counter() for s in (False, True)}
        for x, k in zip(X, y):
            sisi[x[j] > 0][k] += 1
        p = {s: [(c[k] + 1) / (sum(c.values()) + 3) for k in range(3)] for s, c in sisi.items()}
        ll = -sum(math.log(p[x[j] > 0][k]) for x, k in zip(X, y))
        if terbaik is None or ll < terbaik[0] - 1e-9:
            terbaik = (ll, j, p)
    return terbaik[1:]


def prediksi_tunggul(model, X):
    j, p = model
    return [p[x[j] > 0] for x in X]


def data_sintetis(n_per_tahun=60, seed=7):
    """Event mingguan 2019-2023. `kuat` menentukan Reversal/Continuation; `lemah` acak."""
    rng = random.Random(seed)
    rows = []
    for th in range(2019, 2024):
        for i in range(n_per_tahun):
            tgl = (dt.date(th, 1, 7) + dt.timedelta(days=6 * i)).isoformat()
            kuat, lemah = rng.gauss(0, 1), rng.gauss(0, 1)
            u = rng.random()
            label = "Netral" if u < 0.1 else ("Reversal" if (kuat > 0) == (u < 0.9) else "Continuation")
            rows.append({"event_id": f"{tgl}_PDH", "session_date": tgl, "label": label,
                         "label_end_session_date": tgl,
                         "R_rev": {"Reversal": 2.0, "Continuation": -1.0, "Netral": 0.3}[label],
                         "R_cont": {"Reversal": -1.0, "Continuation": 0.5, "Netral": -0.1}[label],
                         "fitur": {"event_id": f"{tgl}_PDH", "kuat": repr(kuat), "lemah": repr(lemah),
                                   "f04_sesi": rng.choice(sf.KATEGORI["f04_sesi"])}})
    return rows


class TestPutusan(unittest.TestCase):
    def test_tiga_putusan_dan_batas_lipatan(self):
        naik4 = {2019: .01, 2020: .01, 2021: .01, 2022: .01, 2023: -.01}
        naik3 = {**naik4, 2022: -.01}
        self.assertEqual(sf.putusan(naik4, 0.001, 0.02), sf.BERDAMPAK)
        self.assertEqual(sf.putusan(naik3, 0.001, 0.02), sf.TIDAK_TERDETEKSI)      # 3/5 lipatan
        self.assertEqual(sf.putusan(naik4, -0.001, 0.02), sf.TIDAK_TERDETEKSI)     # IK memuat 0
        turun4 = {y: -v for y, v in naik4.items()}
        self.assertEqual(sf.putusan(turun4, -0.02, -0.001), sf.MERUGIKAN)
        self.assertEqual(sf.putusan(turun4, -0.02, 0.001), sf.TIDAK_TERDETEKSI)


class TestAuc(unittest.TestCase):
    def test_nilai_dasar_dan_seri(self):
        self.assertEqual(sf.auc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]), 1.0)
        self.assertEqual(sf.auc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]), 0.0)
        self.assertEqual(sf.auc([0.5, 0.5, 0.5], [True, False, True]), 0.5)
        self.assertIsNone(sf.auc([0.1, 0.2], [True, True]))

    def test_bobot_setara_pengulangan(self):
        s, y = [0.1, 0.4, 0.4, 0.7, 0.9], [False, True, False, False, True]
        w = [2, 1, 3, 0, 1]
        ulang_s = [v for v, k in zip(s, w) for _ in range(k)]
        ulang_y = [v for v, k in zip(y, w) for _ in range(k)]
        self.assertAlmostEqual(sf.auc(s, y, w), sf.auc(ulang_s, ulang_y), places=12)


class TestKolomDanPermutasi(unittest.TestCase):
    def test_kategori_satu_kelompok(self):
        g = sf.grup_kolom(COLS)
        self.assertEqual(g["kuat"], [0])
        self.assertEqual(len(g["f04_sesi"]), len(sf.KATEGORI["f04_sesi"]))
        self.assertEqual(sorted(i for v in g.values() for i in v), list(range(2 + len(g["f04_sesi"]))))

    def test_acak_hanya_di_dalam_tahun_dan_hanya_kolom_itu(self):
        X = [[float(i), float(100 + i), float(-i)] for i in range(12)]
        tahun = [2021] * 6 + [2022] * 6
        Xp = sf.acak_dalam_tahun(X, [1], tahun, random.Random(1))
        self.assertEqual([x[0] for x in Xp], [x[0] for x in X])
        self.assertEqual([x[2] for x in Xp], [x[2] for x in X])
        self.assertNotEqual([x[1] for x in Xp], [x[1] for x in X])
        self.assertEqual(sorted(x[1] for x in Xp[:6]), sorted(x[1] for x in X[:6]))
        self.assertEqual(sorted(x[1] for x in Xp[6:]), sorted(x[1] for x in X[6:]))
        self.assertEqual(X[0], [0.0, 100.0, 0.0])                                   # masukan utuh


class TestKeputusan(unittest.TestCase):
    def test_kalibrasi_tau_satu_tidak_mengubah_peluang(self):
        p = [0.2, 0.7, 0.1]
        for a, b in zip(sf.kalibrasi(p, 1.0, 1e-15), p):
            self.assertAlmostEqual(a, b, places=12)
        self.assertGreater(sf.kalibrasi(p, 2.0, 1e-15)[2], p[2])                    # τ > 1 meratakan

    def test_aksi(self):
        self.assertEqual(sf.aksi([0.9, 0.05, 0.05], PAR), "Reversal")
        self.assertEqual(sf.aksi([0.05, 0.9, 0.05], PAR), "Continuation")
        self.assertEqual(sf.aksi([0.3, 0.6, 0.1], PAR), "Abstain")


class TestAnalisis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data_sintetis()
        cls.hasil = sf.analisis(cls.rows, COLS, PAR, TAHUN, n_boot=200, ulang=5, n_acak=4,
                                latih=latih_tunggul, prediksi=prediksi_tunggul)

    def test_dasar(self):
        d = self.hasil["dasar"]
        self.assertEqual(d["n"], 180)
        self.assertGreater(d["auc_arah"], 0.8)
        self.assertEqual(set(d["per_tahun"]), set(TAHUN))

    def test_fitur_kuat_berdampak_dan_lemah_tidak_terdeteksi(self):
        b = self.hasil["buang"]
        self.assertEqual(set(b), set(COLS))
        self.assertEqual(b["kuat"]["putusan"], sf.BERDAMPAK)
        self.assertGreater(b["kuat"]["ll"]["rerata"], 0.1)
        self.assertEqual(b["kuat"]["n_lipatan_positif"], 3)
        self.assertLess(b["kuat"]["auc_arah"]["selisih"], -0.2)                     # AUC turun bila dibuang
        self.assertGreater(b["kuat"]["keputusan"]["porsi_berubah"], 0.3)
        self.assertEqual(b["lemah"]["putusan"], sf.TIDAK_TERDETEKSI)
        self.assertEqual(b["lemah"]["ll"]["rerata"], 0.0)                           # tunggul tak memakainya
        self.assertEqual(b["lemah"]["keputusan"]["porsi_berubah"], 0.0)
        self.assertEqual(b["f04_sesi"]["putusan"], sf.TIDAK_TERDETEKSI)

    def test_permutasi(self):
        p = self.hasil["permutasi"]
        self.assertGreater(p["kuat"]["ll"]["rerata"], 0.1)
        self.assertGreater(p["kuat"]["ll"]["ik_bawah"], 0)
        self.assertEqual(p["lemah"]["ll"]["rerata"], 0.0)
        self.assertEqual(p["lemah"]["porsi_berubah"], 0.0)

    def test_patokan_acak(self):
        a = self.hasil["acak"]
        self.assertEqual(len(a["ll"]), 4)
        self.assertTrue(all(abs(v) < 0.05 for v in a["ll"]))
        self.assertLessEqual(a["rentang_ll"][0], a["rentang_ll"][1])
        self.assertFalse(self.hasil["buang"]["kuat"]["dalam_rentang_acak"])
        self.assertTrue(self.hasil["buang"]["lemah"]["dalam_rentang_acak"])

    def test_deterministik(self):
        lagi = sf.analisis(self.rows, COLS, PAR, TAHUN, n_boot=200, ulang=5, n_acak=4,
                           latih=latih_tunggul, prediksi=prediksi_tunggul)
        self.assertEqual(lagi["buang"], self.hasil["buang"])
        self.assertEqual(lagi["permutasi"], self.hasil["permutasi"])
        self.assertEqual(lagi["acak"], self.hasil["acak"])

    def test_kandidat_berguna_dan_tidak(self):
        # tanpa `kuat` di himpunan dasar: menambahkannya kembali sebagai calon harus membantu
        rng = random.Random(3)
        kand = {r["event_id"]: {"salinan_kuat": float(r["fitur"]["kuat"]), "derau": rng.gauss(0, 1)}
                for r in self.rows}
        h = sf.analisis(self.rows, ["lemah", "f04_sesi"], PAR, TAHUN, n_boot=200, ulang=2, n_acak=2,
                        kandidat=kand, latih=latih_tunggul, prediksi=prediksi_tunggul)
        self.assertEqual(h["kandidat"]["salinan_kuat"]["putusan"], sf.BERDAMPAK)
        self.assertGreater(h["kandidat"]["salinan_kuat"]["ll"]["rerata"], 0.1)
        self.assertEqual(h["kandidat"]["derau"]["putusan"], sf.TIDAK_TERDETEKSI)

    def test_laporan(self):
        teks = sf.laporan({"oof": self.hasil, "cek_2024": None, "korelasi": [("kuat", "lemah", 0.61)],
                           "meta": {"konfigurasi": "palsu", "n_boot": 200, "ulang": 5, "n_acak": 4}})
        for kata in ("EKSPLORATIF", "kuat", "lemah", "f04_sesi", sf.BERDAMPAK, sf.TIDAK_TERDETEKSI,
                     "Patokan fitur acak", "+0.61"):
            self.assertIn(kata, teks)


class TestMasukan(unittest.TestCase):
    def test_tolak_data_uji(self):
        rows = data_sintetis(5)
        rows[0] = {**rows[0], "session_date": "2025-03-03"}
        with self.assertRaises(common.TestDataLeak):
            sf.analisis(rows, COLS, PAR, TAHUN, n_boot=10, ulang=1, n_acak=1,
                        latih=latih_tunggul, prediksi=prediksi_tunggul)

    def test_kandidat_event_tidak_cocok_ditolak(self):
        ids = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "calon.csv"
            p.write_text("event_id,x1,x2\na,1.0,\nb,2.0,0.5\nc,3.0,1\n")
            k = sf.baca_kandidat(p, ids)
            self.assertEqual(k["b"], {"x1": 2.0, "x2": 0.5})
            self.assertTrue(math.isnan(k["a"]["x2"]))                               # kosong = NaN
            p.write_text("event_id,x1\na,1.0\nb,2.0\n")
            with self.assertRaises(ValueError):
                sf.baca_kandidat(p, ids)
            p.write_text("event_id,x1\na,1.0\nb,2.0\nc,abc\n")
            with self.assertRaises(ValueError):
                sf.baca_kandidat(p, ids)

    def test_korelasi_tinggi(self):
        rows = [{"fitur": {"p": str(i), "q": str(2 * i + 1), "r": str((i * 7) % 5)}} for i in range(20)]
        k = sf.korelasi_tinggi(rows, ["p", "q", "r"], 0.5)
        self.assertEqual([(a, b) for a, b, _ in k], [("p", "q")])
        self.assertAlmostEqual(k[0][2], 1.0)

    def test_kelas_berurutan(self):
        self.assertEqual(CLASSES, ("Reversal", "Continuation", "Netral"))


if __name__ == "__main__":
    unittest.main()
