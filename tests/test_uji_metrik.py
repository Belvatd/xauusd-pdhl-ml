"""Tes metrik evaluasi uji: bootstrap klaster, metrik peluang/klasifikasi, dan metrik strategi."""
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.evaluasi_uji import bootstrap, metrik_peluang as mp, metrik_strategi as ms  # noqa: E402
from model.gradient_boosting import model_akhir as gb_ma  # noqa: E402
from model.gradient_boosting import pembanding as gb_pb  # noqa: E402
from model.lstm import kalibrasi as lstm_kal  # noqa: E402
from pdhl_data.common import CLASSES  # noqa: E402

CLIP = 1e-15


def acak_peluang(n, seed=3):
    rnd = random.Random(seed)
    P, Y = [], []
    for _ in range(n):
        x = [rnd.random() + 0.05 for _ in CLASSES]
        s = sum(x)
        P.append([v / s for v in x])
        Y.append(rnd.choice(CLASSES))
    return P, Y


class TestBootstrap(unittest.TestCase):
    def test_week_start_senin(self):
        self.assertEqual(bootstrap.week_start("2025-01-02"), "2024-12-30")   # Kamis
        self.assertEqual(bootstrap.week_start("2025-01-06"), "2025-01-06")   # Senin
        self.assertEqual(bootstrap.week_start("2026-07-31"), "2026-07-27")   # Jumat

    def test_sidik_jari_pembangkit(self):
        """Skema tarikan terkunci (KETETAPAN_PENELITIAN.md §8): Random(seed).randrange(n_minggu), ulangan demi ulangan."""
        idx = bootstrap.indeks_bootstrap(82, 3, 20261117)
        rng = random.Random(20261117)
        harap = [[rng.randrange(82) for _ in range(82)] for _ in range(3)]
        self.assertEqual(idx, harap)
        self.assertEqual((len(idx), len(idx[0])), (3, 82))
        self.assertEqual(idx, bootstrap.indeks_bootstrap(82, 3, 20261117))
        self.assertNotEqual(idx, bootstrap.indeks_bootstrap(82, 3, 20261118))

    def test_kuantil_interpolasi_linear(self):
        self.assertAlmostEqual(bootstrap.kuantil([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertAlmostEqual(bootstrap.kuantil([1.0, 2.0, 3.0, 4.0], 0.025), 1.075)
        self.assertEqual(bootstrap.kuantil([7.0], 0.975), 7.0)
        with self.assertRaises(ValueError):
            bootstrap.kuantil([], 0.5)

    def test_selang_statistik_rasio_jumlah(self):
        """Statistik ulangan = Σ nilai / Σ event atas minggu terambil (bukan rerata rerata minggu)."""
        tanggal = ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-13"]   # minggu A: 3, B: 1
        seri = {"x": [1.0, 2.0, 3.0, 10.0]}
        indeks = [[0, 0], [1, 1], [0, 1]]
        out, n_minggu = bootstrap.selang(seri, tanggal, indeks, tingkat=0.95)
        self.assertEqual(n_minggu, 2)
        self.assertAlmostEqual(out["x"]["rerata"], 4.0)
        # ulangan: [A,A] = 12/6 = 2; [B,B] = 20/2 = 10; [A,B] = 16/4 = 4 -> terurut 2, 4, 10
        self.assertAlmostEqual(out["x"]["ik_bawah"], 2 + 0.05 * 2)
        self.assertAlmostEqual(out["x"]["ik_atas"], 4 + 0.95 * 6)
        self.assertEqual(out["x"]["prop_negatif"], 0.0)

    def test_selang_indeks_bersama_dan_validasi(self):
        tanggal = [f"2025-01-{d:02d}" for d in (6, 7, 13, 14, 20, 21)]
        a = [0.1, -0.2, 0.3, 0.0, -0.4, 0.2]
        indeks = bootstrap.indeks_bootstrap(3, 200, 7)
        out, _ = bootstrap.selang({"a": a, "min_a": [-x for x in a]}, tanggal, indeks,
                                  tingkat_lain=(0.975,))
        self.assertAlmostEqual(out["a"]["ik_bawah"], -out["min_a"]["ik_atas"])
        self.assertAlmostEqual(out["a"]["prop_negatif"], out["min_a"]["prop_positif"])
        lo, hi = out["a"]["ik_0.975"]
        self.assertLessEqual(lo, out["a"]["ik_bawah"])
        self.assertGreaterEqual(hi, out["a"]["ik_atas"])
        with self.assertRaises(ValueError):
            bootstrap.selang({"a": a}, tanggal, bootstrap.indeks_bootstrap(4, 5, 1))
        with self.assertRaises(ValueError):
            bootstrap.selang({"a": a[:-1]}, tanggal, indeks)


class TestMetrikPeluang(unittest.TestCase):
    def test_log_loss_clip_dan_normalisasi(self):
        self.assertAlmostEqual(mp.log_loss([0.2, 0.5, 0.3], "Continuation", CLIP), -math.log(0.5))
        self.assertAlmostEqual(mp.log_loss([0.0, 1.0, 0.0], "Reversal", CLIP),
                               -math.log(CLIP / (1 + 2 * CLIP)))
        with self.assertRaises(ValueError):
            mp.log_loss([0.2, 0.5, 0.3], "Lain", CLIP)

    def test_sama_dengan_implementasi_gb_dan_lstm(self):
        P, Y = acak_peluang(300)
        r = mp.ringkas(P, Y, CLIP, 10)
        ll_gb = sum(gb_pb.log_loss(p, y, CLIP) for p, y in zip(P, Y)) / len(P)
        self.assertAlmostEqual(r["log_loss"], ll_gb, delta=1e-12)
        self.assertAlmostEqual(r["brier"], gb_ma.brier(P, Y), delta=1e-12)
        ece_gb = gb_ma.ece(P, Y, 10)
        lstm = lstm_kal.evaluasi_probabilitas(P, Y, ["PDH"] * len(P), CLIP, n_bins=10)
        for k in CLASSES:
            self.assertAlmostEqual(r["ece"][k], ece_gb[k], delta=1e-12)
            self.assertAlmostEqual(r["ece"][k], lstm["ece_per_kelas"][k], delta=1e-12)
        self.assertAlmostEqual(r["log_loss"], lstm["log_loss"], delta=1e-12)
        self.assertAlmostEqual(r["brier"], lstm["brier"], delta=1e-12)

    def test_brier_hitung_tangan(self):
        P = [[1.0, 0.0, 0.0], [0.2, 0.5, 0.3]]
        Y = ["Reversal", "Netral"]
        self.assertAlmostEqual(mp.brier(P, Y), (0 + (0.04 + 0.25 + 0.49)) / 2)

    def test_argmax_seri_urutan_kunci_1(self):
        self.assertEqual(mp.argmax_kelas([0.4, 0.4, 0.2]), "Reversal")
        self.assertEqual(mp.argmax_kelas([0.2, 0.4, 0.4]), "Continuation")
        self.assertEqual(mp.argmax_kelas([0.1, 0.2, 0.7]), "Netral")

    def test_klasifikasi_hitung_tangan(self):
        P = [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.3, 0.6, 0.1]]
        Y = ["Reversal", "Continuation", "Continuation", "Continuation", "Netral"]
        k = mp.klasifikasi(P, Y)
        self.assertEqual(k["konfusi"]["Reversal"], {"Reversal": 1, "Continuation": 0, "Netral": 0})
        self.assertEqual(k["konfusi"]["Continuation"], {"Reversal": 1, "Continuation": 2, "Netral": 0})
        self.assertEqual(k["konfusi"]["Netral"], {"Reversal": 0, "Continuation": 1, "Netral": 0})
        rev, cont, net = (k["per_kelas"][c] for c in CLASSES)
        self.assertAlmostEqual(rev["precision"], 0.5)
        self.assertAlmostEqual(rev["recall"], 1.0)
        self.assertAlmostEqual(rev["f1"], 2 / 3)
        self.assertAlmostEqual(cont["precision"], 2 / 3)
        self.assertAlmostEqual(cont["recall"], 2 / 3)
        self.assertIsNone(net["precision"])              # tidak pernah diprediksi
        self.assertEqual(net["recall"], 0.0)
        self.assertEqual(net["f1"], 0.0)
        self.assertAlmostEqual(k["macro_f1"], (2 / 3 + 2 / 3 + 0) / 3)
        self.assertAlmostEqual(k["akurasi"], 3 / 5)
        self.assertAlmostEqual(net["prevalensi"], 0.2)

    def test_auc_roc(self):
        self.assertAlmostEqual(mp.auc_roc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 0.75)
        self.assertAlmostEqual(mp.auc_roc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(mp.auc_roc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5)   # skor konstan
        self.assertAlmostEqual(mp.auc_roc([0.5, 0.5, 0.2], [1, 0, 0]), 0.75)          # seri sebagian
        self.assertIsNone(mp.auc_roc([0.1, 0.2], [1, 1]))

    def test_auc_pr(self):
        # skor turun: pos, neg, pos -> AP = 1/2·1 + 1/2·(2/3)
        self.assertAlmostEqual(mp.auc_pr([0.9, 0.8, 0.7], [1, 0, 1]), 0.5 + 0.5 * 2 / 3)
        # skor konstan -> satu ambang, AP = prevalensi
        self.assertAlmostEqual(mp.auc_pr([0.5] * 4, [1, 0, 0, 0]), 0.25)
        self.assertAlmostEqual(mp.auc_pr([0.9, 0.1], [1, 0]), 1.0)
        self.assertIsNone(mp.auc_pr([0.1, 0.2], [0, 0]))

    def test_prediktor_konstan_b0(self):
        """B0 selalu menebak kelas yang sama: ROC-AUC 0,5 dan PR-AUC = prevalensi."""
        _, Y = acak_peluang(90, seed=5)
        P = [[0.22, 0.57, 0.21]] * len(Y)
        k = mp.klasifikasi(P, Y)
        for c in CLASSES:
            self.assertAlmostEqual(k["per_kelas"][c]["roc_auc"], 0.5)
            self.assertAlmostEqual(k["per_kelas"][c]["pr_auc"], k["per_kelas"][c]["prevalensi"])
        self.assertEqual(sum(k["konfusi"][c]["Continuation"] for c in CLASSES), len(Y))


class TestMetrikStrategi(unittest.TestCase):
    ROWS = [{"R_rev": 2.0, "R_cont": -1.0, "atr": 4.0},      # Reversal
            {"R_rev": -1.0, "R_cont": 0.5, "atr": 5.0},      # Continuation
            {"R_rev": 0.3, "R_cont": -0.15, "atr": 2.0}]     # Netral
    LABELS = ["Reversal", "Continuation", "Netral"]

    def test_biaya_per_aksi(self):
        self.assertAlmostEqual(ms.koef_biaya("Reversal", 4.0, 2.0, 1.0), 0.25)
        self.assertAlmostEqual(ms.koef_biaya("Continuation", 4.0, 2.0, 1.0), 0.125)
        self.assertEqual(ms.koef_biaya(ms.ABSTAIN, 4.0, 2.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            ms.koef_biaya("Reversal", 0.0, 2.0, 1.0)
        with self.assertRaises(ValueError):
            ms.koef_biaya("Beli", 4.0, 2.0, 1.0)

    def test_ringkas_dan_r_bersih(self):
        reks = ["Reversal", "Continuation", ms.ABSTAIN]
        R, c = ms.deret(reks, self.ROWS, 2.0, 1.0)
        self.assertEqual(R, [2.0, 0.5, 0.0])
        self.assertEqual(c, [0.25, 0.1, 0.0])
        r0 = ms.ringkas(reks, R, c, 0.0, self.LABELS)
        self.assertAlmostEqual(r0["r_per_event"], 2.5 / 3)
        self.assertAlmostEqual(r0["r_per_transaksi"], 1.25)
        self.assertAlmostEqual(r0["cakupan"], 2 / 3)
        self.assertEqual((r0["n_rev"], r0["n_cont"], r0["n_abstain"], r0["n_transaksi"]), (1, 1, 1, 2))
        self.assertEqual(r0["presisi_reversal"], 1.0)
        r1 = ms.ringkas(reks, R, c, 1.0, self.LABELS)
        self.assertAlmostEqual(r1["total_r"], 2.5 - 0.35)
        self.assertAlmostEqual(r1["r_per_event"], (2.5 - 0.35) / 3)

    def test_abstain_semua(self):
        reks = [ms.ABSTAIN] * 3
        R, c = ms.deret(reks, self.ROWS, 2.0, 1.0)
        r = ms.ringkas(reks, R, c, 0.5, self.LABELS)
        self.assertEqual(r["r_per_event"], 0.0)
        self.assertIsNone(r["r_per_transaksi"])
        self.assertIsNone(r["presisi_reversal"])
        self.assertEqual(ms.impas(R, c)["status"], "tanpa transaksi")

    def test_spread_impas(self):
        R, c = ms.deret(["Reversal"] * 3, self.ROWS, 2.0, 1.0)      # S0
        im = ms.impas(R, c)
        self.assertAlmostEqual(im["S_impas"], 1.3 / (0.25 + 0.2 + 0.5))
        # pada S*, rata-rata R bersih = 0
        self.assertAlmostEqual(sum(ms.bersih(R, c, im["S_impas"])), 0.0)
        rugi = ms.impas([-1.0, 0.5], [0.2, 0.1])
        self.assertIsNone(rugi["S_impas"])
        self.assertEqual(rugi["status"], "tidak impas")

    def test_spread_impas_selisih(self):
        R_a, c_a = [1.0, 0.0], [0.2, 0.0]
        R_b, c_b = [0.5, -0.5], [0.2, 0.2]
        s = ms.impas_selisih(R_a, c_a, R_b, c_b)                   # ΔR̄ = 0,5; Δc̄ = −0,1
        self.assertAlmostEqual(s["delta_R0"], 0.5)
        self.assertAlmostEqual(s["delta_c"], -0.1)
        self.assertIn("semua S", s["status"])
        t = ms.impas_selisih(R_b, c_b, R_a, c_a)                   # ΔR̄ = −0,5; Δc̄ = +0,1
        self.assertIn("tidak unggul", t["status"])
        u = ms.impas_selisih([1.0, 1.0], [0.4, 0.4], [0.0, 0.0], [0.0, 0.0])
        self.assertAlmostEqual(u["S_impas_selisih"], 2.5)
        self.assertIn("S < 2.5", u["status"])
        v = ms.impas_selisih([1.0], [0.3], [0.5], [0.3])
        self.assertIsNone(v["S_impas_selisih"])

    def test_drawdown(self):
        d = ms.drawdown([1.0, -0.5, -1.0, 2.0, -0.25])
        self.assertEqual(d["kurva"], [1.0, 0.5, -0.5, 1.5, 1.25])
        self.assertAlmostEqual(d["maks_drawdown"], 1.5)
        self.assertAlmostEqual(d["r_kumulatif_akhir"], 1.25)
        self.assertAlmostEqual(ms.drawdown([-1.0, -1.0])["maks_drawdown"], 2.0)   # dari titik awal 0
        self.assertEqual(ms.drawdown([])["maks_drawdown"], 0.0)

    def test_tafsir_tiga_arah(self):
        self.assertEqual(ms.tafsir(0.01, 0.2), ms.LEBIH_BAIK)
        self.assertEqual(ms.tafsir(-0.2, -0.01), ms.LEBIH_BURUK)
        self.assertEqual(ms.tafsir(-0.1, 0.1), ms.TIDAK_SIMPUL)
        self.assertEqual(ms.tafsir(0.0, 0.1), ms.TIDAK_SIMPUL)       # batas tepat 0 bukan "> 0"


if __name__ == "__main__":
    unittest.main()
