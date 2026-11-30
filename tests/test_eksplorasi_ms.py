"""Tes eksplorasi market structure: swing, konfirmasi, break dengan close, BOS/CHoCH, bar H4/D1,
cermin PDH/PDL, pemotongan, dan encoding."""
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.eksplorasi_ms import ablation, fitur, seleksi, struktur as S  # noqa: E402

JAM = [18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def deret(closes, rentang=0.4):
    """Bar sintetis: tiap bar open = close sebelumnya, high/low = maks/min ± rentang."""
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        sesi = f"2020-01-{1 + i // len(JAM):02d}"
        out.append({"bar_idx": i, "open": prev, "close": c, "high": max(prev, c) + rentang,
                    "low": min(prev, c) - rentang, "ny_hour": JAM[i % len(JAM)], "session_date": sesi})
        prev = c
    return out


def cermin(bars):
    return [{**b, "open": -b["open"], "close": -b["close"], "high": -b["low"], "low": -b["high"]}
            for b in bars]


def event(t, d, bars, eid="e"):
    return {"event_id": eid, "direction_d": str(d), "decision_bar_idx": str(t), "atr14_h1": "1.0",
            "entry_price": str(bars[t]["close"]), "is_valid": "true"}


def hlc(rows):
    """Bar eksplisit dari (high, low, close)."""
    return [{"bar_idx": i, "open": c, "high": h, "low": l, "close": c,
             "ny_hour": JAM[i % len(JAM)], "session_date": "2020-01-01"}
            for i, (h, l, c) in enumerate(rows)]


# puncak di bar 3 (high 10), lembah di bar 7 (low 1)
DASAR = [(5, 4, 4.5), (6, 5, 5.5), (7, 6, 6.5), (10, 7, 8), (8, 6, 7), (7, 5, 6), (6, 3, 4),
         (4, 1, 2), (5, 2, 4), (6, 3, 5), (7, 4, 6)]


class TestSwingBreak(unittest.TestCase):
    def test_swing_ketat_dan_konfirmasi(self):
        bars = hlc(DASAR)
        sh, sl = S.swing(bars)
        self.assertTrue(sh[3])
        self.assertTrue(sl[7])
        _, _, _, status = S.jalankan(bars)
        self.assertIsNone(status[5]["sebelum"]["aktif_h"])           # j + 2: belum terkonfirmasi
        self.assertEqual(status[6]["sebelum"]["aktif_h"], (3, 10))
        sama = hlc([(5, 4, 4), (6, 5, 5), (7, 6, 6), (10, 7, 8), (10, 6, 7), (7, 5, 6), (6, 3, 4)])
        self.assertFalse(S.swing(sama)[0][3])                         # high sama: bukan swing

    def test_break_dengan_close_bos_choch(self):
        bars = hlc(DASAR + [(9, 7, 8), (11, 8, 10.5), (10, 8, 9), (9, 6, 7), (8, 4, 5), (5, 0, 0.5)])
        _, _, brk, _ = S.jalankan(bars)
        self.assertEqual([(b["t"], b["arah"], b["jenis"]) for b in brk],
                         [(12, 1, "BOS"), (16, -1, "CHoCH")])          # close 10,5 > 10; close 0,5 < 1

    def test_wick_saja_bukan_break(self):
        bars = hlc(DASAR + [(12, 7, 9.5)])                            # wick 12 > 10, close 9,5
        _, _, brk, status = S.jalankan(bars)
        self.assertEqual(brk, [])
        self.assertEqual(status[11]["sebelum"]["aktif_h"], (3, 10))

    def test_jenis_break(self):
        random.seed(3)
        x, closes = 0.0, []
        for _ in range(600):
            x += random.gauss(0, 1)
            closes.append(x)
        _, _, brk, _ = S.jalankan(deret(closes))
        tren = 0
        for b in brk:
            self.assertEqual(b["jenis"], "BOS" if tren in (0, b["arah"]) else "CHoCH")
            tren = b["arah"]


class TestAgregat(unittest.TestCase):
    def test_h4_d1_selesai(self):
        bars = deret(list(range(30)))
        h4 = S.agregat(bars, "H4")
        self.assertEqual(h4[0]["siap"], 3)                            # 18–21: selesai di bar 21.00
        self.assertEqual([o["siap"] for o in h4][:6], [3, 7, 11, 15, 19, 22])
        d1 = S.agregat(bars, "D1")
        self.assertEqual(len(d1), 1)                                  # sesi kedua belum selesai
        self.assertEqual(d1[0]["siap"], 22)
        self.assertEqual(d1[0]["high"], max(b["high"] for b in bars[:23]))

    def test_jam_penutup_hilang(self):
        bars = deret(list(range(10)))
        del bars[3]                                                   # bar 21.00 hilang
        h4 = S.agregat(bars, "H4")
        self.assertEqual(h4[0]["siap"], 3)                            # selesai saat blok baru mulai

    def test_tren_hanya_bar_selesai(self):
        bars = deret([0] * 23 + list(range(1, 24)))
        besar, status = S.struktur_tf(bars, "D1")
        self.assertEqual(S.tren_tf(30, besar, status), status[0]["tren"])
        self.assertEqual(S.tren_tf(10, besar, status), 0)


class TestFitur(unittest.TestCase):
    def setUp(self):
        random.seed(7)
        x, self.closes = 100.0, []
        for _ in range(900):
            x += random.gauss(0, 1)
            self.closes.append(x)
        self.bars = deret(self.closes)

    def test_cermin_pdh_pdl(self):
        st, stc = fitur.Struktur(self.bars), fitur.Struktur(cermin(self.bars))
        for t in range(300, 900, 37):
            a = fitur.hitung_fitur(event(t, 1, self.bars), st)
            b = fitur.hitung_fitur(event(t, -1, cermin(self.bars)), stc)
            for k in a:
                if isinstance(a[k], float):
                    self.assertAlmostEqual(a[k], b[k], places=9)
                else:
                    self.assertEqual(a[k], b[k], k)

    def test_batas_dan_kategori(self):
        st = fitur.Struktur(self.bars)
        for t in range(300, 900, 11):
            r = fitur.hitung_fitur(event(t, 1, self.bars), st)
            self.assertIn(r["MS7_break_saat_sentuh"], fitur.KATEGORI_MS7)
            if r["MS4_bos_beruntun"] != "":
                self.assertLessEqual(abs(r["MS4_bos_beruntun"]), 5)
            self.assertIn(r["MS1_H4_arah_struktur"], (-1, 0, 1))
            for c in ("MS5_jarak_swing_terus", "MS6_jarak_swing_balik"):
                self.assertTrue(r[c] == "" or r[c] > 0)

    def test_pemotongan(self):
        ev = [event(t, 1 if t % 2 else -1, self.bars, f"e{t}") for t in range(200, 900, 23)]
        full = fitur.hitung_semua(ev, self.bars)
        hasil = fitur.uji_pemotongan(ev, self.bars, [400, 655, 899], full)
        self.assertTrue(all(h["mismatch"] == 0 for h in hasil))

    def test_entry_harus_close(self):
        e = event(500, 1, self.bars)
        e["entry_price"] = str(self.bars[500]["close"] + 1)
        with self.assertRaises(ValueError):
            fitur.hitung_fitur(e, fitur.Struktur(self.bars))


class TestEncode(unittest.TestCase):
    def test_kategori_dan_kosong(self):
        cols = ["MS1_D1_arah_struktur", "MS5_jarak_swing_terus", "MS7_break_saat_sentuh"]
        x = ablation.encode({"event_id": "e", "MS1_D1_arah_struktur": "-1", "MS5_jarak_swing_terus": "",
                             "MS7_break_saat_sentuh": "CHoCH"}, cols)
        self.assertEqual(x[0], -1.0)
        self.assertTrue(math.isnan(x[1]))
        self.assertEqual(x[2:], [0.0, 0.0, 1.0])
        self.assertEqual(len(ablation.kolom(cols)), len(x))
        with self.assertRaises(ValueError):
            ablation.encode({"event_id": "e", "MS1_D1_arah_struktur": ""}, cols[:1])

    def test_putusan(self):
        a = {"per_tahun": {y: 0.9 for y in ablation.TAHUN}, "ll_oof": 0.9}
        m = {"per_tahun": {y: (0.89 if i < 2 else 0.91) for i, y in enumerate(ablation.TAHUN)},
             "ll_oof": 0.902}
        p = ablation.putusan(a, m)
        self.assertEqual(p["n"], 2)
        self.assertFalse(p["membantu"])


class TestSeleksi(unittest.TestCase):
    def test_eliminasi_buang_derau_dan_berhenti(self):
        bobot = {"a": -0.03, "b": -0.02, "x": 0.004, "y": 0.001, "z": 0.0}   # x, y, z derau

        def skor(kolom):
            return 1.0 + sum(bobot[c] for c in kolom)
        terpilih, jejak = seleksi.eliminasi(skor, ["a", "x", "b", "y", "z"])
        self.assertEqual(terpilih, ["a", "b"])
        self.assertEqual([j["hapus"] for j in jejak[1:]], ["x", "y", "z"])   # z seri: tetap dibuang
        self.assertEqual(jejak[-1]["kandidat_berikut"]["hapus"], "b")

    def test_ik_selisih(self):
        tgl = [f"2024-01-{d:02d}" for d in range(1, 29)]
        m, lo, hi = seleksi.ik_selisih([1.0] * 28, [0.5] * 28, tgl, n=200)
        self.assertAlmostEqual(m, 0.5)
        self.assertAlmostEqual(lo, 0.5)
        self.assertAlmostEqual(hi, 0.5)


if __name__ == "__main__":
    unittest.main()
