"""Tes eksplorasi FVG: deteksi SIBI/BISI, fresh/tertutup, fitur F1-F6, cermin PDH/PDL,
uji pemotongan, encoding, dan aturan ablation."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gb_sintetis import M, make_bars, mirror_bars, mirror_event  # noqa: E402
from model.eksplorasi_fvg import ablation, fitur, fvg  # noqa: E402
from model.eksplorasi_fvg.spesifikasi import BLOK_A, BLOK_F, FITUR, HIMPUNAN  # noqa: E402
from model.gradient_boosting.fitur import LookAheadError, PointInTime  # noqa: E402

THETA = 2 / 3


def bar(h, l, o=None, c=None, jam=1.0, atr=1.0):
    o = (h + l) / 2 if o is None else o
    c = (h + l) / 2 if c is None else c
    return {"high": h, "low": l, "open": o, "close": c, "hours_since_prev": jam, "atr14_h1": atr}


def view(bars):
    return PointInTime(bars, len(bars) - 1)


class TestDeteksi(unittest.TestCase):
    def test_bisi_sibi_dan_ukuran_minimum(self):
        self.assertEqual(fvg.deteksi(10, 9, 12, 10.5, atr=1.0), (1, 10, 10.5))       # BISI
        self.assertEqual(fvg.deteksi(12, 11, 10.5, 9, atr=1.0), (-1, 10.5, 11))      # SIBI
        self.assertIsNone(fvg.deteksi(10, 9, 12, 10.1, atr=1.0))                     # celah 0,1 < 0,2
        self.assertIsNone(fvg.deteksi(10, 9, 11, 9.5, atr=1.0))                      # tidak ada celah

    def test_akhir_pekan_dibuang(self):
        bars = [bar(10, 9), bar(11, 9.5), bar(12, 10.5)]
        self.assertEqual(len(fvg.zona_h1(view(bars), 0, 2)), 1)
        bars[2] = bar(12, 10.5, jam=49.0)
        self.assertEqual(fvg.zona_h1(view(bars), 0, 2), [])

    def test_masuk_dan_tertutup(self):
        z = fvg.Zona(2, 2, -1, 105.0, 108.0)                                        # SIBI di atas
        bars = [bar(104, 100), bar(105.5, 101), bar(108.5, 102)]
        v = view(bars)
        self.assertFalse(fvg.masuk(v, z, 0, 0))
        self.assertTrue(fvg.masuk(v, z, 1, 1))
        self.assertFalse(fvg.tertutup(v, z, 1, 1))
        self.assertTrue(fvg.tertutup(v, z, 2, 2))

    def test_point_in_time(self):
        bars = [bar(10, 9), bar(11, 9.5), bar(12, 10.5), bar(13, 12)]
        with self.assertRaises(LookAheadError):
            fvg.zona_h1(PointInTime(bars, 2), 0, 3)


def _sibi_di_atas_pdh():
    """SIBI [105, 108] terbentuk di bar 2; harga di bawah 105 sampai candle sentuhan (bar 5)."""
    return [bar(110, 108), bar(109, 104), bar(105, 103), bar(104, 102), bar(104.5, 102.5)]


class TestFiturF(unittest.TestCase):
    def test_f3_f4_kedalaman_dan_posisi(self):
        bars = _sibi_di_atas_pdh() + [bar(106.5, 103, o=103.5, c=104)]
        f3, f4 = fitur.fitur_isi(view(bars), 5, 1, 104.6)
        self.assertAlmostEqual(f3, 0.5)
        self.assertAlmostEqual(f4, -1 / 3)

    def test_f3_kosong_bila_tidak_fresh_atau_tidak_tersentuh(self):
        bars = _sibi_di_atas_pdh()
        bars[3] = bar(105.5, 102)                                                    # zona tersentuh
        self.assertEqual(fitur.fitur_isi(view(bars + [bar(106.5, 103)]), 5, 1, 104.6), (None, None))
        bars = _sibi_di_atas_pdh() + [bar(104.9, 103)]                               # tidak mencapai
        self.assertEqual(fitur.fitur_isi(view(bars), 5, 1, 104.6), (None, None))

    def test_f5_level_dalam_tegas_dan_belum_tertutup(self):
        bars = _sibi_di_atas_pdh() + [bar(106.5, 103)]
        v = view(bars)
        zonas = fvg.zona_h1(v, 0, 4)
        self.assertEqual(fitur.level_dalam(v, zonas, 5, 1, 106.0), 1)
        self.assertEqual(fitur.level_dalam(v, zonas, 5, 1, 105.0), 0)                # tepat di bibir
        self.assertEqual(fitur.level_dalam(v, zonas, 5, -1, 106.0), 0)               # PDL butuh BISI
        bars[4] = bar(108.5, 102)                                                     # tertutup
        v = view(bars)
        self.assertEqual(fitur.level_dalam(v, fvg.zona_h1(v, 0, 4), 5, 1, 106.0), 0)

    def test_f1_f2_jarak(self):
        bars = [bar(97, 96), bar(99, 96.5), bar(100, 98.5),                           # BISI [97, 98.5]
                bar(106, 104), bar(105, 101), bar(102.5, 100.5),                      # SIBI [102.5, 104]
                bar(101, 99.8, c=100.0)]
        f1, f2 = fitur.fitur_jarak(view(bars), 6, 1, 100.0, 1.0)
        self.assertAlmostEqual(f1, 1.5)
        self.assertAlmostEqual(f2, 2.5)
        f1, f2 = fitur.fitur_jarak(view(bars), 6, -1, 100.0, 1.0)                     # dicerminkan
        self.assertAlmostEqual(f1, 2.5)
        self.assertAlmostEqual(f2, 1.5)

    def test_f2_hanya_di_luar_stop(self):
        bars = [bar(97, 96), bar(99, 96.5), bar(100, 99.4),                           # BISI [97, 99.4]
                bar(100.5, 99.5, c=100.0)]
        f1, f2 = fitur.fitur_jarak(view(bars), 3, -1, 100.0, 1.0)
        self.assertIsNone(f1)
        self.assertIsNone(f2)                                                         # jarak 0,6 <= stop


def _sintetis(n=40, seed=3):
    bars = [{**b, "hours_since_prev": 1.0} for b in make_bars(n, seed)]
    return bars


def _sesi(bars, atr_d=5.0):
    out = []
    for b in bars:
        if not out or out[-1]["session_date"] != b["session_date"]:
            out.append({"session_date": b["session_date"], "first_bar_idx": b["bar_idx"],
                        "last_bar_idx": b["bar_idx"], "open": b["open"], "high": b["high"],
                        "low": b["low"], "close": b["close"], "atr14_d": atr_d})
        else:
            s = out[-1]
            s.update(last_bar_idx=b["bar_idx"], high=max(s["high"], b["high"]),
                     low=min(s["low"], b["low"]), close=b["close"])
    return out


def _event(bars, si, sesi, d=1, offset=5):
    """Event sentuhan di sesi si; candle sentuhan dipaksa menyentuh level D-1."""
    d1 = sesi[si - 1]
    level = d1["high"] if d == 1 else d1["low"]
    t = sesi[si]["first_bar_idx"] + offset
    b = bars[t]
    bars[t] = ({**b, "high": max(b["high"], level + 0.2)} if d == 1
               else {**b, "low": min(b["low"], level - 0.2)})
    b = bars[t]
    first = bars[t - (b["bar_in_session"] - 1)]
    lt = "PDH" if d == 1 else "PDL"
    return {"event_id": f"{b['session_date']}_{lt}", "split": "dev",
            "session_date": b["session_date"], "level_type": lt, "direction_d": str(d),
            "level_price": repr(level), "pdh": repr(d1["high"]), "pdl": repr(d1["low"]),
            "session_open": repr(first["open"]), "touch_bar_idx": str(t),
            "decision_bar_idx": str(t), "touch_bar_in_session": str(b["bar_in_session"]),
            **{f"touch_{k}": repr(b[k]) for k in ("open", "high", "low", "close")},
            "entry_price": repr(b["close"]), "atr14_h1": repr(b["atr14_h1"]),
            "atr14_d_prev": "5.0"}


class TestEvent(unittest.TestCase):
    def setUp(self):
        self.bars = _sintetis()
        self.events = [_event(self.bars, si, _sesi(self.bars)) for si in (10, 20, 30)]
        self.sesi = _sesi(self.bars)

    def test_kolom_lengkap_dan_hanya_f1_f4_boleh_kosong(self):
        rows = fitur.hitung_semua(self.events, self.bars, self.sesi, THETA)
        fitur.cek_kosong(rows)
        self.assertTrue(all(set(FITUR) <= set(r) for r in rows))

    def test_cermin_pdh_pdl(self):
        rows = fitur.hitung_semua(self.events, self.bars, self.sesi, THETA)
        mb = mirror_bars(self.bars)
        ms = [{**s, "open": M - s["open"], "close": M - s["close"], "high": M - s["low"],
               "low": M - s["high"]} for s in self.sesi]
        mrows = fitur.hitung_semua([mirror_event(e) for e in self.events], mb, ms, THETA)
        for a, b in zip(rows, mrows):
            for c in FITUR:
                if c == "f01_jenis_level":
                    continue
                if isinstance(a[c], float) and isinstance(b[c], float):
                    self.assertAlmostEqual(a[c], b[c], places=9, msg=c)
                else:
                    self.assertEqual(a[c], b[c], c)

    def test_uji_pemotongan(self):
        cuts = [int(e["decision_bar_idx"]) for e in self.events] + [len(self.bars) - 1]
        hasil = fitur.uji_pemotongan(self.events, self.bars, self.sesi, cuts, THETA)
        self.assertTrue(all(r["mismatch"] == 0 for r in hasil))
        self.assertEqual([r["n_event"] for r in hasil], [1, 2, 3, 3])

    def test_tolak_pdh_tidak_sama_dengan_high_d1(self):
        e = {**self.events[0], "pdh": repr(float(self.events[0]["pdh"]) + 1),
             "level_price": repr(float(self.events[0]["level_price"]) + 1)}
        with self.assertRaises(ValueError):
            fitur.hitung_semua([e], self.bars, self.sesi, THETA)


class TestAblation(unittest.TestCase):
    def test_encode_nan_hanya_untuk_f1_f4(self):
        row = {c: "1.0" for c in FITUR}
        row.update(event_id="x", f04_sesi="Asia", f05_hari="Senin", F1_fvg_reversal="")
        x = ablation.encode(row, HIMPUNAN["A+F"])
        self.assertEqual(len(x), len(ablation.kolom(HIMPUNAN["A+F"])))
        self.assertTrue(math.isnan(x[ablation.kolom(HIMPUNAN["A+F"]).index("F1_fvg_reversal")]))
        row["f09_posisi_close"] = ""
        with self.assertRaises(ValueError):
            ablation.encode(row, HIMPUNAN["A"])

    def test_himpunan(self):
        self.assertEqual(HIMPUNAN["A"], BLOK_A)
        self.assertEqual(HIMPUNAN["A+F"], BLOK_A + BLOK_F)

    def test_putusan_mayoritas_lipatan(self):
        a = {"per_tahun": {y: 0.9 for y in ablation.TAHUN}, "ll_oof": 0.9}
        af = {"per_tahun": {2019: 0.89, 2020: 0.89, 2021: 0.91, 2022: 0.91, 2023: 0.89},
              "ll_oof": 0.898}
        p = ablation.putusan(a, af)
        self.assertEqual(p["n"], 3)
        self.assertTrue(p["membantu"])
        af["per_tahun"][2023] = 0.95
        self.assertFalse(ablation.putusan(a, af)["membantu"])


class TestBiner(unittest.TestCase):
    def test_f1_biner_batas_level_seberang(self):
        from model.eksplorasi_fvg import biner
        bars = [bar(97, 96), bar(99, 96.5), bar(100, 98.5),                           # BISI [97, 98.5]
                bar(106, 104), bar(105, 101), bar(102.5, 100.5), bar(101, 99.8, c=100.0)]
        self.assertEqual(biner.f1_biner(view(bars), 6, 1, 100.0, 1.0, 99.0), 0)      # PDL 1 ATR
        self.assertEqual(biner.f1_biner(view(bars), 6, 1, 100.0, 1.0, 98.0), 1)      # PDL 2 ATR
        self.assertEqual(biner.f1_biner(view(bars), 6, -1, 100.0, 1.0, 103.0), 1)    # SIBI 2,5 ATR
        self.assertEqual(biner.f1_biner(view(bars), 6, -1, 100.0, 1.0, 102.0), 0)


class TestLabelLain(unittest.TestCase):
    def test_kunci_untuk_label(self):
        from model.eksplorasi_fvg import label_lain
        from pdhl_data.config import load_config
        kd = ROOT / "configs" / "kunci_1"
        k, sama = label_lain.kunci_untuk(load_config(ROOT / "configs" / "tesis.json"), kd)
        self.assertTrue(sama)
        self.assertEqual((k.a, k.b), (2.0, 1.0))
        k2, sama2 = label_lain.kunci_untuk(load_config(ROOT / "configs" / "fvg_1_1_12.json"), kd)
        self.assertFalse(sama2)
        self.assertEqual((k2.a, k2.b), (1.0, 1.0))
        self.assertEqual((k2.theta, k2.clip, k2.teknis), (k.theta, k.clip, k.teknis))
        k3, sama3 = label_lain.kunci_untuk(load_config(ROOT / "configs" / "fvg_2_1_12.json"), kd)
        self.assertFalse(sama3)                    # T = 12 berbeda dari Kunci-1 (T = 8)
        self.assertEqual((k3.a, k3.b), (2.0, 1.0))
        self.assertEqual((k3.theta, k3.clip, k3.teknis), (k.theta, k.clip, k.teknis))
        cfg = load_config(ROOT / "configs" / "tesis.json")
        with self.assertRaises(SystemExit):
            label_lain.kunci_untuk({**cfg, "label": {**cfg["label"], "T": 9}}, kd)


class TestUjiLabelLain(unittest.TestCase):
    def test_wilson_dan_bendera(self):
        from model.eksplorasi_fvg import uji_label_lain as ul
        from model.evaluasi_uji.protokol import ProtokolError
        lo, hi = ul.wilson(60, 100)
        self.assertTrue(lo < 0.6 < hi)
        self.assertAlmostEqual(lo, 0.5020, places=3)
        self.assertIsNone(ul.wilson(0, 0))
        with self.assertRaises(ProtokolError):
            ul.run_buka_uji(Path("/tidak/ada"), Path("/tidak/ada"), {}, Path("/x"), {}, 0.5, 1,
                            buka_data_uji=False)


class TestUji(unittest.TestCase):
    def test_buka_uji_wajib_bendera(self):
        from model.eksplorasi_fvg import uji
        from model.evaluasi_uji.protokol import ProtokolError
        with self.assertRaises(ProtokolError):
            uji.run_buka_uji(None, Path("/tidak/ada"), buka_data_uji=False)

    def test_kolom_ke_himpunan(self):
        from model.eksplorasi_fvg import uji
        for cols in HIMPUNAN.values():
            self.assertEqual(uji._cols_dari_kolom(ablation.kolom(cols)), cols)
        with self.assertRaises(ValueError):
            uji._cols_dari_kolom(["x"])


if __name__ == "__main__":
    unittest.main()
