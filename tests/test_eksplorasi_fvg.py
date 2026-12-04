"""Tes model A (17 fitur blok A): cermin PDH/PDL, uji pemotongan, encoding, label, dan uji."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gb_sintetis import M, make_bars, mirror_bars, mirror_event  # noqa: E402
from model.model_a_gb import ablation, fitur  # noqa: E402
from model.model_a_gb.spesifikasi import BLOK_A, FITUR, HIMPUNAN  # noqa: E402

THETA = 2 / 3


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

    def test_kolom_lengkap_dan_tidak_ada_yang_kosong(self):
        rows = fitur.hitung_semua(self.events, self.bars, self.sesi, THETA)
        fitur.cek_kosong(rows)
        self.assertTrue(all(set(FITUR) <= set(r) for r in rows))
        self.assertEqual(fitur.OUT_COLS, fitur.META + BLOK_A + ["b1_terpenuhi"])
        self.assertFalse(any(c.startswith("F") for c in fitur.OUT_COLS))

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
    def test_encode_menolak_nilai_kosong(self):
        row = {c: "1.0" for c in FITUR}
        row.update(event_id="x", f04_sesi="Asia", f05_hari="Senin")
        x = ablation.encode(row, HIMPUNAN["A"])
        self.assertEqual(len(x), len(ablation.kolom(HIMPUNAN["A"])))
        for c in ("f09_posisi_close", "f07_momentum_pendekatan"):
            with self.assertRaises(ValueError):
                ablation.encode({**row, c: ""}, HIMPUNAN["A"])
        with self.assertRaises(ValueError):
            ablation.encode({**row, "f04_sesi": "Mars"}, HIMPUNAN["A"])

    def test_himpunan_hanya_model_a(self):
        self.assertEqual(HIMPUNAN, {"A": BLOK_A})
        self.assertEqual(FITUR, BLOK_A)
        self.assertEqual(len(BLOK_A), 17)

    def test_laporan_dan_ringkas(self):
        g = {"ll_model": 0.85, "ll_b0": 0.88, "ll_b1": 0.89, "D_b0": -0.03, "D_b1": -0.04}
        hasil = {"A": {"per_tahun": {y: 0.85 for y in ablation.TAHUN}, "ll_oof": 0.85,
                       "terpilih": "d2_n100_m50", "banding": {"gabungan": g}}}
        teks = ablation.laporan(hasil, {"f08_waktu_sejak_open_sesi": 0.6, "f06_rezim_volatilitas": 0.4},
                                {"id": "d2_n100_m50", "ll": 0.86})
        self.assertIn("d2_n100_m50", teks)
        self.assertIn("| f08_waktu_sejak_open_sesi | 60.0% |", teks)
        self.assertNotIn("A+F", teks)
        self.assertIn("0.8500", ablation.ringkas({"A": hasil["A"]}))


class TestLabelLain(unittest.TestCase):
    def test_kunci_untuk_label(self):
        from model.model_a_gb import label_lain
        from pdhl_data.config import load_config
        kd = ROOT / "configs" / "kunci_1"
        k, sama = label_lain.kunci_untuk(load_config(ROOT / "configs" / "tesis.json"), kd)
        self.assertTrue(sama)
        self.assertEqual((k.a, k.b), (2.0, 1.0))
        k3, sama3 = label_lain.kunci_untuk(load_config(ROOT / "configs" / "fvg_2_1_12.json"), kd)
        self.assertFalse(sama3)                    # T = 12 berbeda dari Kunci-1 (T = 8)
        self.assertEqual((k3.a, k3.b), (2.0, 1.0))
        self.assertEqual((k3.theta, k3.clip, k3.teknis), (k.theta, k.clip, k.teknis))
        cfg = load_config(ROOT / "configs" / "tesis.json")
        with self.assertRaises(SystemExit):
            label_lain.kunci_untuk({**cfg, "label": {**cfg["label"], "T": 9}}, kd)


class TestUjiLabelLain(unittest.TestCase):
    def test_wilson_dan_bendera(self):
        from model.model_a_gb import uji_label_lain as ul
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
        from model.model_a_gb import uji
        from model.evaluasi_uji.protokol import ProtokolError
        with self.assertRaises(ProtokolError):
            uji.run_buka_uji(None, Path("/tidak/ada"), buka_data_uji=False)

    def test_kolom_ke_himpunan(self):
        from model.model_a_gb import uji
        for cols in HIMPUNAN.values():
            self.assertEqual(uji._cols_dari_kolom(ablation.kolom(cols)), cols)
        with self.assertRaises(ValueError):
            uji._cols_dari_kolom(["x"])


if __name__ == "__main__":
    unittest.main()
