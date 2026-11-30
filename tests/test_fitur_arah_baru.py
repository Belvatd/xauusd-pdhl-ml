"""Tes calon fitur arah baru: grup AB, LK, VO, AP (perak), dan MT (M5)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.fitur_arah_baru import ab, ap, lk, mt, vo, wf  # noqa: E402
import datetime as dt  # noqa: E402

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


JAM = [18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def deret_lk(harian):
    """Bar sintetis: tiap sesi 23 bar, harga naik-turun di sekitar nilai harian (high, low)."""
    import datetime as dt
    rows, i = [], 0
    hari = dt.date(2020, 1, 6)                                      # Senin
    for k, (hi, lo) in enumerate(harian):
        sesi = hari + dt.timedelta(days=k + 2 * (k // 5))           # lompat akhir pekan
        ws = sesi - dt.timedelta(days=sesi.weekday())
        for j, jam in enumerate(JAM):
            m = lo + (hi - lo) * (0.5 + 0.45 * ((-1) ** j) * (j % 5) / 4)
            rows.append({"bar_idx": str(i), "ts_ny": f"{sesi} {jam:02d}:00", "ny_hour": str(jam),
                         "session_date": sesi.isoformat(), "week_start": ws.isoformat(),
                         "bar_in_session": str(j + 1), "open": str(m), "close": str(m),
                         "high": str(hi if j == 7 else m + .1), "low": str(lo if j == 15 else m - .1),
                         "tick_volume": "100", "atr14_h1": "1.0"})
            i += 1
    return rows


def cermin_rows(rows):
    return [{**r, "open": str(-float(r["open"])), "close": str(-float(r["close"])),
             "high": str(-float(r["low"])), "low": str(-float(r["high"]))} for r in rows]


class TestLK(unittest.TestCase):
    def setUp(self):
        harian = [(110 + (k % 7) * 1.5, 100 + (k % 5)) for k in range(30)]
        self.rows = deret_lk(harian)

    def event(self, rows, t, d):
        sesi = rows[t]["session_date"]
        idx = [i for i, r in enumerate(rows) if r["session_date"] < sesi]
        prev = rows[idx[-1]]["session_date"]
        pr = [r for r in rows if r["session_date"] == prev]
        pdh, pdl = max(float(r["high"]) for r in pr), min(float(r["low"]) for r in pr)
        return {"event_id": f"e{t}", "direction_d": str(d), "decision_bar_idx": str(t),
                "atr14_h1": "1.0", "entry_price": rows[t]["close"],
                "level_price": str(pdh if d == 1 else pdl), "pdh": str(pdh), "pdl": str(pdl)}

    def test_cermin_pdh_pdl(self):
        K, Kc = lk.Konteks(self.rows), lk.Konteks(cermin_rows(self.rows))
        rc = cermin_rows(self.rows)
        for t in range(300, 680, 19):
            a = lk.hitung(self.event(self.rows, t, 1), K)
            b = lk.hitung(self.event(rc, t, -1), Kc)
            for k in lk.KOLOM:
                if isinstance(a[k], float):
                    self.assertAlmostEqual(a[k], b[k], places=9, msg=k)
                else:
                    self.assertEqual(a[k], b[k], k)

    def test_pemotongan(self):
        ev = [self.event(self.rows, t, 1 if t % 2 else -1) for t in range(300, 680, 13)]
        full = lk.hitung_semua(ev, self.rows)
        for cut in (400, 551, 679):
            sub = [e for e in ev if int(e["decision_bar_idx"]) <= cut]
            part = lk.hitung_semua(sub, self.rows[:cut + 1])
            self.assertEqual(part, {k: full[k] for k in part})

    def test_nilai_wajar(self):
        K = lk.Konteks(self.rows)
        for t in range(300, 680, 7):
            r = lk.hitung(self.event(self.rows, t, 1), K)
            for c in ("LK1_jarak_pw_terus", "LK2_jarak_pd_lama_terus", "LK5_jarak_likuiditas_balik"):
                self.assertTrue(r[c] == "" or r[c] > 0, (c, r[c]))
            self.assertIn(r["LK3_equal_level"], (0, 1))
            self.assertGreaterEqual(r["LK4_klaster_terus"], 0)
            self.assertIn(r["LK6_asia_diambil"], ("", 0, 1))

    def test_level_lama_sudah_dilewati_dikosongkan(self):
        K = lk.Konteks(self.rows)
        t = 400
        e = self.event(self.rows, t, 1)
        r = lk.hitung(e, K)
        if r["LK2_jarak_pd_lama_terus"] != "":
            x = float(e["entry_price"]) + r["LK2_jarak_pd_lama_terus"]
            sesudah = [float(self.rows[i]["high"]) for i in range(t + 1)]
            self.assertTrue(any(abs(h - x) < 1e-9 for h in sesudah))


class TestVO(TestLK):
    def setUp(self):
        super().setUp()
        for i, r in enumerate(self.rows):
            r["tick_volume"] = str(100 + 40 * (int(r["ny_hour"]) % 5) + (i * 37) % 23)

    def test_volume_konstan_nol(self):
        rows = [{**r, "tick_volume": "100"} for r in self.rows]
        hasil = vo.hitung_semua([self.event(rows, t, 1) for t in range(300, 680, 11)], rows)
        for r in hasil.values():
            for k in ("VO1_vol_relatif_sentuh", "VO2_tren_vol_pendekatan", "VO4_vol_hari_relatif",
                      "VO3_vol_searah"):
                self.assertAlmostEqual(r[k], 0.0, places=12, msg=k)

    def test_cermin_pdh_pdl(self):
        rc = cermin_rows(self.rows)
        for t in range(300, 680, 19):
            a = vo.hitung_semua([self.event(self.rows, t, 1)], self.rows)[f"e{t}"]
            b = vo.hitung_semua([self.event(rc, t, -1)], rc)[f"e{t}"]
            self.assertEqual(a.keys(), b.keys())
            for k in vo.KOLOM:
                self.assertAlmostEqual(a[k], b[k], places=9, msg=k)

    def test_pemotongan(self):
        ev = [self.event(self.rows, t, 1 if t % 2 else -1) for t in range(300, 680, 13)]
        full = vo.hitung_semua(ev, self.rows)
        for cut in (400, 551, 679):
            sub = [e for e in ev if int(e["decision_bar_idx"]) <= cut]
            self.assertEqual(vo.hitung_semua(sub, self.rows[:cut + 1]), {e["event_id"]: full[e["event_id"]] for e in sub})

    def test_acuan_kurang_kosong(self):
        r = vo.hitung_semua([self.event(self.rows, 30, 1)], self.rows)["e30"]
        self.assertEqual(r["VO1_vol_relatif_sentuh"], "")

    test_nilai_wajar = None
    test_level_lama_sudah_dilewati_dikosongkan = None


class TestAP(TestLK):
    def setUp(self):
        super().setUp()
        t0 = dt.datetime(2020, 1, 5, 23)
        for i, r in enumerate(self.rows):
            r["ts_utc"] = (t0 + dt.timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
        self.perak = {r["ts_utc"]: {k: float(r[k]) / 80 + (i % 7) * 0.01 for k in ("open", "high", "low", "close")}
                      for i, r in enumerate(self.rows) if i % 17}
        for v in self.perak.values():
            v["high"], v["low"] = max(v.values()), min(v.values())

    def hasil(self, rows, perak, t, d):
        return ap.hitung(self.event(rows, t, d), ap.Konteks(rows, perak))

    def test_cermin_pdh_pdl(self):
        rc = cermin_rows(self.rows)
        for r, q in zip(rc, self.rows):
            r["ts_utc"] = q["ts_utc"]
        pc = {w: {"open": -v["open"], "close": -v["close"], "high": -v["low"], "low": -v["high"]}
              for w, v in self.perak.items()}
        for t in range(400, 680, 23):
            a, b = self.hasil(self.rows, self.perak, t, 1), self.hasil(rc, pc, t, -1)
            for k in ap.KOLOM:
                if isinstance(a[k], float):
                    self.assertAlmostEqual(a[k], b[k], places=9, msg=k)
                else:
                    self.assertEqual(a[k], b[k], k)

    def test_pemotongan(self):
        for t in range(400, 680, 29):
            e = self.event(self.rows, t, 1)
            full = ap.hitung(e, ap.Konteks(self.rows, self.perak))
            part = ap.hitung(e, ap.Konteks(self.rows[:t + 1], self.perak))
            self.assertEqual(full, part)

    def test_bar_perak_hilang_kosong(self):
        t = 17 * 30                                   # i % 17 == 0: tidak ada pasangan perak
        r = self.hasil(self.rows, self.perak, t, 1)
        self.assertEqual(set(r.values()), {""})

    test_nilai_wajar = None
    test_level_lama_sudah_dilewati_dikosongkan = None


class TestMT(unittest.TestCase):
    def setUp(self):
        self.awal = dt.datetime(2020, 3, 2, 14)
        self.waktu, self.bar = [], []
        harga = [99.0, 99.2, 99.4, 99.6, 99.8, 99.8] + [99.5, 99.7, 100.4, 100.6, 100.2, 99.8,
                                                         99.6, 99.9, 100.3, 99.7, 99.9, 100.1] + [101.0] * 6
        for k, c in enumerate(harga):
            w = self.awal + dt.timedelta(minutes=5 * (k - 6))
            o = harga[k - 1] if k else c
            self.waktu.append(w)
            self.bar.append((o, max(o, c) + .05, min(o, c) - .05, c))

    def event(self, d=1):
        return {"event_id": "e", "direction_d": str(d), "level_price": "100.0", "atr14_h1": "2.0"}

    def test_nilai_contoh(self):
        r = mt.hitung(self.event(), self.awal.strftime("%Y-%m-%d %H:%M:%S"), self.waktu, self.bar)
        self.assertEqual(r["MT5_posisi_menit_sentuh"], 10)          # bar ke-3 jam itu: high 100,45
        self.assertEqual(r["MT1_menit_di_luar"], 5 * 5)            # close > 100: 100,4 100,6 100,2 100,3 100,1
        self.assertEqual(r["MT3_sweep_reclaim_m5"], 1)
        self.assertAlmostEqual(r["MT4_close_m5_akhir"], (100.1 - 100.0) / 2)
        self.assertAlmostEqual(r["MT2_kecepatan_datang"], (99.7 - 99.8) / 2)

    def test_tidak_membaca_bar_sesudah_jam_sentuhan(self):
        ts = self.awal.strftime("%Y-%m-%d %H:%M:%S")
        n = 18                                                     # 6 bar sebelum + 12 bar jam itu
        self.assertEqual(mt.hitung(self.event(), ts, self.waktu, self.bar),
                         mt.hitung(self.event(), ts, self.waktu[:n], self.bar[:n]))

    def test_tidak_tersentuh_kosong(self):
        r = mt.hitung({**self.event(), "level_price": "105.0"}, self.awal.strftime("%Y-%m-%d %H:%M:%S"),
                      self.waktu, self.bar)
        self.assertEqual(set(r.values()), {""})

    def test_cermin(self):
        bc = [(-o, -lo, -h, -c) for o, h, lo, c in self.bar]
        ts = self.awal.strftime("%Y-%m-%d %H:%M:%S")
        a = mt.hitung(self.event(1), ts, self.waktu, self.bar)
        b = mt.hitung({**self.event(-1), "level_price": "-100.0"}, ts, self.waktu, bc)
        for k in mt.KOLOM:
            self.assertAlmostEqual(a[k], b[k], places=9, msg=k)


class TestWF(unittest.TestCase):
    def test_konversi_dst(self):
        self.assertEqual([f.strftime("%H:%M") for f in wf.fix_ny(dt.date(2020, 1, 15))], ["05:30", "10:00"])
        self.assertEqual([f.strftime("%H:%M") for f in wf.fix_ny(dt.date(2020, 7, 15))], ["05:30", "10:00"])
        # 2020-03-10: NY sudah DST, London belum -> selisih 4 jam
        self.assertEqual([f.strftime("%H:%M") for f in wf.fix_ny(dt.date(2020, 3, 10))], ["06:30", "11:00"])

    def test_wf1_wf2(self):
        r = wf.hitung({}, {"ts_ny": "2020-01-15 10:00:00"})
        self.assertEqual(r, {"WF1_jam_fix": 1, "WF2_jam_ke_fix": ""})
        r = wf.hitung({}, {"ts_ny": "2020-01-15 03:00:00"})
        self.assertEqual(r["WF1_jam_fix"], 0)
        self.assertAlmostEqual(r["WF2_jam_ke_fix"], 1.5)
        r = wf.hitung({}, {"ts_ny": "2020-01-15 05:00:00"})
        self.assertEqual(r["WF1_jam_fix"], 1)
        self.assertAlmostEqual(r["WF2_jam_ke_fix"], 4.0)


if __name__ == "__main__":
    unittest.main()
