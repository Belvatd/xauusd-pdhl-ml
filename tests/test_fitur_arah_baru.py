"""Tes kerangka calon fitur arah baru (CLI, uji pemotongan, berkas keluaran) dengan grup sintetis."""
import csv
import datetime as dt
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.fitur_arah_baru import __main__ as cli  # noqa: E402
from model.gradient_boosting import fitur as gbf  # noqa: E402


def tulis(path, rows, kolom):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, kolom)
        w.writeheader()
        w.writerows(rows)


def _momentum(events, bars):
    """Point-in-time: close bar keputusan dikurangi close 3 bar sebelumnya."""
    return {e["event_id"]: {"momen": float(bars[int(e["decision_bar_idx"])]["close"])
                            - float(bars[int(e["decision_bar_idx"]) - 3]["close"])} for e in events}


def _bocor(events, bars):
    """Bocor: membaca bar sesudah bar keputusan bila ada."""
    out = {}
    for e in events:
        t = int(e["decision_bar_idx"])
        out[e["event_id"]] = {"momen": float(bars[min(t + 1, len(bars) - 1)]["close"])}
    return out


class TestKerangka(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name) / "runs"
        bars, ev = [], {"dev": [], "calib": []}
        hari = dt.date(2016, 1, 4)
        for i in range(3285):                     # satu bar per hari, 2016 s.d. akhir 2024
            d = (hari + dt.timedelta(days=i)).isoformat()
            bars.append({"session_date": d, "close": f"{1000 + (i * 7919 % 101) / 10:.1f}"})
            if i >= 3 and i % 5 == 0:
                s = "dev" if d <= "2023-12-31" else "calib"
                ev[s].append({"event_id": f"{d}_PDH", "session_date": d, "decision_bar_idx": str(i),
                              "is_valid": "true"})
        ev["dev"].append({"event_id": "x_tidak_valid", "session_date": "2017-01-02",
                          "decision_bar_idx": "100", "is_valid": "false"})
        tulis(self.runs / "data" / "bars_devcalib.csv", bars, ["session_date", "close"])
        for s, rows in ev.items():
            tulis(self.runs / "data" / f"events_{s}.csv", rows,
                  ["event_id", "session_date", "decision_bar_idx", "is_valid"])
        self.ev = ev

    def tearDown(self):
        self.tmp.cleanup()

    def test_grup_point_in_time_ditulis(self):
        mod = types.SimpleNamespace(KOLOM=["momen"], hitung_semua=_momentum)
        pit = cli.tulis_grup("uji", mod, self.runs)
        self.assertTrue(all(p["mismatch"] == 0 for p in pit))
        self.assertEqual(len(pit), len(gbf.CUT_DATES) + 1)
        out = self.runs / "model" / "fitur_arah_baru"
        dev = list(csv.DictReader(open(out / "uji_dev.csv", encoding="utf-8")))
        self.assertEqual(len(dev), len(self.ev["dev"]) - 1)          # event tidak valid dibuang
        self.assertEqual(list(dev[0]), ["event_id", "momen"])
        rek = json.loads((out / "uji_rekonsiliasi.json").read_text())
        self.assertEqual(rek["n"]["calib"], len(self.ev["calib"]))

    def test_grup_bocor_ditolak(self):
        mod = types.SimpleNamespace(KOLOM=["momen"], hitung_semua=_bocor)
        with self.assertRaises(gbf.LookAheadError):
            cli.tulis_grup("bocor", mod, self.runs)
        self.assertFalse((self.runs / "model" / "fitur_arah_baru" / "bocor_dev.csv").exists())

    def test_hitung_per_bar_dan_sumber_wajib(self):
        mod = types.SimpleNamespace(KOLOM=["c"], hitung=lambda e, bar: {"c": float(bar["close"])})
        self.assertEqual(len(cli.hitung_semua(mod, self.ev["dev"][:3], [{"close": "1"}] * 30)), 3)
        butuh = types.SimpleNamespace(KOLOM=["c"], BUTUH_SUMBER=True, SUMBER=None,
                                      hitung=mod.hitung)
        with self.assertRaises(SystemExit):
            cli.tulis_grup("sumber", butuh, self.runs)

    def test_cli_mendaftar_grup(self):
        mod = types.SimpleNamespace(KOLOM=["momen"], hitung_semua=_momentum)
        cli.GRUP["contoh"] = mod
        try:
            self.assertEqual(cli.main(["contoh", "--runs", str(self.runs)]), 0)
        finally:
            del cli.GRUP["contoh"]
        self.assertTrue((self.runs / "model" / "fitur_arah_baru" / "contoh_calib.csv").exists())


if __name__ == "__main__":
    unittest.main()
