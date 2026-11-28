"""Tes eksekusi uji ujung ke ujung pada run sintetis dengan pekerja palsu (tanpa lightgbm/torch)."""
import csv
import io
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import uji_sintetis  # noqa: E402
from model import segel  # noqa: E402
from model.evaluasi_uji import __main__ as utama  # noqa: E402
from model.evaluasi_uji import beku, data_uji, eksekusi, evaluasi, gladi, laporan, protokol  # noqa: E402
from model.evaluasi_uji import metrik_strategi as ms  # noqa: E402
from pdhl_data import common  # noqa: E402
from pdhl_data.config import load_config  # noqa: E402
from pdhl_data.pipeline import run_paths  # noqa: E402

KUNCI_DIR = ROOT / "configs" / "kunci_1"
CFG = load_config(ROOT / "configs" / "tesis.json")
GIT = {"commit": "c0ffee", "ada_perubahan_belum_commit": False}
PRM = evaluasi.muat_param(KUNCI_DIR, protokol.cek_kunci_1(KUNCI_DIR)["ketetapan"])


def bersihkan(root):
    for p in [Path(root), *Path(root).rglob("*")]:
        if p.exists() and not p.is_symlink():
            os.chmod(p, stat.S_IRWXU)
    shutil.rmtree(root, ignore_errors=True)


def baris_beku(isi):
    """Baris teks prediksi beku dari daftar dict ringkas (untuk tes evaluasi hitung tangan)."""
    rows = []
    for i, r in enumerate(isi):
        row = {"event_id": f"e{i}", "session_date": r["tanggal"], "minggu": "",
               "decision_ts_ny": f"{r['tanggal']} 0{i}:00:00", "level_type": r.get("level", "PDH"),
               "direction_d": "1", "atr14_h1": r.get("atr", 4.0), "label": r["label"],
               "barrier_bar_offset": r.get("offset", 1), "R_rev": r["R_rev"], "R_cont": r["R_cont"],
               "f13_wick_penolakan": 0.5, "b1_terpenuhi": r.get("b1", False),
               "s0_rek": "Reversal", "s1_rek": "Reversal" if r.get("b1") else "Abstain"}
        for nama, p in (("b0", r.get("b0", [0.2, 0.6, 0.2])), ("b1", r.get("b1p", [0.25, 0.5, 0.25])),
                        ("gb", r["gb"]), ("lstm", r["lstm"])):
            row.update(dict(zip([f"{nama}_p_{k}" for k in ("rev", "cont", "net")], p)))
        for m in ("gb", "lstm"):
            row.update({f"{m}_z_rev": 0.0, f"{m}_z_cont": 0.0, f"{m}_z_net": 0.0,
                        f"{m}_E_rev": 0.0, f"{m}_E_cont": 0.0})
            for d in PRM.delta_grid:
                row[f"{m}_rek_{d:g}"] = r[f"rek_{m}"]
        rows.append(row)
    teks = common.csv_text(rows, beku.kolom_prediksi(PRM.delta_grid))
    return list(csv.DictReader(io.StringIO(teks, newline="")))


class TestEvaluasiHitungTangan(unittest.TestCase):
    ISI = [
        {"tanggal": "2025-01-06", "label": "Reversal", "R_rev": 2.0, "R_cont": -1.0, "b1": True,
         "gb": [0.5, 0.3, 0.2], "lstm": [0.2, 0.6, 0.2], "rek_gb": "Reversal", "rek_lstm": "Abstain"},
        {"tanggal": "2025-01-07", "label": "Continuation", "R_rev": -1.0, "R_cont": 0.5,
         "gb": [0.1, 0.7, 0.2], "lstm": [0.2, 0.6, 0.2], "rek_gb": "Continuation",
         "rek_lstm": "Reversal", "level": "PDL"},
        {"tanggal": "2025-01-13", "label": "Netral", "R_rev": 0.4, "R_cont": -0.2, "offset": "",
         "gb": [0.2, 0.3, 0.5], "lstm": [0.2, 0.6, 0.2], "rek_gb": "Abstain", "rek_lstm": "Abstain"},
        {"tanggal": "2025-01-20", "label": "Continuation", "R_rev": -1.0, "R_cont": 0.5, "atr": 2.0,
         "gb": [0.15, 0.7, 0.15], "lstm": [0.2, 0.6, 0.2], "rek_gb": "Abstain",
         "rek_lstm": "Abstain"},
    ]

    @classmethod
    def setUpClass(cls):
        cls.h = evaluasi.evaluasi(baris_beku(cls.ISI), PRM)

    def test_ukuran_dan_klaster(self):
        h = self.h
        self.assertEqual((h["n"], h["n_minggu"]), (4, 3))
        self.assertEqual(h["jumlah_kelas"], {"Reversal": 1, "Continuation": 2, "Netral": 1})
        self.assertEqual(h["deskriptif"]["n_netral"], 1)
        self.assertEqual(h["deskriptif"]["per_level"], {"PDH": 3, "PDL": 1})
        self.assertEqual(h["parameter"]["bootstrap"]["n"], 2000)
        self.assertEqual(h["parameter"]["bootstrap"]["tingkat_sensitivitas"], 0.975)

    def test_log_loss_dan_selisih(self):
        gb = self.h["rq1"]["model"]["GB"]
        ll_gb = -(math.log(0.5) + math.log(0.7) + math.log(0.5) + math.log(0.7)) / 4
        ll_b0 = -(math.log(0.2) + math.log(0.6) + math.log(0.2) + math.log(0.6)) / 4
        self.assertAlmostEqual(gb["log_loss"], ll_gb, places=9)
        self.assertAlmostEqual(self.h["rq1"]["pembanding"]["B0"]["log_loss"], ll_b0, places=9)
        self.assertAlmostEqual(gb["selisih"]["B0"]["rerata"], ll_gb - ll_b0, places=9)
        # LSTM = B0 di setiap event -> selisih nol persis, RQ1 tidak didukung
        lstm = self.h["rq1"]["model"]["LSTM"]
        self.assertEqual(lstm["selisih"]["B0"]["rerata"], 0.0)
        self.assertEqual((lstm["selisih"]["B0"]["ik_bawah"], lstm["selisih"]["B0"]["ik_atas"]), (0.0, 0.0))
        self.assertEqual(lstm["putusan"], evaluasi.TIDAK)
        self.assertEqual(gb["per_level"]["PDL"]["n"], 1)

    def test_putusan_rq1_mengikuti_batas_atas(self):
        for M in evaluasi.MODELS:
            m = self.h["rq1"]["model"][M]
            harap = all(m["selisih"][k]["ik_atas"] < 0 for k in ("B0", "B1"))
            self.assertEqual(m["putusan"] == evaluasi.DIDUKUNG, harap)
        # GB lebih baik daripada B0 dan B1 di setiap event -> setiap ulangan negatif
        self.assertEqual(self.h["rq1"]["model"]["GB"]["putusan"], evaluasi.DIDUKUNG)
        self.assertEqual(self.h["rq1"]["model"]["GB"]["selisih"]["B0"]["prop_negatif"], 1.0)

    def test_strategi_dan_biaya(self):
        gb = self.h["rq2"]["model"]["GB"]
        s0 = gb["per_spread"][0]["strategi"]
        self.assertAlmostEqual(s0["SM"]["r_per_event"], (2.0 + 0.5) / 4)
        self.assertAlmostEqual(s0["S0"]["r_per_event"], (2.0 - 1.0 + 0.4 - 1.0) / 4)
        self.assertAlmostEqual(s0["S1"]["r_per_event"], 2.0 / 4)
        self.assertEqual((s0["SM"]["n_transaksi"], s0["S0"]["n_transaksi"], s0["S1"]["n_transaksi"]),
                         (2, 4, 1))
        self.assertEqual(s0["SM"]["presisi_reversal"], 1.0)
        self.assertAlmostEqual(s0["S0"]["presisi_reversal"], 0.25)
        s1 = next(b for b in gb["per_spread"] if b["spread"] == 1.0)["strategi"]
        # biaya SM pada S = 1: reversal 1/(1·4) + continuation 1/(2·4)
        self.assertAlmostEqual(s1["SM"]["total_r"], 2.5 - (0.25 + 0.125))
        self.assertAlmostEqual(s1["S0"]["total_r"], 0.4 - (0.25 * 3 + 0.5))
        self.assertAlmostEqual(gb["impas"]["SM"]["S_impas"], 2.5 / 0.375)
        self.assertAlmostEqual(gb["impas"]["S0"]["S_impas"], 0.4 / 1.25)
        self.assertAlmostEqual(gb["impas_selisih"]["SM-S0"]["delta_R0"], (2.5 - 0.4) / 4)
        self.assertAlmostEqual(self.h["rq2"]["titik_impas_presisi_reversal"], 1 / 3)

    def test_putusan_rq2_per_spread(self):
        for M in evaluasi.MODELS:
            m = self.h["rq2"]["model"][M]
            for b in m["per_spread"]:
                harap = all(b["selisih"][k]["ik_bawah"] > 0 for k in ("SM-S0", "SM-S1"))
                self.assertEqual(b["putusan"] == evaluasi.DIDUKUNG, harap)
                for k, v in b["selisih"].items():
                    self.assertEqual(v["tafsir"], ms.tafsir(v["ik_bawah"], v["ik_atas"]))
            self.assertEqual(m["spread_didukung"],
                             [b["spread"] for b in m["per_spread"] if b["putusan"] == evaluasi.DIDUKUNG])
            self.assertEqual([k["delta"] for k in m["kurva_delta"]], list(PRM.delta_grid))
            self.assertEqual(list(m["r_kumulatif"]), ["0", "0.25"])

    def test_tanda_selisih_r_bersih(self):
        """ΔR̄ SM − Sk = R̄ SM − R̄ Sk pada setiap spread; SM GB − SM LSTM demikian juga."""
        m = self.h["rq2"]["model"]
        for M in evaluasi.MODELS:
            for b in m[M]["per_spread"]:
                st = b["strategi"]
                for k in ("S0", "S1"):
                    self.assertAlmostEqual(b["selisih"][f"SM-{k}"]["rerata"],
                                           st["SM"]["r_per_event"] - st[k]["r_per_event"], places=12)
        for i, x in enumerate(self.h["gb_vs_lstm"]["r_bersih_SM_GB_minus_SM_LSTM"]):
            gb = m["GB"]["per_spread"][i]["strategi"]["SM"]["r_per_event"]
            lstm = m["LSTM"]["per_spread"][i]["strategi"]["SM"]["r_per_event"]
            self.assertAlmostEqual(x["rerata"], gb - lstm, places=12)
        d = self.h["gb_vs_lstm"]["log_loss_LSTM_minus_GB"]
        self.assertAlmostEqual(d["rerata"], self.h["rq1"]["model"]["LSTM"]["log_loss"]
                               - self.h["rq1"]["model"]["GB"]["log_loss"], places=12)

    def test_rq2_didukung_bila_sm_unggul_di_setiap_minggu(self):
        """SM menang atas S0 dan S1 di setiap event: batas bawah > 0 di semua spread."""
        isi = [{"tanggal": t, "label": "Continuation", "R_rev": -1.0, "R_cont": 0.5, "b1": True,
                "gb": [0.1, 0.8, 0.1], "lstm": [0.2, 0.6, 0.2], "rek_gb": "Continuation",
                "rek_lstm": "Reversal"} for t in ("2025-01-06", "2025-01-14", "2025-01-22")]
        h = evaluasi.evaluasi(baris_beku(isi), PRM)
        gb, lstm = h["rq2"]["model"]["GB"], h["rq2"]["model"]["LSTM"]
        self.assertEqual(gb["spread_didukung"], list(PRM.spread))
        self.assertTrue(all(b["selisih"]["SM-S0"]["ik_bawah"] > 0 for b in gb["per_spread"]))
        self.assertEqual(lstm["spread_didukung"], [])           # SM LSTM = S0 = S1 persis
        self.assertEqual(lstm["per_spread"][0]["selisih"]["SM-S0"]["tafsir"], ms.TIDAK_SIMPUL)
        teks = laporan.ringkas_konsol(h)
        self.assertIn("seluruh grid", teks.splitlines()[1])
        self.assertIn("tidak ada spread", teks.splitlines()[2])

    def test_tidak_bergantung_urutan_baris(self):
        rows = baris_beku(self.ISI)
        acak = [rows[2], rows[0], rows[3], rows[1]]
        self.assertEqual(json.dumps(evaluasi.evaluasi(acak, PRM), sort_keys=True),
                         json.dumps(self.h, sort_keys=True))

    def test_gb_vs_lstm(self):
        g = self.h["gb_vs_lstm"]
        k = g["kesepakatan_SM"]
        self.assertEqual(k["matriks"]["Reversal"]["Abstain"], 1)
        self.assertEqual(k["matriks"]["Continuation"]["Reversal"], 1)
        self.assertEqual(k["n_berlawanan_arah"], 1)
        self.assertAlmostEqual(k["proporsi_sepakat"], 0.5)
        self.assertEqual(len(g["r_bersih_SM_GB_minus_SM_LSTM"]), len(PRM.spread))
        self.assertGreater(g["log_loss_LSTM_minus_GB"]["rerata"], 0)

    def test_deterministik(self):
        self.assertEqual(json.dumps(self.h, sort_keys=True),
                         json.dumps(evaluasi.evaluasi(baris_beku(self.ISI), PRM), sort_keys=True))

    def test_baris_tidak_sah_ditolak(self):
        rows = baris_beku(self.ISI)
        with self.assertRaises(ValueError):
            evaluasi.evaluasi([], PRM)
        with self.assertRaises(ValueError):
            evaluasi.evaluasi(rows + rows[:1], PRM)
        with self.assertRaises(ValueError):
            evaluasi.evaluasi([{**rows[0], "gb_p_rev": "0.9"}, *rows[1:]], PRM)
        with self.assertRaises(ValueError):
            evaluasi.evaluasi([{**rows[0], "label": "Lain"}, *rows[1:]], PRM)


class TestRakit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(bersihkan, self.tmp)
        rp = run_paths(CFG, self.tmp)
        uji_sintetis.tulis_run(rp, CFG)
        label = {k: CFG["label"][k] for k in ("a", "b", "T", "k")}
        self.data = data_uji.muat_gladi(rp.data, label)
        self.label, _ = data_uji.label_uji(self.data, label)
        masukan = {"events": list(self.data.events), "bars": []}
        self.gb = uji_sintetis.buat_pekerja("GB")(masukan)
        self.lstm = uji_sintetis.buat_pekerja("LSTM")(masukan)

    def test_baris_lengkap_dan_peluang_pembanding_mengikuti_b1(self):
        rows = beku.rakit(self.label, self.gb, self.lstm, uji_sintetis.PEMBANDING,
                          uji_sintetis.DELTA_GRID)
        self.assertEqual(len(rows), len(self.label))
        self.assertEqual(set(rows[0]), set(beku.kolom_prediksi(uji_sintetis.DELTA_GRID)))
        self.assertTrue(any(r["b1_terpenuhi"] for r in rows))
        for r in rows:
            sel = uji_sintetis.PEMBANDING["B1"]["terpenuhi" if r["b1_terpenuhi"] else "tidak_terpenuhi"]
            self.assertEqual(r["b1_p_rev"], sel["peluang"]["Reversal"])
            self.assertEqual(r["b0_p_cont"], uji_sintetis.PELUANG_B0["Continuation"])
            self.assertEqual(r["s1_rek"], "Reversal" if r["b1_terpenuhi"] else "Abstain")
            self.assertEqual(r["s0_rek"], "Reversal")
            self.assertEqual(r["minggu"] <= r["session_date"], True)

    def test_ketidaksejajaran_ditolak(self):
        lstm = {**self.lstm, "events": self.lstm["events"][:-1]}
        with self.assertRaises(ValueError):
            beku.rakit(self.label, self.gb, lstm, uji_sintetis.PEMBANDING, uji_sintetis.DELTA_GRID)
        ev = [{**e} for e in self.lstm["events"]]
        ev[0]["b1"] = not ev[0]["b1"]
        with self.assertRaises(ValueError):
            beku.rakit(self.label, self.gb, {**self.lstm, "events": ev}, uji_sintetis.PEMBANDING,
                       uji_sintetis.DELTA_GRID)
        tanpa = {**self.gb, "events": self.gb["events"][1:]}
        with self.assertRaises(ValueError):
            beku.rakit(self.label, tanpa, {**self.lstm, "events": self.lstm["events"][1:]},
                       uji_sintetis.PEMBANDING, uji_sintetis.DELTA_GRID)


class TestDuaJalan(unittest.TestCase):
    """`jalankan` tanpa bendera lalu dengan `--buka-data-uji`, dengan segel Kunci-2 tiruan."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(bersihkan, self.tmp)
        self.rp = run_paths(CFG, self.tmp)
        self.info = uji_sintetis.tulis_run(self.rp, CFG)
        self.jalur = beku.jalur_uji(CFG, self.tmp)
        self.masukan_gb, self.masukan_lstm = [], []
        segel_palsu = uji_sintetis.segel_palsu(Path(self.tmp) / "segel")
        self.manifest_gb = (utama.gb_k2.kunci_2_dir(utama.gb_jalur.model_paths(CFG, self.tmp))
                            / utama.gb_k2.MANIFEST_NAME)
        self.manifest_gb.parent.mkdir(parents=True)
        self.manifest_gb.write_text("{}")                   # segel GB tiruan sudah ada
        # Run sintetis tidak punya artefak pemodelan GB/LSTM, jadi cek gladi wajib berstatus
        # DILEWATI. Di sini gladi dinilai tanpa syarat itu; syaratnya diuji tersendiri di bawah.
        self.longgar = mock.patch.object(utama.gladi, "lolos", side_effect=gladi.tanpa_beda)
        for p in (mock.patch.object(utama.gb_k2, "run_kunci_2", return_value={}),
                  mock.patch.object(utama.gb_k2, "ringkas", return_value="Kunci-2 GB [tiruan]"),
                  mock.patch.object(utama.protokol, "cek_segel", return_value=segel_palsu),
                  mock.patch("builtins.print"), self.longgar):
            p.start()
            self.addCleanup(p.stop)

    def _args(self, **ubah):
        dasar = dict(tahap="jalankan", config=ROOT / "configs" / "tesis.json", runs_dir=Path(self.tmp),
                     kunci_dir=None, reference=Path(self.tmp) / "tanpa_acuan.json",
                     tanpa_acuan=True, gladi=False,
                     buka_data_uji=False, alasan_ulang=None, python_gb=None, python_lstm=None)
        return SimpleNamespace(**{**dasar, **ubah})

    def _jalan(self, pekerja_gb=None, pekerja_lstm=None, git=GIT, **ubah):
        return utama.jalankan(
            self._args(**ubah),
            pekerja_gb=pekerja_gb or uji_sintetis.buat_pekerja("GB", self.masukan_gb),
            pekerja_lstm=pekerja_lstm or uji_sintetis.buat_pekerja("LSTM", self.masukan_lstm),
            git=lambda: git)

    def _peristiwa(self):
        return [b["peristiwa"] for b in beku.baca_log(self.jalur)]

    def _dua_jalan(self, **ubah):
        """Jalan pertama tanpa bendera, lalu jalan kedua dengan --buka-data-uji."""
        self.assertEqual(self._jalan(), 0)
        return self._jalan(buka_data_uji=True, **ubah)

    def test_jalan_pertama_tidak_membuka_data_uji(self):
        with mock.patch.object(utama.data_uji, "muat_terkunci",
                               side_effect=AssertionError("data uji dibaca")):
            self.assertEqual(self._jalan(), 0)
        self.assertEqual(beku.status(self.jalur), beku.BELUM)
        self.assertFalse(self.jalur.beku.exists())
        self.assertFalse(self.jalur.log.exists())
        self.assertTrue((self.jalur.gladi / utama.LAPORAN_GLADI).exists())
        teks = (self.jalur.gladi / utama.LAPORAN_GLADI).read_text()
        self.assertIn("GLADI, BUKAN DATA UJI", teks)
        # pekerja hanya menerima event kalibrasi, tanpa label
        self.assertEqual(len(self.masukan_gb), 1)
        for masukan in (*self.masukan_gb, *self.masukan_lstm):
            self.assertEqual({e["split"] for e in masukan["events"]}, {"calib"})
            self.assertTrue(all(b["session_date"] <= "2024-12-31" for b in masukan["bars"]))
        cek = json.loads((self.jalur.gladi / utama.REKON_GLADI).read_text())["cek_gladi"]
        label = next(c for c in cek if c["cek"] == "label kalibrasi")
        self.assertEqual(label["status"], "COCOK")

    def test_cek_gladi_wajib_yang_dilewati_menghentikan_pembukaan(self):
        """Tanpa artefak pemodelan, gladi tidak membuktikan apa pun: data uji tidak boleh dibuka."""
        self.longgar.stop()
        self.addCleanup(self.longgar.start)                 # agar stop() di cleanup tetap sah
        with mock.patch.object(utama.data_uji, "muat_terkunci",
                               side_effect=AssertionError("data uji dibaca")):
            with self.assertRaises(protokol.ProtokolError) as cm:
                self._jalan(buka_data_uji=True)
        self.assertIn("gladi", str(cm.exception))
        self.assertEqual(beku.status(self.jalur), beku.BELUM)
        cek = json.loads((self.jalur.gladi / utama.REKON_GLADI).read_text())["cek_gladi"]
        self.assertTrue(any(c["status"] == gladi.DILEWATI and c["wajib"] for c in cek))
        self.assertFalse(gladi.lolos(cek))
        self.assertTrue(gladi.tanpa_beda(cek))

    def test_log_terpotong_menghentikan_dengan_pesan_jelas(self):
        self.jalur.root.mkdir(parents=True)
        self.jalur.log.write_text('{"peristiwa": "mulai", "waktu": "x"}\n{"peristiwa": "pred')
        with self.assertRaises(ValueError) as cm:
            self._jalan(buka_data_uji=True)
        self.assertIn("baris 2", str(cm.exception))

    def test_segel_gb_yang_sudah_ada_tidak_disegel_ulang(self):
        self.assertEqual(self._jalan(), 0)
        utama.gb_k2.run_kunci_2.assert_not_called()         # verifikasi ada di protokol.cek_segel
        utama.protokol.cek_segel.assert_called()

    def test_pembukaan_ditolak_pada_pemanggilan_yang_baru_menyegel(self):
        """Segel, gladi, dan pembukaan tidak boleh terjadi dalam satu pemanggilan."""
        self.manifest_gb.unlink()
        with mock.patch.object(utama.data_uji, "muat_terkunci",
                               side_effect=AssertionError("data uji dibaca")):
            with self.assertRaises(protokol.ProtokolError) as cm:
                self._jalan(buka_data_uji=True)
        self.assertIn("Kunci-2 GB baru disegel", str(cm.exception))
        utama.gb_k2.run_kunci_2.assert_called_once()
        self.assertEqual(beku.status(self.jalur), beku.BELUM)

    def test_pembukaan_ditolak_tanpa_gladi_sebelumnya(self):
        with mock.patch.object(utama.data_uji, "muat_terkunci",
                               side_effect=AssertionError("data uji dibaca")):
            with self.assertRaises(protokol.ProtokolError) as cm:
                self._jalan(buka_data_uji=True)
        self.assertIn("laporan gladi baru dibuat", str(cm.exception))
        self.assertEqual(beku.status(self.jalur), beku.BELUM)
        self.assertEqual(self._jalan(buka_data_uji=True), 0)    # pemanggilan berikutnya boleh
        self.assertEqual(beku.status(self.jalur), beku.BEKU)

    def test_log_mulai_ditulis_sebelum_data_uji_dibaca(self):
        asli = data_uji.muat_terkunci

        def baca(*a, **kw):
            self.assertEqual(self._peristiwa(), ["mulai"])
            return asli(*a, **kw)

        with mock.patch.object(utama.data_uji, "muat_terkunci", side_effect=baca) as m:
            self.assertEqual(self._dua_jalan(), 0)
        m.assert_called_once()

    def test_sisa_folder_tanpa_log_dianggap_terputus(self):
        self.assertEqual(self._jalan(), 0)
        self.jalur.beku.mkdir(parents=True)                 # sisa pembukaan, log tidak ada
        self.assertEqual(beku.status(self.jalur), beku.TERPUTUS)
        with self.assertRaises(protokol.ProtokolError) as cm:
            self._jalan(buka_data_uji=True)
        self.assertIn("--alasan-ulang", str(cm.exception))

    def test_pembukaan_ulang_dengan_prediksi_berbeda_ditolak_sebelum_label(self):
        label_asli = data_uji.label_uji
        panggilan = []

        def label(data, params):
            if data.split == "test":
                panggilan.append("label")
                if len(panggilan) == 1:
                    raise RuntimeError("gangguan sesudah prediksi")
            return label_asli(data, params)

        with mock.patch.object(utama.eksekusi.data_uji, "label_uji", side_effect=label):
            with self.assertRaises(RuntimeError):
                self._dua_jalan()
            self.assertEqual(self._peristiwa(), ["mulai", "prediksi_selesai", "gagal"])
            with self.assertRaises(protokol.ProtokolError) as cm:      # model "berubah"
                self._jalan(pekerja_gb=uji_sintetis.buat_pekerja("GB", benih="-lain"),
                            buka_data_uji=True, alasan_ulang="coba lagi")
            self.assertIn("sidik", str(cm.exception))
            self.assertEqual(panggilan, ["label"])               # tidak ada pelabelan kedua
            self.assertFalse(self.jalur.beku.exists())
            self.assertEqual(self._jalan(buka_data_uji=True, alasan_ulang="gangguan disk"), 0)
        sidik = [b["sidik"] for b in beku.baca_log(self.jalur) if b["peristiwa"] == "prediksi_selesai"]
        self.assertEqual(len(sidik), 2)
        self.assertEqual(sidik[0], sidik[1])

    def test_git_kotor_menghentikan_sebelum_apa_pun(self):
        with self.assertRaises(protokol.ProtokolError):
            self._jalan(git={"commit": "x", "ada_perubahan_belum_commit": True}, buka_data_uji=True)
        self.assertFalse(self.jalur.root.exists())
        self.assertEqual(self.masukan_gb, [])

    def test_gladi_gagal_menghentikan_sebelum_data_uji(self):
        p = self.rp.data / "labels_calib.csv"
        p.write_text(p.read_text().replace("Reversal", "Netral", 1))
        with mock.patch.object(utama.data_uji, "muat_terkunci",
                               side_effect=AssertionError("data uji dibaca")):
            with self.assertRaises(protokol.ProtokolError) as cm:
                self._jalan(buka_data_uji=True)
        self.assertIn("gladi", str(cm.exception))
        self.assertEqual(beku.status(self.jalur), beku.BELUM)

    def test_jalan_kedua_membekukan_lalu_melaporkan(self):
        label_asli = data_uji.label_uji

        def label_sesudah_sidik(data, params):
            if data.split == "test":                 # sidik prediksi harus sudah tercatat
                self.assertEqual(self._peristiwa(), ["mulai", "prediksi_selesai"])
            return label_asli(data, params)

        with mock.patch.object(utama.eksekusi.data_uji, "label_uji", side_effect=label_sesudah_sidik):
            self.assertEqual(self._dua_jalan(), 0)
        self.assertEqual(self._peristiwa(), ["mulai", "prediksi_selesai", "beku", "evaluasi"])
        self.assertEqual(beku.status(self.jalur), beku.BEKU)

        n_valid = len(self.info["valid"])
        rows, ringkasan, manifest = beku.muat_beku(self.jalur)
        self.assertEqual(len(rows), n_valid - 1)                 # satu event terpotong akhir data
        self.assertEqual(ringkasan["n_event_semua"], self.info["n_semua"])
        self.assertEqual(ringkasan["n_event_valid"], n_valid)
        self.assertEqual([d["alasan"] for d in ringkasan["dikeluarkan"]], [data_uji.PURGE_DATA])
        self.assertEqual({r["session_date"][:4] for r in rows}, {"2025"})
        self.assertEqual(stat.S_IMODE((self.jalur.beku / beku.PREDIKSI).stat().st_mode), 0o444)
        self.assertEqual(set(manifest[segel.KUNCI_BERKAS]),
                         {beku.PREDIKSI, beku.LABEL, beku.FITUR_GB, beku.SHAP_GB, beku.RINGKASAN})
        log = beku.baca_log(self.jalur)
        self.assertEqual(log[0]["commit"], GIT)
        self.assertEqual(log[1]["sidik"], ringkasan["sidik_prediksi_sebelum_label"])
        self.assertEqual(manifest["sidik_prediksi_sebelum_label"], log[1]["sidik"])

        # pekerja: panggilan kedua adalah data uji, tanpa label atau R di masukan mana pun
        uji_gb, uji_lstm = self.masukan_gb[-1], self.masukan_lstm[-1]
        self.assertEqual(set(uji_gb), {"events", "bars", "segel_dir", "fitur_dev"})
        self.assertEqual(set(uji_lstm), {"events", "bars", "segel_dir", "theta"})
        self.assertEqual(len(uji_gb["events"]), n_valid)
        self.assertEqual({e["split"] for e in uji_gb["events"]}, {"test"})
        terlarang = {"label", "R_rev", "R_cont", "barrier_bar_offset", "close_T"}
        self.assertFalse(terlarang & set(uji_gb["bars"][0]))
        for masukan in (uji_gb, uji_lstm):                   # hanya kolom yang dibaca kode fitur
            self.assertTrue(all(set(e) == set(eksekusi.KOLOM_EVENT) for e in masukan["events"]))
        self.assertNotIn("is_valid", eksekusi.KOLOM_EVENT)
        self.assertFalse(terlarang & set(eksekusi.KOLOM_EVENT))

        teks = (self.jalur.evaluasi / utama.LAPORAN).read_text()
        for bagian in ("Ringkasan putusan", "Tabel R1-1", "Tabel R1-2", "Tabel R1-3", "Tabel R1-4",
                       "Tabel R2-1 (GB)", "Tabel R2-1 (LSTM)", "Tabel R2-2", "Tabel R2-3",
                       "Tabel R2-4", "Tabel R2-5", "GB dan LSTM berdampingan", "Lampiran audit",
                       "Commit kode: `c0ffee`"):
            self.assertIn(bagian, teks)
        self.assertNotIn("GLADI", teks)
        rekon = json.loads((self.jalur.evaluasi / utama.REKON).read_text())
        self.assertEqual(rekon["hasil"]["n"], n_valid - 1)
        self.assertEqual(set(rekon["hasil"]["rq1"]["model"]), {"GB", "LSTM"})
        # putusan di laporan = putusan di rekonsiliasi
        for M in ("GB", "LSTM"):
            putusan = rekon["hasil"]["rq1"]["model"][M]["putusan"]
            self.assertIn(f"| **{M}** | **{putusan}** |", teks)
            self.assertIn(f"| **Putusan RQ1, {M}** |", teks)

    def test_jalan_ketiga_tidak_menghitung_ulang_prediksi(self):
        self.assertEqual(self._dua_jalan(), 0)
        manifest = json.loads((self.jalur.beku / beku.MANIFEST_NAME).read_text())

        def dilarang(masukan):
            raise AssertionError("prediksi dihitung ulang")

        for bendera in (False, True):
            self.assertEqual(self._jalan(pekerja_gb=dilarang, pekerja_lstm=dilarang,
                                         buka_data_uji=bendera), 0)
        self.assertEqual(json.loads((self.jalur.beku / beku.MANIFEST_NAME).read_text()), manifest)
        self.assertEqual(self._peristiwa(),
                         ["mulai", "prediksi_selesai", "beku", "evaluasi", "evaluasi", "evaluasi"])

    def test_berkas_beku_diubah_terdeteksi(self):
        self.assertEqual(self._dua_jalan(), 0)
        p = self.jalur.beku / beku.PREDIKSI
        os.chmod(self.jalur.beku, stat.S_IRWXU)
        os.chmod(p, stat.S_IRWXU)
        p.write_text(p.read_text().replace("Reversal", "Netral", 1))
        with self.assertRaises(segel.SegelError):
            self._jalan()

    def test_pembukaan_terputus_butuh_alasan_tertulis(self):
        def gagal_di_uji(masukan):
            return any(e["split"] == "test" for e in masukan["events"])

        rusak = uji_sintetis.buat_pekerja("LSTM", gagal_bila=gagal_di_uji)
        self.assertEqual(self._jalan(), 0)
        with self.assertRaises(RuntimeError):
            self._jalan(pekerja_lstm=rusak, buka_data_uji=True)
        self.assertEqual(self._peristiwa(), ["mulai", "gagal"])
        self.assertEqual(beku.status(self.jalur), beku.TERPUTUS)
        self.assertFalse(self.jalur.beku.exists())               # tidak ada segel setengah jadi
        with self.assertRaises(protokol.ProtokolError) as cm:
            self._jalan(buka_data_uji=True)
        self.assertIn("--alasan-ulang", str(cm.exception))
        self.assertEqual(self._jalan(), 0)                       # tanpa bendera tetap hanya gladi
        self.assertEqual(self._jalan(buka_data_uji=True, alasan_ulang="pekerja LSTM diperbaiki"), 0)
        mulai = [b for b in beku.baca_log(self.jalur) if b["peristiwa"] == "mulai"]
        self.assertEqual([b["alasan_ulang"] for b in mulai], [None, "pekerja LSTM diperbaiki"])
        self.assertEqual(beku.status(self.jalur), beku.BEKU)

    def test_mode_gladi_tidak_butuh_git_bersih_dan_tidak_menyentuh_kunci(self):
        with mock.patch.object(utama.protokol, "cek_kunci_uji",
                               side_effect=AssertionError("kunci uji disentuh")):
            self.assertEqual(self._jalan(git={"commit": "x", "ada_perubahan_belum_commit": True},
                                         gladi=True), 0)
        utama.gb_k2.run_kunci_2.assert_not_called()               # gladi tidak membuat segel
        self.assertFalse(self.jalur.log.exists())


class TestGladiLolos(unittest.TestCase):
    def _cek(self, status, wajib=True):
        return {"cek": "x", "status": status, "keterangan": "", "wajib": wajib}

    def test_aturan_lolos(self):
        cocok, dekat = self._cek(gladi.COCOK), self._cek(gladi.DEKAT)
        self.assertTrue(gladi.lolos([cocok, dekat]))
        self.assertTrue(gladi.lolos([cocok, self._cek(gladi.DILEWATI, wajib=False)]))
        self.assertFalse(gladi.lolos([cocok, self._cek(gladi.DILEWATI)]))
        self.assertFalse(gladi.lolos([cocok, self._cek(gladi.BEDA, wajib=False)]))
        self.assertIn("DILEWATI", gladi.ringkas([self._cek(gladi.DILEWATI)]))

    def test_hanya_cek_bootstrap_yang_tidak_wajib(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_gb = utama.gb_jalur.model_paths(CFG, tmp)
            p_lstm = utama.lstm_jalur.model_paths(CFG, tmp)
            h = {"rq1": {}, "rq2": {}, "parameter": {}}
            cek = gladi.cocokkan_evaluasi(h, p_gb, p_lstm, Path(tmp) / "tesis")
        self.assertEqual([c["status"] for c in cek], [gladi.DILEWATI] * 3)
        self.assertEqual([c["wajib"] for c in cek], [True, True, False])


class TestCli(unittest.TestCase):
    def test_gladi_dan_buka_tidak_boleh_bersama(self):
        with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            utama.main(["jalankan", "--config", str(ROOT / "configs" / "tesis.json"), "--gladi",
                        "--buka-data-uji"])

    def test_pilihan_pengalih_ditolak_bersama_buka_data_uji(self):
        dasar = ["jalankan", "--config", str(ROOT / "configs" / "tesis.json"), "--buka-data-uji"]
        for tambahan in (["--tanpa-acuan"], ["--kunci-dir", "/tmp/x"], ["--reference", "/tmp/y.json"]):
            with self.subTest(pilihan=tambahan[0]):
                with mock.patch("sys.stderr", io.StringIO()) as err, \
                        mock.patch.object(utama, "jalankan",
                                          side_effect=AssertionError("tidak boleh berjalan")):
                    self.assertEqual(utama.main(dasar + tambahan), 1)
                self.assertIn(tambahan[0], err.getvalue())

    def test_galat_menjadi_kode_keluar_1(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("sys.stderr", io.StringIO()) as err:
            kode = utama.main(["jalankan", "--config", str(ROOT / "configs" / "tesis.json"),
                               "--runs-dir", tmp, "--tanpa-acuan"])
        self.assertEqual(kode, 1)
        self.assertIn("[galat]", err.getvalue())

    def test_segel_ketetapan_ditolak_sesudah_kunci_2_gb(self):
        with tempfile.TemporaryDirectory() as tmp:
            kunci = Path(tmp) / "kunci_1"
            shutil.copytree(KUNCI_DIR, kunci)
            sebelum = (kunci / protokol.MANIFEST_KUNCI_1).read_text()
            (Path(tmp) / "tesis" / "model" / "gradient_boosting" / "kunci_2").mkdir(parents=True)
            args = ["segel-ketetapan", "--config", str(ROOT / "configs" / "tesis.json"),
                    "--runs-dir", tmp, "--kunci-dir", str(kunci)]
            with mock.patch("sys.stderr", io.StringIO()):
                self.assertEqual(utama.main(args), 1)
            self.assertEqual((kunci / protokol.MANIFEST_KUNCI_1).read_text(), sebelum)


RUNS_GLADI = os.environ.get("PDHL_RUNS_GLADI")
ADA_PEKERJA = all(os.environ.get(v) for v in ("PDHL_PYTHON_GB", "PDHL_PYTHON_LSTM"))


@unittest.skipUnless(RUNS_GLADI and ADA_PEKERJA,
                     "gladi data asli: setel PDHL_RUNS_GLADI (salinan runs/ tanpa kunci_uji, "
                     "Kunci-2 GB sudah disegel), PDHL_PYTHON_GB, dan PDHL_PYTHON_LSTM")
class TestGladiDataAsli(unittest.TestCase):
    """Model beku yang dimuat dari segel harus mereproduksi artefak kalibrasi 2024."""

    def test_gladi_mereproduksi_artefak_pemodelan(self):
        self.assertEqual(utama.main(["jalankan", "--gladi", "--config",
                                     str(ROOT / "configs" / "tesis.json"),
                                     "--runs-dir", RUNS_GLADI]), 0)
        jalur = beku.jalur_uji(CFG, RUNS_GLADI)
        cek = json.loads((jalur.gladi / utama.REKON_GLADI).read_text())["cek_gladi"]
        self.assertEqual(len(cek), 8)
        self.assertEqual({c["status"] for c in cek}, {"COCOK"}, cek)
        self.assertFalse(jalur.log.exists())                     # gladi tidak membuka data uji


if __name__ == "__main__":
    unittest.main()
