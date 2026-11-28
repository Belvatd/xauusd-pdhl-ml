"""Tes protokol pembukaan data uji: manifest Kunci-1, git, segel, kunci uji, izin, dan label."""
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import uji_sintetis  # noqa: E402
from model import segel  # noqa: E402
from model.evaluasi_uji import _pekerja_gb, _pekerja_lstm, data_uji, pekerja, protokol  # noqa: E402
from model.gradient_boosting import walk_forward as wf  # noqa: E402
from model.lstm import keputusan as lstm_kep  # noqa: E402
from pdhl_data import common, labels  # noqa: E402
from pdhl_data.config import load_config  # noqa: E402
from pdhl_data.pipeline import run_paths  # noqa: E402

KUNCI_DIR = ROOT / "configs" / "kunci_1"
CFG = load_config(ROOT / "configs" / "tesis.json")
LABEL = {k: CFG["label"][k] for k in ("a", "b", "T", "k")}


def bersihkan(root):
    """Hapus folder sementara yang berisi segel hanya-baca."""
    for p in [Path(root), *Path(root).rglob("*")]:
        if p.exists() and not p.is_symlink():
            os.chmod(p, stat.S_IRWXU)
    shutil.rmtree(root, ignore_errors=True)


def salin_kunci(tmp):
    dst = Path(tmp) / "kunci_1"
    shutil.copytree(KUNCI_DIR, dst)
    return dst


class TestKunci1(unittest.TestCase):
    def test_kunci_1_repo_cocok(self):
        r = protokol.cek_kunci_1(KUNCI_DIR)
        self.assertEqual(list(r["manifest"]), [protokol.MANIFEST_KUNCI_1])
        self.assertEqual(set(r["berkas"]), set(protokol.BERKAS_KUNCI_1))
        self.assertEqual({p.name for p in KUNCI_DIR.iterdir()},
                         {*protokol.BERKAS_KUNCI_1, protokol.MANIFEST_KUNCI_1})
        ketetapan = r["ketetapan"]
        self.assertEqual(ketetapan["model_dievaluasi"], ["GB", "LSTM"])
        self.assertEqual(ketetapan["konvensi"]["spread_gambar_r_kumulatif"], [0.0, 0.25])

    def test_pengecualian_hash_events_sesuai_kode_sekarang(self):
        ketetapan = protokol.cek_kunci_1(KUNCI_DIR)["ketetapan"]
        pk = ketetapan["pengecualian_hash_skrip_kunci_uji"]
        self.assertEqual(list(pk), ["pdhl_data/events.py"])
        self.assertEqual(pk["pdhl_data/events.py"]["kini"],
                         common.sha256_file(ROOT / "src" / "pdhl_data" / "events.py"))

    def test_berkas_berubah_ditolak(self):
        with tempfile.TemporaryDirectory() as tmp:
            for nama in protokol.BERKAS_KUNCI_1:
                with self.subTest(berkas=nama):
                    d = salin_kunci(Path(tmp) / nama)
                    (d / nama).write_text((d / nama).read_text() + "\n")
                    with self.assertRaises(protokol.ProtokolError):
                        protokol.cek_kunci_1(d)

    def test_manifest_hilang_atau_tidak_lengkap_ditolak(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = salin_kunci(Path(tmp) / "a")
            (d / protokol.MANIFEST_KUNCI_1).unlink()
            with self.assertRaises(protokol.ProtokolError):
                protokol.cek_kunci_1(d)
            d = salin_kunci(Path(tmp) / "b")
            m = d / protokol.MANIFEST_KUNCI_1
            raw = json.loads(m.read_text())
            raw["sha256"].pop(protokol.EKSEKUSI_JSON)
            m.write_text(json.dumps(raw))
            with self.assertRaises(protokol.ProtokolError):
                protokol.cek_kunci_1(d)

    def test_manifest_bisa_ditulis_ulang_sesudah_suntingan(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = salin_kunci(tmp)
            p = d / protokol.EKSEKUSI_JSON
            raw = json.loads(p.read_text())
            raw["konvensi"]["spread_gambar_r_kumulatif"] = [0.0, 0.5]
            p.write_text(json.dumps(raw))
            with self.assertRaises(protokol.ProtokolError):
                protokol.cek_kunci_1(d)
            protokol.tulis_manifest_kunci_1(d, "2026-11-29T00:00:00+00:00")
            r = protokol.cek_kunci_1(d)
            self.assertEqual(r["ketetapan"]["konvensi"]["spread_gambar_r_kumulatif"], [0.0, 0.5])
            (d / "kunci_1_fitur.json").unlink()
            with self.assertRaises(protokol.ProtokolError):
                protokol.tulis_manifest_kunci_1(d, "2026-11-29T00:00:00+00:00")

    def test_ketetapan_eksekusi_tidak_lengkap_ditolak(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = salin_kunci(tmp)
            p = d / protokol.EKSEKUSI_JSON
            raw = json.loads(p.read_text())
            raw["model_dievaluasi"] = ["GB"]
            p.write_text(json.dumps(raw))
            with self.assertRaises(protokol.ProtokolError) as cm:
                protokol.muat_ketetapan_eksekusi(p)
            self.assertIn("model_dievaluasi", str(cm.exception))


class TestGitDanSegel(unittest.TestCase):
    def test_git_kotor_atau_tidak_ada_ditolak(self):
        bersih = {"commit": "abc", "ada_perubahan_belum_commit": False}
        self.assertEqual(protokol.cek_git(bersih), bersih)
        for info in (None, {"commit": "abc", "ada_perubahan_belum_commit": True}):
            with self.subTest(info=info), self.assertRaises(protokol.ProtokolError):
                protokol.cek_git(info)

    def test_info_git_mencakup_acuan_dan_pyproject(self):
        self.assertEqual(protokol.JALUR_GIT, ("src", "configs", "references", "pyproject.toml"))
        info = protokol.info_git()
        self.assertEqual(set(info), {"commit", "ada_perubahan_belum_commit"})
        self.assertEqual(len(info["commit"]), 40)

    def _param(self, **ubah):
        dasar = {"kunci_1_label": dict(LABEL),
                 "aturan_keputusan": {"delta_utama": 0.1, "delta_grid": [0.0, 0.1, 0.2, 0.3],
                                      "n_netral_dev": 385, "m_rev": 0.5626710944392209,
                                      "m_cont": -0.28133554721870135},
                 "pembanding_akhir_dev": json.loads(json.dumps(uji_sintetis.PEMBANDING))}
        for kunci, nilai in ubah.items():
            a, b = kunci.split(".")
            dasar[a][b] = nilai
        return dasar

    def test_segel_konsisten_dengan_selisih_bit_terakhir_m(self):
        """m_rev GB (Python 3.10) dan LSTM (3.13) berbeda di bit terakhir; itu diterima."""
        protokol.cek_konsistensi_segel(self._param(), self._param(**{
            "aturan_keputusan.m_rev": 0.5626710944392207,
            "aturan_keputusan.m_cont": -0.2813355472187013}))

    def test_segel_tidak_konsisten_ditolak(self):
        beda_b0 = json.loads(json.dumps(uji_sintetis.PEMBANDING["B0"]))
        beda_b0["peluang"]["Reversal"] += 1e-12
        for ubah in ({"aturan_keputusan.delta_utama": 0.2}, {"aturan_keputusan.m_rev": 0.56},
                     {"aturan_keputusan.delta_grid": [0.0, 0.1]}, {"kunci_1_label.T": 12},
                     {"pembanding_akhir_dev.B0": beda_b0}):
            with self.subTest(ubah=ubah), self.assertRaises(protokol.ProtokolError):
                protokol.cek_konsistensi_segel(self._param(), self._param(**ubah))


class TestKunciUjiDanIzin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(bersihkan, self.tmp)
        self.rp = run_paths(CFG, self.tmp)
        self.info = uji_sintetis.tulis_run(self.rp, CFG)
        self.ketetapan = protokol.cek_kunci_1(KUNCI_DIR)["ketetapan"]

    def test_kunci_uji_utuh_diterima_tanpa_mengurai_isi(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        self.assertEqual(ku["event_uji"]["valid"], len(self.info["valid"]))
        self.assertEqual(set(ku["berkas"]), set(protokol.BERKAS_UJI))
        self.assertEqual(ku["pengecualian_skrip"], self.ketetapan["pengecualian_hash_skrip_kunci_uji"])

    def test_acuan_reproduksi_dicocokkan(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        cocok = {"files": {f"kunci_uji/{n}": h for n, h in ku["berkas"].items()}}
        protokol.cek_kunci_uji(CFG, self.rp, cocok, self.ketetapan)
        cocok["files"]["kunci_uji/bars_test.csv"] = "0" * 64
        with self.assertRaises(protokol.ProtokolError):
            protokol.cek_kunci_uji(CFG, self.rp, cocok, self.ketetapan)

    def test_berkas_uji_berubah_ditolak(self):
        p = self.rp.lock / "events_test.csv"
        os.chmod(self.rp.lock, stat.S_IRWXU)
        os.chmod(p, stat.S_IRWXU)
        p.write_text(p.read_text() + "x")
        with self.assertRaises(protokol.ProtokolError):
            protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)

    def test_berkas_asing_di_kunci_ditolak(self):
        os.chmod(self.rp.lock, stat.S_IRWXU)
        (self.rp.lock / "catatan.txt").write_text("x")
        with self.assertRaises(protokol.ProtokolError):
            protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)

    def test_data_pemodelan_berubah_ditolak(self):
        p = self.rp.data / "events_calib.csv"
        p.write_text(p.read_text() + "\n")
        with self.assertRaises(protokol.ProtokolError):
            protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)

    def test_hash_skrip_di_luar_pengecualian_ditolak(self):
        ketetapan = {**self.ketetapan, "pengecualian_hash_skrip_kunci_uji": {}}
        with self.assertRaises(protokol.ProtokolError) as cm:
            protokol.cek_kunci_uji(CFG, self.rp, None, ketetapan)
        self.assertIn("pdhl_data/events.py", str(cm.exception))

    def test_izin_hanya_dengan_bendera(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        for nilai in (False, None, "ya", 1):
            with self.subTest(nilai=nilai), self.assertRaises(protokol.ProtokolError):
                protokol.terbitkan_izin(self.rp, ku, buka_data_uji=nilai)
        izin = protokol.terbitkan_izin(self.rp, ku, buka_data_uji=True)
        self.assertTrue(izin.sah)

    def test_muat_terkunci_menolak_tanpa_izin_sah(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        palsu = protokol.Izin(lock_dir=self.rp.lock, berkas_sha256=ku["berkas"])
        for izin in (None, palsu, "izin"):
            with self.subTest(izin=izin), self.assertRaises(common.TestDataLeak):
                data_uji.muat_terkunci(izin, self.rp.data, LABEL, ku["event_uji"])

    def test_loader_pemodelan_tetap_menolak_kunci_uji(self):
        with self.assertRaises(common.TestDataLeak):
            common.load_model_csv(self.rp.lock / "events_test.csv")

    def test_muat_terkunci_dengan_izin(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        izin = protokol.terbitkan_izin(self.rp, ku, buka_data_uji=True)
        data = data_uji.muat_terkunci(izin, self.rp.data, LABEL, ku["event_uji"])
        self.assertEqual(data.split, "test")
        self.assertEqual(len(data.events), len(self.info["valid"]))
        self.assertEqual(data.n_event_semua, self.info["n_semua"])
        self.assertEqual([int(b["bar_idx"]) for b in data.bars], list(range(len(data.bars))))
        self.assertTrue(all(e["is_valid"] == "true" for e in data.events))

    def test_event_tidak_sesuai_manifest_ditolak(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        izin = protokol.terbitkan_izin(self.rp, ku, buka_data_uji=True)
        salah = {**ku["event_uji"], "valid": ku["event_uji"]["valid"] + 1}
        with self.assertRaises(ValueError):
            data_uji.muat_terkunci(izin, self.rp.data, LABEL, salah)

    def test_berkas_berubah_sesudah_verifikasi_ditolak(self):
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, self.ketetapan)
        izin = protokol.terbitkan_izin(self.rp, {**ku, "berkas": {**ku["berkas"],
                                                                   "bars_test.csv": "0" * 64}},
                                       buka_data_uji=True)
        with self.assertRaises(protokol.ProtokolError):
            data_uji.muat_terkunci(izin, self.rp.data, LABEL, ku["event_uji"])


class TestLabelUji(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(bersihkan, cls.tmp)
        cls.rp = run_paths(CFG, cls.tmp)
        cls.info = uji_sintetis.tulis_run(cls.rp, CFG)

    def test_gladi_mereproduksi_labels_calib_per_teks(self):
        """Alur label uji = alur label pipeline: teks CSV identik dengan labels_calib.csv."""
        data = data_uji.muat_gladi(self.rp.data, LABEL)
        rows, dikeluarkan = data_uji.label_uji(data, LABEL)
        self.assertEqual(dikeluarkan, [])
        self.assertEqual(common.csv_text(rows, data_uji.LABEL_COLS),
                         (self.rp.data / "labels_calib.csv").read_text())
        self.assertEqual({r["label"] for r in rows}, set(common.CLASSES))

    def test_label_uji_sama_dengan_label_event_dan_purge_dilaporkan(self):
        ketetapan = protokol.cek_kunci_1(KUNCI_DIR)["ketetapan"]
        ku = protokol.cek_kunci_uji(CFG, self.rp, None, ketetapan)
        izin = protokol.terbitkan_izin(self.rp, ku, buka_data_uji=True)
        data = data_uji.muat_terkunci(izin, self.rp.data, LABEL, ku["event_uji"])
        rows, dikeluarkan = data_uji.label_uji(data, LABEL)
        self.assertEqual(len(rows) + len(dikeluarkan), len(data.events))
        self.assertEqual([(e["event_id"], e["purge_reason"]) for e in dikeluarkan],
                         [(data.events[-1]["event_id"], data_uji.PURGE_DATA)])
        e, r = data.events[0], rows[0]
        dec = int(e["decision_bar_idx"])
        jendela = [labels._num_bar(b) for b in data.bars[dec + 1: dec + 9]]
        harap = labels.label_event(jendela, float(e["entry_price"]), float(e["atr14_h1"]),
                                   int(e["direction_d"]), 2.0, 1.0, 8)
        self.assertEqual((r["label"], r["R_rev"], r["R_cont"]),
                         (harap["label"], harap["R_rev"], harap["R_cont"]))
        self.assertEqual(r["split"], "test")

    def test_bar_hilang_di_jendela_label_ditolak(self):
        data = data_uji.muat_gladi(self.rp.data, LABEL)
        dec = int(data.events[0]["decision_bar_idx"])
        bars = list(data.bars)
        bars[dec + 2] = {**bars[dec + 2], "missing_before": "true"}
        rusak = data_uji.DataEvaluasi(data.split, data.events[:1], tuple(bars), 1, data.akhir_bagian)
        with self.assertRaises(ValueError):
            data_uji.label_uji(rusak, LABEL)

    def test_jendela_melewati_akhir_bagian_dikeluarkan(self):
        data = data_uji.muat_gladi(self.rp.data, LABEL)
        e = data.events[5]
        awal = data_uji.DataEvaluasi(data.split, (e,), data.bars, 1, "2024-01-01")
        rows, dikeluarkan = data_uji.label_uji(awal, LABEL)
        self.assertEqual(rows, [])
        self.assertEqual(dikeluarkan[0]["purge_reason"], data_uji.PURGE_BAGIAN)

    def test_event_dan_bar_tidak_sah_ditolak(self):
        data = data_uji.muat_gladi(self.rp.data, LABEL)
        with self.assertRaises(ValueError):
            data_uji.cek_bar_kontinu(data.bars[1:])
        with self.assertRaises(ValueError):
            data_uji.cek_event(data.events[:2] + data.events[:1], "calib", LABEL)
        with self.assertRaises(ValueError):
            data_uji.cek_event(data.events[:2], "test", LABEL)
        with self.assertRaises(ValueError):
            data_uji.cek_event([{**data.events[0], "horizon_T": "12"}], "calib", LABEL)


class TestPekerja(unittest.TestCase):
    def test_encode_uji_identik_tanpa_nilai_kosong(self):
        row = {c: "0.5" for c in wf.NUMERIK}
        row.update({"f04_sesi": "London", "f05_hari": "Rabu", "f01_jenis_level": "1"})
        x, kosong = _pekerja_gb.encode_uji(row)
        self.assertEqual(x, wf.encode(row))
        self.assertEqual(kosong, [])

    def test_encode_uji_meneruskan_nilai_kosong_sebagai_nan(self):
        row = {c: "0.5" for c in wf.NUMERIK}
        row.update({"f04_sesi": "Asia", "f05_hari": "Senin", "f06_rezim_volatilitas": "",
                    "f15_pe48": ""})
        with self.assertRaises(ValueError):
            wf.encode(row)                                  # fungsi asli tetap menolak
        x, kosong = _pekerja_gb.encode_uji(row)
        self.assertEqual(kosong, ["f06_rezim_volatilitas", "f15_pe48"])
        kolom = wf.kolom_fitur()
        for i, (nama, v) in enumerate(zip(kolom, x)):
            self.assertEqual(v != v, nama in kosong, nama)   # NaN tepat di kolom yang kosong
        self.assertEqual(len(x), len(kolom))

    def test_encode_uji_tetap_menolak_kategori_tidak_dikenal(self):
        row = {c: "0.5" for c in wf.NUMERIK}
        row.update({"f04_sesi": "Sydney", "f05_hari": "Senin", "f15_pe48": ""})
        with self.assertRaises(ValueError):
            _pekerja_gb.encode_uji(row)

    def test_keputusan_lstm_lewat_pembulatan_csv(self):
        z, tau, m_rev, m_cont = [0.31234567891234, -0.2, 0.05], 1.237549464862852, 0.56, -0.28
        out = _pekerja_lstm.keputusan_event(z, tau, m_rev, m_cont, 2.0, 1.0, [0.0, 0.1])
        p_csv = [float(common.fmt(v)) for v in out["p"]]
        e = lstm_kep.nilai_harapan(*p_csv, m_rev, m_cont, 2.0, 1.0)
        self.assertEqual(tuple(out["E"]), e)
        self.assertEqual(out["rek"], {"0": lstm_kep.putuskan(*e, 0.0), "0.1": lstm_kep.putuskan(*e, 0.1)})
        self.assertAlmostEqual(sum(out["p"]), 1.0)

    def test_lingkungan_harus_sama_dengan_segel(self):
        beku = {"python": "3.10.21", "lightgbm": "4.7.0", "numpy": "2.2.6", "platform": "x"}
        pekerja.cek_lingkungan(beku, {**beku, "platform": "y"}, ("python", "lightgbm", "numpy"))
        with self.assertRaises(RuntimeError) as cm:
            pekerja.cek_lingkungan(beku, {**beku, "lightgbm": "4.8.0"},
                                   ("python", "lightgbm", "numpy"))
        self.assertIn("lightgbm", str(cm.exception))

    def test_pekerja_tanpa_interpreter(self):
        with self.assertRaises(pekerja.PekerjaGagal):
            pekerja.jalankan("GB", None, {})
        with self.assertRaises(pekerja.PekerjaGagal):
            pekerja.jalankan("GB", "/tidak/ada/python", {})

    def test_pekerja_subprocess_pulang_pergi_dan_galat(self):
        """Jalur subprocess sungguhan dengan modul tiruan, di folder yang namanya berspasi."""
        with tempfile.TemporaryDirectory(prefix="folder berspasi ") as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "tiruan.py").write_text(
                "import json, sys\n"
                "m = json.load(open(sys.argv[1], encoding='utf-8'))\n"
                "out = {'gema': m['events'], 'pi': 0.1 + 0.2, 'wajib': m['wajib']}\n"
                "json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'))\n")
            with mock.patch.object(pekerja, "SRC_DIR", src), \
                    mock.patch.dict(pekerja.MODUL, {"LSTM": "tiruan"}):
                out = pekerja.jalankan("LSTM", sys.executable, {"events": [{"a": "1"}], "wajib": 1})
                self.assertEqual(out, {"gema": [{"a": "1"}], "pi": 0.1 + 0.2, "wajib": 1})
                with self.assertRaises(pekerja.PekerjaGagal) as cm:
                    pekerja.jalankan("LSTM", sys.executable, {"events": []})
                self.assertIn("KeyError", str(cm.exception))
                with self.assertRaises(ValueError):          # NaN tidak boleh menyeberang
                    pekerja.jalankan("LSTM", sys.executable, {"events": [float("nan")], "wajib": 1})


class TestSegel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(bersihkan, self.tmp)
        self.dir = Path(self.tmp) / "beku"

    def test_tulis_sekali_hanya_baca_lalu_identik(self):
        isi = {"a.csv": b"x,y\n1,2\n", "b.json": b"{}\n"}
        m, baru = segel.tulis_atau_cek(self.dir, isi, "M.json", {"catatan": "uji"})
        self.assertTrue(baru)
        self.assertEqual(m["catatan"], "uji")
        self.assertEqual(stat.S_IMODE((self.dir / "a.csv").stat().st_mode), 0o444)
        self.assertEqual(stat.S_IMODE(self.dir.stat().st_mode), 0o555)
        m2, baru2 = segel.tulis_atau_cek(self.dir, isi, "M.json", {"catatan": "lain"})
        self.assertFalse(baru2)
        self.assertEqual(m2["dikunci_pada"], m["dikunci_pada"])
        self.assertEqual(m2["catatan"], "uji")              # manifest lama tidak ditimpa

    def test_isi_berbeda_tidak_menimpa(self):
        segel.tulis_atau_cek(self.dir, {"a.csv": b"1\n"}, "M.json", {})
        with self.assertRaises(segel.SegelError):
            segel.tulis_atau_cek(self.dir, {"a.csv": b"2\n"}, "M.json", {})
        self.assertEqual((self.dir / "a.csv").read_bytes(), b"1\n")

    def test_verifikasi_mendeteksi_ubah_hilang_dan_asing(self):
        segel.tulis_atau_cek(self.dir, {"a.csv": b"1\n", "b.csv": b"2\n"}, "M.json", {})
        segel.verifikasi(self.dir, "M.json")
        os.chmod(self.dir, stat.S_IRWXU)
        (self.dir / "asing.txt").write_text("x")
        with self.assertRaises(segel.SegelError):
            segel.verifikasi(self.dir, "M.json")
        (self.dir / "asing.txt").unlink()
        os.chmod(self.dir / "a.csv", stat.S_IRWXU)
        (self.dir / "a.csv").write_bytes(b"9\n")
        with self.assertRaises(segel.SegelError):
            segel.verifikasi(self.dir, "M.json")
        (self.dir / "a.csv").unlink()
        with self.assertRaises(segel.SegelError):
            segel.verifikasi(self.dir, "M.json")

    def test_folder_berisi_tanpa_manifest_ditolak(self):
        self.dir.mkdir()
        (self.dir / "sisa.txt").write_text("x")
        with self.assertRaises(segel.SegelError):
            segel.tulis_atau_cek(self.dir, {"a.csv": b"1\n"}, "M.json", {})
        with self.assertRaises(segel.SegelError):
            segel.verifikasi(self.dir, "M.json")


if __name__ == "__main__":
    unittest.main()
