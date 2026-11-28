"""Pemuat data untuk eksekusi uji dan pelabelan event dengan aturan Kunci-1.

`muat_terkunci` adalah SATU-SATUNYA fungsi di repo yang membaca isi `kunci_uji/`. Ia menolak
bekerja tanpa `protokol.Izin` yang sah, dan mencocokkan SHA-256 byte yang dibacanya dengan manifest
sebelum mengurainya. `muat_gladi` memuat kalibrasi 2024 lewat loader ber-guard untuk gladi.

`label_uji` mengulang lingkar `pdhl_data.labels.label_events` di sekitar fungsi murni `label_event`
(aturan triple barrier, R Tabel 4.3, cek bar keputusan, cek bar hilang, dua cabang purge). Fungsi
asli tidak dipakai langsung karena sengaja menolak data uji; `labels.py` tidak diubah karena
hash-nya tercatat di manifest kunci uji.
"""
import csv
import io
from dataclasses import dataclass

from pdhl_data import common, labels

from . import protokol

LABEL_COLS = labels.LABEL_COLS
PURGE_DATA = "jendela_label_melewati_data_tersedia"
PURGE_BAGIAN = "jendela_label_melewati_akhir_bagian"


@dataclass(frozen=True)
class DataEvaluasi:
    split: str                 # "test" (eksekusi uji) atau "calib" (gladi)
    events: tuple              # event valid, urutan berkas
    bars: tuple                # bar mentah kontinu sejak bar_idx 0 (indeks list = bar_idx)
    n_event_semua: int         # termasuk event tidak valid (hanya data uji yang menyimpannya)
    akhir_bagian: str          # session_date terakhir yang boleh dicapai jendela label


def _urai(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def cek_bar_kontinu(bars):
    if any(int(b["bar_idx"]) != i for i, b in enumerate(bars)):
        raise ValueError("bar harus prefiks bar_idx yang kontinu (indeks list = bar_idx)")


def cek_event(events, split, label_params, harapan=None):
    """Event harus milik `split`, dideteksi dengan k/T Kunci-1, unik, dan (bila ada) sesuai manifest."""
    ids = [e["event_id"] for e in events]
    if len(ids) != len(set(ids)):
        raise ValueError("ada event_id yang muncul lebih dari sekali")
    for e in events:
        if e["split"] != split or common.split_of(e["session_date"]) != split:
            raise ValueError(f"{e['event_id']}: bukan event bagian {split}")
        if int(e["decision_k"]) != label_params["k"] or int(e["horizon_T"]) != label_params["T"]:
            raise ValueError(f"{e['event_id']}: k/T event berbeda dari Kunci-1")
    if harapan is None:
        return
    per_level = {lv: sum(e["level_type"] == lv for e in events) for lv in ("PDH", "PDL")}
    cek = {"jumlah event valid": len(events) == harapan["valid"],
           "jumlah per level": per_level == harapan["valid_per_level"],
           "hash event_id": common.sha256_ids(ids) == harapan["sha256_event_id_valid"]}
    gagal = [nama for nama, ok in cek.items() if not ok]
    if gagal:
        raise ValueError(f"event uji valid tidak sesuai manifest kunci uji: {', '.join(gagal)}")


def muat_terkunci(izin, data_dir, label_params, harapan):
    """Baca data uji. `harapan` = bagian `event_uji` manifest kunci uji (jumlah dan hash ID)."""
    if not isinstance(izin, protokol.Izin) or not izin.sah:
        raise common.TestDataLeak("data uji hanya dibaca dengan izin dari protokol.terbitkan_izin")
    isi = {}
    for nama in ("events_test.csv", "bars_test.csv"):
        raw = (izin.lock_dir / nama).read_bytes()
        if common.sha256_bytes(raw) != izin.berkas_sha256[nama]:
            raise protokol.ProtokolError(f"{nama} berubah sesudah verifikasi kunci uji")
        isi[nama] = _urai(raw)
    bars = common.load_model_csv(data_dir / "bars_devcalib.csv") + isi["bars_test.csv"]
    cek_bar_kontinu(bars)
    semua = isi["events_test.csv"]
    events = [e for e in semua if common.parse_bool(e["is_valid"])]
    cek_event(events, "test", label_params, harapan)
    return DataEvaluasi("test", tuple(events), tuple(bars), len(semua),
                        common.RESEARCH_END.isoformat())


def muat_gladi(data_dir, label_params):
    """Kalibrasi 2024 sebagai pengganti data uji (sudah pernah dilihat; lewat loader ber-guard)."""
    bars = common.load_model_csv(data_dir / "bars_devcalib.csv")
    cek_bar_kontinu(bars)
    events = common.load_model_csv(data_dir / "events_calib.csv")
    cek_event(events, "calib", label_params)
    return DataEvaluasi("calib", tuple(events), tuple(bars), len(events),
                        common.CALIB_END.isoformat())


def label_uji(data, label_params):
    """Label setiap event `data`. Mengembalikan (baris label ber-LABEL_COLS, event yang dikeluarkan)."""
    a, b, T, k = (label_params[key] for key in ("a", "b", "T", "k"))
    bars = data.bars
    rows, dikeluarkan = [], []
    for e in data.events:
        labels._check_decision_bar(e, bars)
        dec = int(e["decision_bar_idx"])
        end = dec + T
        if end >= len(bars):
            dikeluarkan.append({**e, "purge_reason": PURGE_DATA})
            continue
        end_bar = bars[end]
        if end_bar["session_date"] > data.akhir_bagian:
            dikeluarkan.append({**e, "purge_reason": PURGE_BAGIAN})
            continue
        entry, atr = float(e["entry_price"]), float(e["atr14_h1"])
        jendela = bars[dec + 1: end + 1]
        if any(common.parse_bool(w["missing_before"]) for w in jendela):
            raise ValueError(f"{e['event_id']}: ada bar hilang di jendela label (cek data_gap)")
        res = labels.label_event([labels._num_bar(w) for w in jendela], entry, atr,
                                 int(e["direction_d"]), a, b, T)
        off = res["barrier_bar_offset"]
        rows.append({
            **{c: e[c] for c in ("event_id", "split", "session_date", "level_type", "direction_d",
                                 "decision_bar_idx", "decision_ts_ny")},
            "entry_price": entry, "atr14_h1": atr, "a": a, "b": b, "T": T, "k": k, **res,
            "barrier_ts_ny": jendela[off - 1]["ts_ny"] if off else None,
            "label_end_bar_idx": end, "label_end_session_date": end_bar["session_date"],
            "label_crosses_year": end_bar["session_date"][:4] != e["session_date"][:4],
        })
    return rows, dikeluarkan
