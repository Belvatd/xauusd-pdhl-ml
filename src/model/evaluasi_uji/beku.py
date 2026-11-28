"""Berkas prediksi beku, log pembukaan, dan aturan sekali jalan.

Keluaran eksekusi uji berada di `runs/<nama>/eksekusi_uji/`:

    log_pembukaan.jsonl   catatan tambah-saja: setiap pembukaan, pembekuan, evaluasi ulang, kegagalan
    beku/                 hanya-baca, disegel `MANIFEST_EKSEKUSI_UJI.json`:
        prediksi_uji_beku.csv   satu baris per event: peluang GB, LSTM, B0, B1; nilai harapan;
                                rekomendasi SM (setiap δ), S0, S1; label; R; ATR
        label_uji.csv           label lengkap (kolom sama dengan labels_<split>.csv)
        fitur_uji_gb.csv        15 fitur GB per event
        shap_uji_gb.csv         nilai SHAP per event, kelas, dan kolom fitur (skor mentah)
        ringkasan_eksekusi.json jumlah event, nilai kosong, lingkungan, hash segel, SHAP dev
    evaluasi/             laporan, rekonsiliasi, dan gambar; boleh dibuat ulang dari `beku/`
    gladi/                keluaran gladi kalibrasi 2024 (bukan data uji)

Aturan sekali jalan (docs/KETETAPAN_PENELITIAN.md §11): bila `beku/` sudah bermanifest, prediksi tidak pernah
dihitung ulang. Seluruh evaluasi hanya membaca berkas beku.
"""
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

from pdhl_data import common
from pdhl_data.common import CLASSES

from .. import segel
from . import bootstrap
from .metrik_strategi import ABSTAIN

MANIFEST_NAME = "MANIFEST_EKSEKUSI_UJI.json"
PREDIKSI, LABEL, FITUR_GB, SHAP_GB = ("prediksi_uji_beku.csv", "label_uji.csv", "fitur_uji_gb.csv",
                                      "shap_uji_gb.csv")
RINGKASAN = "ringkasan_eksekusi.json"
MODEL = ("gb", "lstm")
SINGKAT = {"Reversal": "rev", "Continuation": "cont", "Netral": "net"}
BELUM, BEKU, TERPUTUS = "belum dibuka", "beku", "terputus"


@dataclass(frozen=True)
class JalurUji:
    run_root: Path             # runs/<config>

    @property
    def root(self):
        return self.run_root / "eksekusi_uji"

    @property
    def beku(self):
        return self.root / "beku"

    @property
    def evaluasi(self):
        return self.root / "evaluasi"

    @property
    def gladi(self):
        return self.root / "gladi"

    @property
    def log(self):
        return self.root / "log_pembukaan.jsonl"


def jalur_uji(cfg, runs_dir):
    return JalurUji(Path(runs_dir).resolve() / cfg["name"])


# ---------------------------------------------------------------- log pembukaan
def catat(jalur, peristiwa, **isi):
    """Tambahkan satu baris ke log pembukaan (tidak pernah menimpa baris lama)."""
    jalur.root.mkdir(parents=True, exist_ok=True)
    baris = {"waktu": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
             "peristiwa": peristiwa, **isi}
    with open(jalur.log, "a", encoding="utf-8") as f:
        f.write(json.dumps(baris, ensure_ascii=False, sort_keys=True) + "\n")
    return baris


def baca_log(jalur):
    if not jalur.log.exists():
        return []
    out = []
    for no, baris in enumerate(jalur.log.read_text(encoding="utf-8").splitlines(), start=1):
        if not baris.strip():
            continue
        try:
            out.append(json.loads(baris))
        except json.JSONDecodeError as exc:
            # Log adalah jejak audit: baris rusak tidak dilewati diam-diam.
            raise ValueError(f"{jalur.log} baris {no} bukan JSON yang utuh (penulisan terputus?). "
                             "Periksa log secara manual sebelum melanjutkan.") from exc
    return out


def status(jalur):
    """`beku` bila sudah bermanifest; `terputus` bila pernah dibuka tetapi tidak sampai beku.

    Sisa folder `beku/`, `beku.tmp/`, atau `evaluasi/` tanpa manifest juga dianggap terputus,
    walaupun log tidak mencatat pembukaan (misalnya log terhapus)."""
    if (jalur.beku / MANIFEST_NAME).exists():
        return BEKU
    sisa = any(p.exists() for p in (jalur.beku, jalur.beku.with_name(jalur.beku.name + ".tmp"),
                                    jalur.evaluasi))
    return TERPUTUS if sisa or any(b["peristiwa"] == "mulai" for b in baca_log(jalur)) else BELUM


# ---------------------------------------------------------------- perakitan baris prediksi
def kolom_prediksi(delta_grid):
    kol = ["event_id", "session_date", "minggu", "decision_ts_ny", "level_type", "direction_d",
           "atr14_h1", "label", "barrier_bar_offset", "R_rev", "R_cont", "f13_wick_penolakan",
           "b1_terpenuhi"]
    kol += [f"{b}_p_{SINGKAT[k]}" for b in ("b0", "b1") for k in CLASSES]
    for m in MODEL:
        kol += [f"{m}_z_{SINGKAT[k]}" for k in CLASSES] + [f"{m}_p_{SINGKAT[k]}" for k in CLASSES]
        kol += [f"{m}_E_rev", f"{m}_E_cont"] + [f"{m}_rek_{d:g}" for d in delta_grid]
    return kol + ["s0_rek", "s1_rek"]


def _peluang_pembanding(pembanding, b1):
    sel = pembanding["B1"]["terpenuhi" if b1 else "tidak_terpenuhi"]
    return ([pembanding["B0"]["peluang"][k] for k in CLASSES], [sel["peluang"][k] for k in CLASSES])


def rakit(label_rows, gb, lstm, pembanding, delta_grid):
    """Gabungkan label dan keluaran kedua pekerja per event; tolak ketidaksejajaran.

    `gb`/`lstm` = keluaran pekerja (boleh memuat event yang dikeluarkan saat pelabelan; yang dirakit
    hanya event berlabel). f13 dan flag B1 kedua jalur harus sama."""
    per_gb = {e["event_id"]: e for e in gb["events"]}
    per_lstm = {e["event_id"]: e for e in lstm["events"]}
    if set(per_gb) != set(per_lstm):
        raise ValueError("himpunan event pekerja GB dan LSTM berbeda")
    rows = []
    for lab in label_rows:
        eid = lab["event_id"]
        if eid not in per_gb:
            raise ValueError(f"{eid}: berlabel tetapi tidak punya prediksi")
        g, s = per_gb[eid], per_lstm[eid]
        f13, b1 = float(g["fitur"]["f13_wick_penolakan"]), common.parse_bool(g["fitur"]["b1_terpenuhi"])
        if b1 != s["b1"] or common.fmt(float(s["f13"])) != common.fmt(f13):
            raise ValueError(f"{eid}: f13/aturan B1 jalur GB dan LSTM berbeda")
        p_b0, p_b1 = _peluang_pembanding(pembanding, b1)
        row = {"event_id": eid, "session_date": lab["session_date"],
               "minggu": bootstrap.week_start(lab["session_date"]),
               "decision_ts_ny": lab["decision_ts_ny"], "level_type": lab["level_type"],
               "direction_d": lab["direction_d"], "atr14_h1": lab["atr14_h1"],
               "label": lab["label"], "barrier_bar_offset": lab["barrier_bar_offset"],
               "R_rev": lab["R_rev"], "R_cont": lab["R_cont"], "f13_wick_penolakan": f13,
               "b1_terpenuhi": b1, "s0_rek": "Reversal", "s1_rek": "Reversal" if b1 else ABSTAIN}
        for nama, p in (("b0", p_b0), ("b1", p_b1)):
            row.update({f"{nama}_p_{SINGKAT[k]}": p[j] for j, k in enumerate(CLASSES)})
        for m, ev in (("gb", g), ("lstm", s)):
            row.update({f"{m}_z_{SINGKAT[k]}": ev["z"][j] for j, k in enumerate(CLASSES)})
            row.update({f"{m}_p_{SINGKAT[k]}": ev["p"][j] for j, k in enumerate(CLASSES)})
            row.update({f"{m}_E_rev": ev["E"][0], f"{m}_E_cont": ev["E"][1]})
            row.update({f"{m}_rek_{d:g}": ev["rek"][f"{d:g}"] for d in delta_grid})
        rows.append(row)
    return rows


def teks_shap(label_rows, gb):
    """CSV panjang: event_id, kelas, lalu satu kolom per kolom fitur + `dasar`."""
    kolom = gb["kolom_shap"]
    per = {e["event_id"]: e for e in gb["events"]}
    rows = [{"event_id": lab["event_id"], "kelas": k, **dict(zip(kolom, per[lab["event_id"]]["shap"][j]))}
            for lab in label_rows for j, k in enumerate(CLASSES)]
    return common.csv_text(rows, ["event_id", "kelas", *kolom])


# ---------------------------------------------------------------- pembekuan
def bekukan(jalur, berkas_teks, info):
    """Tulis `beku/` sekali (hanya-baca + manifest). Mengembalikan (manifest, baru)."""
    files = {nama: teks.encode("utf-8") for nama, teks in berkas_teks.items()}
    return segel.tulis_atau_cek(jalur.beku, files, MANIFEST_NAME, info)


def muat_beku(jalur):
    """Verifikasi segel `beku/`, lalu kembalikan (baris prediksi, ringkasan, manifest)."""
    manifest = segel.verifikasi(jalur.beku, MANIFEST_NAME)
    rows = common.read_csv(jalur.beku / PREDIKSI)       # bukan load_model_csv: ini memang data uji
    ringkasan = json.loads((jalur.beku / RINGKASAN).read_text(encoding="utf-8"))
    return rows, ringkasan, manifest
