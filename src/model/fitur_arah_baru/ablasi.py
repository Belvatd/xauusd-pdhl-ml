"""Ablation A vs A+calon dan cek kalibrasi 2024 (RENCANA_SARING_FITUR_ARAH.md Bagian 3 tahap 5).

Aturan sama dengan ablation FVG/MS: tiap himpunan memilih konfigurasi dari kisi GB tesis; calon
membantu bila log loss OOF A+calon < A pada >= 3 dari 5 lipatan. Kolom calon boleh kosong (NaN).
Cek 2024: dilatih di seluruh dev (purging ke 2024), konfigurasi terpilih, tanpa τ.
"""
import csv
import datetime as dt
import json
import math

from model.eksplorasi_fvg.spesifikasi import BLOK_A, KATEGORI
from model.eksplorasi_ms.ablation import daya_beda, putusan
from model.eksplorasi_ms.seleksi import ik_selisih
from model.gradient_boosting import pembanding, walk_forward
from pdhl_data import common
from pdhl_data.common import CLASSES

from model.eksplorasi_ms.ablation import auc  # noqa: E402

TAHUN = walk_forward.TAHUN_VALIDASI


def encode(row, cols, boleh_kosong):
    out = []
    for c in cols:
        v = row[c]
        if c in KATEGORI:
            if v not in KATEGORI[c]:
                raise ValueError(f"{row['event_id']}: {c} kategori tidak dikenal {v!r}")
            out += [1.0 if v == k else 0.0 for k in KATEGORI[c]]
        elif v in ("", None):
            if c not in boleh_kosong:
                raise ValueError(f"{row['event_id']}: {c} kosong")
            out.append(math.nan)
        else:
            x = float(v)
            if not math.isfinite(x):
                raise ValueError(f"{row['event_id']}: {c} tidak berhingga")
            out.append(x)
    return out


def jalankan(base, fitur_rows, cols, cfgs, kunci, pemb, kosong):
    rows = [{**r, "x": encode(f, cols, kosong)} for r, f in zip(base, fitur_rows)]
    oof, _ = walk_forward.walk_forward_model(rows, cfgs, kunci.teknis, TAHUN, kunci.clip)
    skor = walk_forward.skor_konfigurasi(oof, cfgs)
    pil = walk_forward.ringkasan_pemilihan(skor, cfgs, kunci.toleransi_seri)
    cid = pil["terpilih"]["id"]
    oof_t = [r for r in oof if r["konfigurasi"] == cid]
    per_tahun = {y: sum(r["ll"] for r in oof_t if r["tahun_validasi"] == y)
                 / sum(1 for r in oof_t if r["tahun_validasi"] == y) for y in TAHUN}
    return {"terpilih": cid, "cfg": pil["terpilih"], "ll_oof": skor[cid], "per_tahun": per_tahun,
            "banding": walk_forward.banding_pembanding(oof_t, pemb)["gabungan"], "oof": oof_t}


def cek_2024(base_dev, fitur_dev, base_cal, fitur_cal, cols, cfg, kunci, kosong):
    dev = [{**r, "x": encode(f, cols, kosong)} for r, f in zip(base_dev, fitur_dev)]
    latih, _ = pembanding.data_latih(dev, dt.date(2024, 1, 1))
    model = walk_forward.latih_lgbm([r["x"] for r in latih], [CLASSES.index(r["label"]) for r in latih],
                                    cfg, kunci.teknis)
    P = walk_forward.prediksi_lgbm(model, [encode(f, cols, kosong) for f in fitur_cal])
    lab = [r["label"] for r in base_cal]
    ll = [-math.log(min(max(p[CLASSES.index(y)], kunci.clip), 1 - kunci.clip)) for p, y in zip(P, lab)]
    arah = [(p[0] / (p[0] + p[1]), y == "Reversal") for p, y in zip(P, lab) if y != "Netral"]
    return {"log_loss": sum(ll) / len(ll), "ll_event": ll,
            "auc_arah": auc([a for a, _ in arah], [b for _, b in arah]),
            "auc_netral": auc([p[2] for p in P], [y == "Netral" for y in lab])}


def _baca(path):
    """Berkas calon (event_id + kolom, tanpa tanggal). Penjaga data uji: _gabung menuntut event yang
    sama persis dengan berkas blok A, yang dimuat lewat load_model_csv."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _gabung(fitur_ms, calon, kolom):
    per = {r["event_id"]: r for r in calon}
    if set(per) != {r["event_id"] for r in fitur_ms}:
        raise ValueError("event blok A dan berkas calon tidak sama")
    return [{**r, **{c: per[r["event_id"]][c] for c in kolom}} for r in fitur_ms]


def _baca_grup(fa, grup, s):
    """Gabungkan berkas calon beberapa grup (event_id sama) menjadi satu baris per event."""
    out = None
    for g in grup:
        rows = {r["event_id"]: r for r in _baca(fa / f"{g}_{s}.csv")}
        if out is None:
            out = rows
        else:
            if set(rows) != set(out):
                raise ValueError(f"event berkas {g}_{s}.csv tidak sama dengan grup lain")
            out = {k: {**out[k], **rows[k]} for k in out}
    return list(out.values())


def run(runs, grup, kolom, kunci, paths_gb):
    grup = [grup] if isinstance(grup, str) else list(grup)
    ms = runs / "model" / "eksplorasi_ms" / "data"
    fa = runs / "model" / "fitur_arah_baru"
    fitur = {s: _gabung(common.load_model_csv(ms / f"fitur_ms_{s}.csv"),
                        _baca_grup(fa, grup, s), kolom) for s in ("dev", "calib")}
    base = {s: pembanding.gabung(fitur[s], common.load_model_csv(runs / "data" / f"labels_{s}.csv"),
                                 kunci.theta) for s in ("dev", "calib")}
    pemb = common.load_model_csv(paths_gb.data / "pembanding_oof_dev.csv")
    cfgs = walk_forward.konfigurasi_grid(kunci.teknis)
    himp = {"A": BLOK_A, "A+calon": BLOK_A + kolom}
    kosong = frozenset(kolom)
    hasil = {n: jalankan(base["dev"], fitur["dev"], c, cfgs, kunci, pemb, kosong) for n, c in himp.items()}
    put = putusan(hasil["A"], {**hasil["A+calon"]})
    cek = {n: cek_2024(base["dev"], fitur["dev"], base["calib"], fitur["calib"], c, hasil[n]["cfg"],
                       kunci, kosong) for n, c in himp.items()}
    tgl = [r["session_date"] for r in base["calib"]]
    sel = ik_selisih(cek["A+calon"]["ll_event"], cek["A"]["ll_event"], tgl)
    db = {n: daya_beda(h["oof"]) for n, h in hasil.items()}
    membantu = put["membantu"]
    sinyal = membantu and cek["A+calon"]["auc_arah"] > cek["A"]["auc_arah"]
    rekon = {"grup": grup, "kolom": kolom, "putusan": put, "sinyal_arah": sinyal,
             **{n: {k: v for k, v in h.items() if k not in ("oof", "cfg")} for n, h in hasil.items()},
             "daya_beda_oof": db,
             "cek_2024": {n: {k: v for k, v in c.items() if k != "ll_event"} for n, c in cek.items()},
             "selisih_2024": sel}
    out = fa / f"ablasi_{'_'.join(grup)}_{'_'.join(kolom)}.json"
    out.write_text(json.dumps(rekon, indent=2, ensure_ascii=False, default=str) + "\n")
    return rekon


def ringkas(r):
    a, c = r["A"], r["A+calon"]
    L = [f"Calon {', '.join(r['kolom'])}: konfigurasi A {a['terpilih']}, A+calon {c['terpilih']}"]
    for y in TAHUN:
        L.append(f"  {y}: A {a['per_tahun'][y]:.4f}  A+calon {c['per_tahun'][y]:.4f}  "
                 f"{c['per_tahun'][y] - a['per_tahun'][y]:+.4f}")
    L.append(f"  gabungan: A {a['ll_oof']:.4f}  A+calon {c['ll_oof']:.4f}  "
             f"(B0 {a['banding']['ll_b0']:.4f}); lebih baik {r['putusan']['n']}/5 -> "
             f"{'MEMBANTU' if r['putusan']['membantu'] else 'tidak membantu'}")
    for n in ("A", "A+calon"):
        d, k = r["daya_beda_oof"][n], r["cek_2024"][n]
        L.append(f"  {n:7s} OOF AUC arah {d['auc_arah']:.3f} Netral {d['auc_netral']:.3f} | 2024 log loss "
                 f"{k['log_loss']:.4f} AUC arah {k['auc_arah']:.3f} Netral {k['auc_netral']:.3f}")
    m, lo, hi = r["selisih_2024"]
    L.append(f"  2024 A+calon − A: {m:+.4f} [{lo:+.4f}; {hi:+.4f}]  | sinyal arah: {r['sinyal_arah']}")
    return "\n".join(L)
