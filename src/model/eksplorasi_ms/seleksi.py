"""Seleksi fitur eliminasi mundur (RENCANA_EKSPLORASI_MS.md Bagian 7). PASCA-HOC, data dev + 2024.

Mulai dari A+MS; di setiap langkah hapus kolom yang membuat log loss OOF walk-forward 2019–2023
terkecil, selama tidak lebih buruk dari sekarang + TOL. Himpunan terpilih lalu dinilai jujur di
kalibrasi 2024 (tanpa τ) bersama A dan A+MS, masing-masing dilatih pada seluruh dev dengan purging.
"""
import datetime as dt
import json
import math
import random

from model.gradient_boosting import pembanding, walk_forward
from pdhl_data import common
from pdhl_data.common import CLASSES

from .ablation import HIMPUNAN, auc, encode, jalankan_himpunan

KONFIGURASI = "d2_n100_m50"
TOL = 1e-6
N_BOOT, SEED = 2000, 20261117


def eliminasi(skor_fn, awal, tol=TOL):
    """Eliminasi mundur rakus. skor_fn(kolom) -> log loss. Mengembalikan (terpilih, jejak)."""
    sekarang, kolom = skor_fn(awal), list(awal)
    jejak = [{"langkah": 0, "hapus": None, "n_kolom": len(kolom), "log_loss": sekarang}]
    while len(kolom) > 1:
        coba = {c: skor_fn([k for k in kolom if k != c]) for c in kolom}
        c, s = min(coba.items(), key=lambda kv: (kv[1], kolom.index(kv[0])))
        if s > sekarang + tol:
            jejak[-1]["kandidat_berikut"] = {"hapus": c, "log_loss": s}
            break
        kolom.remove(c)
        sekarang = s
        jejak.append({"langkah": len(jejak), "hapus": c, "n_kolom": len(kolom), "log_loss": s})
    return kolom, jejak


def _ll(p, label, clip):
    return -math.log(min(max(p[CLASSES.index(label)], clip), 1 - clip))


def nilai_2024(base_dev, fitur_dev, base_cal, fitur_cal, kolom, cfg, kunci):
    """Latih pada seluruh dev (purging ke 2024), nilai di 2024 tanpa τ."""
    dev = [{**r, "x": encode(f, kolom)} for r, f in zip(base_dev, fitur_dev)]
    latih, _ = pembanding.data_latih(dev, dt.date(2024, 1, 1))
    model = walk_forward.latih_lgbm([r["x"] for r in latih], [CLASSES.index(r["label"]) for r in latih],
                                    cfg, kunci.teknis)
    X = [encode(f, kolom) for f in fitur_cal]
    P = walk_forward.prediksi_lgbm(model, X)
    lab = [r["label"] for r in base_cal]
    ll = [_ll(p, y, kunci.clip) for p, y in zip(P, lab)]
    arah = [(p[0] / (p[0] + p[1]), y == "Reversal") for p, y in zip(P, lab) if y != "Netral"]
    return {"log_loss": sum(ll) / len(ll), "ll_event": ll,
            "auc_arah": auc([a for a, _ in arah], [b for _, b in arah]),
            "auc_netral": auc([p[2] for p in P], [y == "Netral" for y in lab])}


def ik_selisih(a, b, tanggal, n=N_BOOT, seed=SEED):
    """Rerata dan IK 95% bootstrap klaster mingguan untuk selisih per event a − b."""
    d = [x - y for x, y in zip(a, b)]
    grup = {}
    for i, t in enumerate(tanggal):
        dd = dt.date.fromisoformat(t)
        grup.setdefault((dd - dt.timedelta(days=dd.weekday())).isoformat(), []).append(i)
    blok = list(grup.values())
    rng = random.Random(seed)
    rata = []
    for _ in range(n):
        idx = [i for _ in blok for i in rng.choice(blok)]
        rata.append(sum(d[i] for i in idx) / len(idx))
    rata.sort()
    return sum(d) / len(d), rata[int(.025 * n)], rata[int(.975 * n) - 1]


def run(paths_in, out, paths_gb, kunci):
    fitur_dev = common.load_model_csv(out / "data" / "fitur_ms_dev.csv")
    fitur_cal = common.load_model_csv(out / "data" / "fitur_ms_calib.csv")
    base_dev = pembanding.gabung(fitur_dev, common.load_model_csv(paths_in / "labels_dev.csv"),
                                 kunci.theta)
    base_cal = pembanding.gabung(fitur_cal, common.load_model_csv(paths_in / "labels_calib.csv"),
                                 kunci.theta)
    pemb = common.load_model_csv(paths_gb.data / "pembanding_oof_dev.csv")
    cfg = next(c for c in walk_forward.konfigurasi_grid(kunci.teknis) if c["id"] == KONFIGURASI)
    cache = {}

    def skor(kolom):
        k = tuple(kolom)
        if k not in cache:
            cache[k] = jalankan_himpunan(base_dev, fitur_dev, list(kolom), [cfg], kunci, pemb)["ll_oof"]
        return cache[k]

    terpilih, jejak = eliminasi(skor, HIMPUNAN["A+MS"])
    himp = {"A": HIMPUNAN["A"], "A+MS": HIMPUNAN["A+MS"], "S*": terpilih}
    oof = {n: skor(k) for n, k in himp.items()}
    cal = {n: nilai_2024(base_dev, fitur_dev, base_cal, fitur_cal, k, cfg, kunci) for n, k in himp.items()}
    tgl = [r["session_date"] for r in base_cal]
    sel = {f"{a} − A": ik_selisih(cal[a]["ll_event"], cal["A"]["ll_event"], tgl) for a in ("S*", "A+MS")}
    hasil = {"konfigurasi": KONFIGURASI, "jejak": jejak, "terpilih": terpilih,
             "dibuang": [c for c in HIMPUNAN["A+MS"] if c not in terpilih], "oof": oof,
             "kalibrasi_2024": {n: {k: v for k, v in h.items() if k != "ll_event"} for n, h in cal.items()},
             "selisih_2024": sel, "n_evaluasi": len(cache)}
    (out / "output").mkdir(parents=True, exist_ok=True)
    (out / "output" / "seleksi_rekonsiliasi.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False) + "\n")
    return hasil


def ringkas(h):
    L = [f"Konfigurasi {h['konfigurasi']}; {h['n_evaluasi']} himpunan dievaluasi.", "Jejak:"]
    for j in h["jejak"]:
        L.append(f"  {j['langkah']:2d}. hapus {j['hapus'] or '–':32s} n {j['n_kolom']:2d}  "
                 f"log loss OOF {j['log_loss']:.5f}")
    if "kandidat_berikut" in h["jejak"][-1]:
        k = h["jejak"][-1]["kandidat_berikut"]
        L.append(f"  berhenti: penghapusan terbaik berikutnya ({k['hapus']}) -> {k['log_loss']:.5f}")
    L.append(f"Terpilih ({len(h['terpilih'])}): {', '.join(h['terpilih'])}")
    for n in ("A", "A+MS", "S*"):
        c = h["kalibrasi_2024"][n]
        L.append(f"  {n:5s} OOF {h['oof'][n]:.4f} | 2024 log loss {c['log_loss']:.4f}, AUC arah "
                 f"{c['auc_arah']:.3f}, AUC Netral {c['auc_netral']:.3f}")
    for k, (m, lo, hi) in h["selisih_2024"].items():
        L.append(f"  2024 {k}: {m:+.4f} [{lo:+.4f}; {hi:+.4f}]")
    return "\n".join(L)
