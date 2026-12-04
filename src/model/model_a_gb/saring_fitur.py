"""Penyaring fitur model A: apakah tiap fitur berdampak pada prediksi dan keputusan? EKSPLORATIF.

Metode, seed, dan aturan bacaan dikunci di `docs/RENCANA_SARING_FITUR_MODEL_A.md` sebelum dijalankan.

Tiga analisis pada walk-forward 2019-2023 (lipatan dan purging tesis, konfigurasi model A):
    buang       model dilatih ulang tanpa satu fitur (penentu putusan)
    permutasi   model lipatan 17 fitur, satu fitur diacak di dalam tahun validasinya
    acak        satu kolom N(0,1) ditambahkan; patokan "fitur noise murni"

Semua selisih berbentuk "tanpa fitur − dengan fitur". Untuk log loss, nilai positif berarti fitur
itu memperbaiki model. Validasi 2024 hanya cek deskriptif; data uji tidak dibaca. Modul ini tidak
mengubah model A tersegel dan tidak menyentuh berkas yang hash-nya tercatat di segel.

    PYTHONPATH=src python -m model.model_a_gb.saring_fitur --config configs/fvg_2_1_12.json \\
        [--kandidat calon.csv] [--pilih-ulang-konfigurasi]
"""
import argparse
import csv
import datetime as dt
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from model.evaluasi_uji import bootstrap
from model.gradient_boosting import jalur, kunci as gb_kunci
from model.gradient_boosting import model_akhir as ma
from model.gradient_boosting import pembanding, walk_forward
from pdhl_data import common
from pdhl_data.common import CLASSES
from pdhl_data.config import load_config

from . import ablation, label_lain, uji
from .spesifikasi import BLOK_A

KATEGORI = ablation.KATEGORI
TAHUN = walk_forward.TAHUN_VALIDASI
TAHUN_CEK = 2024
N_BOOT, ULANG, N_ACAK = 1000, 20, 30
SEED_BOOT, SEED_PERM, SEED_ACAK = 20261117, 20261203, 20261204
PORSI_LIPATAN = 0.8            # >= 4 dari 5 lipatan
AMBANG_KORELASI = 0.5
BERDAMPAK, MERUGIKAN, TIDAK_TERDETEKSI = "berdampak", "merugikan (noise)", "tidak terdeteksi"
TOLERANSI_REPRODUKSI = 1e-9


# ---------------------------------------------------------------- statistik
def auc(skor, pos, bobot=None):
    """ROC-AUC Mann-Whitney; nilai seri mendapat peringkat rata-rata. None bila hanya satu kelas."""
    w = bobot or [1] * len(skor)
    urut = sorted(range(len(skor)), key=lambda i: skor[i])
    u = neg = 0.0
    i = 0
    while i < len(urut):
        j, gp, gn = i, 0.0, 0.0
        while j < len(urut) and skor[urut[j]] == skor[urut[i]]:
            if pos[urut[j]]:
                gp += w[urut[j]]
            else:
                gn += w[urut[j]]
            j += 1
        u += gp * (neg + gn / 2)
        neg += gn
        i = j
    n_pos = sum(wi for wi, p in zip(w, pos) if p)
    return u / (n_pos * neg) if n_pos and neg else None


def putusan(d_per_tahun, ik_bawah, ik_atas):
    """Aturan bacaan terkunci atas kontribusi log loss (tanpa − dengan)."""
    perlu = math.ceil(PORSI_LIPATAN * len(d_per_tahun))
    if sum(v > 0 for v in d_per_tahun.values()) >= perlu and ik_bawah > 0:
        return BERDAMPAK
    if sum(v < 0 for v in d_per_tahun.values()) >= perlu and ik_atas < 0:
        return MERUGIKAN
    return TIDAK_TERDETEKSI


def korelasi_tinggi(rows, cols, ambang=AMBANG_KORELASI):
    """Pasangan kolom numerik dengan |korelasi Pearson| >= ambang, terbesar dulu."""
    num = [c for c in cols if c not in KATEGORI]
    v = {c: [float(r["fitur"][c]) for r in rows] for c in num}
    n = len(rows)
    rata = {c: math.fsum(x) / n for c, x in v.items()}
    sd = {c: math.sqrt(math.fsum((a - rata[c]) ** 2 for a in x)) for c, x in v.items()}
    out = []
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if not (sd[a] and sd[b]):
                continue
            r = math.fsum((x - rata[a]) * (y - rata[b]) for x, y in zip(v[a], v[b])) / (sd[a] * sd[b])
            if abs(r) >= ambang:
                out.append((a, b, r))
    return sorted(out, key=lambda t: -abs(t[2]))


# ---------------------------------------------------------------- kolom dan permutasi
def grup_kolom(cols):
    """Fitur -> indeks kolom hasil encoding (fitur kategori = satu kelompok kolom)."""
    nama = ablation.kolom(cols)
    return {f: [i for i, c in enumerate(nama) if c == f or c.startswith(f + "=")] for f in cols}


def acak_dalam_tahun(X, idx_kolom, tahun, rng):
    """Salinan X dengan kolom `idx_kolom` diacak antar-event di dalam tahun yang sama."""
    Xp = [list(x) for x in X]
    for y in sorted(set(tahun)):
        pos = [i for i, t in enumerate(tahun) if t == y]
        asal = pos[:]
        rng.shuffle(asal)
        for i, j in zip(pos, asal):
            for c in idx_kolom:
                Xp[i][c] = X[j][c]
    return Xp


# ---------------------------------------------------------------- model dan keputusan
def kalibrasi(p, tau, clip):
    """Temperature scaling atas peluang (setara softmax(z/τ) dengan z = ln p)."""
    return ma.softmax([math.log(max(v, clip)) for v in p], tau)


def aksi(p, par):
    e = ma.nilai_harapan(kalibrasi(p, par["tau"], par["clip"]), par["a"], par["b"], par["m"])
    return ma.rekomendasi(*e, par["delta"])


def _r(row, a):
    return {"Reversal": row["R_rev"], "Continuation": row["R_cont"]}.get(a, 0.0)


def _th(row):
    return int(row["session_date"][:4])


def latih_lipatan(rows, X, par, tahun, latih):
    """Model per tahun validasi; data latih = event sebelum 1 Januari tahun itu, dengan purging."""
    rws = [{**r, "x": x} for r, x in zip(rows, X)]
    models = {}
    for y in tahun:
        data, _ = pembanding.data_latih(rws, dt.date(y, 1, 1))
        if not data:
            raise ValueError(f"lipatan {y}: tidak ada data latih")
        models[y] = latih([r["x"] for r in data], [CLASSES.index(r["label"]) for r in data],
                          par["cfg"], par["teknis"])
    return models


def prediksi_lipatan(models, val, X, prediksi):
    """Peluang per event validasi (urutan `val`), tiap event dari model tahunnya."""
    P = [None] * len(val)
    for y, m in models.items():
        idx = [i for i, r in enumerate(val) if _th(r) == y]
        for i, p in zip(idx, prediksi(m, [X[i] for i in idx])):
            P[i] = list(p)
    if any(p is None for p in P):
        raise ValueError("ada event validasi tanpa model lipatan")
    return P


def prediksi_wf(rows, X, par, tahun, latih, prediksi):
    """(models, P validasi) untuk satu himpunan kolom."""
    models = latih_lipatan(rows, X, par, tahun, latih)
    iv = [i for i, r in enumerate(rows) if _th(r) in tahun]
    return models, prediksi_lipatan(models, [rows[i] for i in iv], [X[i] for i in iv], prediksi)


# ---------------------------------------------------------------- metrik
def _ll(val, P, clip):
    return [pembanding.log_loss(p, r["label"], clip) for r, p in zip(val, P)]


def _skor(val, P):
    """(skor, positif) AUC arah (Netral dikeluarkan) dan AUC Netral."""
    arah = [(p[0] / (p[0] + p[1]) if p[0] + p[1] > 0 else 0.5, r["label"] == "Reversal")
            for r, p in zip(val, P) if r["label"] != "Netral"]
    net = [(p[2], r["label"] == "Netral") for r, p in zip(val, P)]
    return {"auc_arah": ([s for s, _ in arah], [y for _, y in arah]),
            "auc_netral": ([s for s, _ in net], [y for _, y in net])}


class Boot:
    """Indeks bootstrap klaster mingguan bersama, plus bobot per event untuk statistik non-rerata."""

    def __init__(self, val, n_boot, seed=SEED_BOOT):
        self.tanggal = [r["session_date"] for r in val]
        minggu, self.ke = bootstrap.klaster(self.tanggal)
        self.indeks = bootstrap.indeks_bootstrap(len(minggu), n_boot, seed)
        self.arah = [i for i, r in enumerate(val) if r["label"] != "Netral"]

    def selang(self, seri):
        out, _ = bootstrap.selang(seri, self.tanggal, self.indeks)
        return {k: {x: v[x] for x in ("rerata", "ik_bawah", "ik_atas")} for k, v in out.items()}

    def bobot(self, subset=None):
        """Bobot event per ulangan (berapa kali minggunya terambil)."""
        idx = range(len(self.ke)) if subset is None else subset
        for u in self.indeks:
            c = Counter(u)
            yield [c[self.ke[i]] for i in idx]


def _selang_auc(s_d, s_t, pos, bobot):
    beda = []
    for w in bobot:
        a, b = auc(s_t, pos, w), auc(s_d, pos, w)
        if a is not None and b is not None:
            beda.append(a - b)
    beda.sort()
    return [bootstrap.kuantil(beda, 0.025), bootstrap.kuantil(beda, 0.975)] if beda else None


def ringkas_dasar(val, P, par):
    ll = _ll(val, P, par["clip"])
    sk = _skor(val, P)
    ak = [aksi(p, par) for p in P]
    th = sorted({_th(r) for r in val})
    return {"n": len(val), "ll": math.fsum(ll) / len(ll),
            "per_tahun": {y: _rata([v for v, r in zip(ll, val) if _th(r) == y]) for y in th},
            "auc_arah": auc(*sk["auc_arah"]), "auc_netral": auc(*sk["auc_netral"]),
            "n_transaksi": sum(a in ("Reversal", "Continuation") for a in ak),
            "R_per_event": math.fsum(_r(r, a) for r, a in zip(val, ak)) / len(val)}


def _rata(xs):
    return math.fsum(xs) / len(xs)


def efek(val, P_dengan, P_tanpa, par, boot):
    """Selisih "tanpa − dengan" untuk log loss, AUC, dan keputusan, dengan IK bootstrap."""
    ll_d, ll_t = _ll(val, P_dengan, par["clip"]), _ll(val, P_tanpa, par["clip"])
    ak_d, ak_t = [aksi(p, par) for p in P_dengan], [aksi(p, par) for p in P_tanpa]
    d_ll = [t - d for d, t in zip(ll_d, ll_t)]
    sel = boot.selang({"ll": d_ll,
                       "R": [_r(r, t) - _r(r, d) for r, d, t in zip(val, ak_d, ak_t)]})
    th = sorted({_th(r) for r in val})
    per_tahun = {y: _rata([v for v, r in zip(d_ll, val) if _th(r) == y]) for y in th}
    out = {"ll": sel["ll"], "per_tahun": per_tahun,
           "n_lipatan_positif": sum(v > 0 for v in per_tahun.values()),
           "n_lipatan_negatif": sum(v < 0 for v in per_tahun.values()),
           "keputusan": {"porsi_berubah": sum(a != b for a, b in zip(ak_d, ak_t)) / len(val),
                         "n_transaksi_dengan": sum(a in ("Reversal", "Continuation") for a in ak_d),
                         "n_transaksi_tanpa": sum(a in ("Reversal", "Continuation") for a in ak_t),
                         "dR": sel["R"]}}
    sd, st = _skor(val, P_dengan), _skor(val, P_tanpa)
    for nama, subset in (("auc_arah", boot.arah), ("auc_netral", None)):
        a_d, a_t = auc(*sd[nama]), auc(*st[nama])
        out[nama] = {"dengan": a_d, "tanpa": a_t,
                     "selisih": None if a_d is None or a_t is None else a_t - a_d,
                     "ik": _selang_auc(sd[nama][0], st[nama][0], sd[nama][1], boot.bobot(subset))}
    out["putusan"] = putusan(per_tahun, sel["ll"]["ik_bawah"], sel["ll"]["ik_atas"])
    return out


def efek_permutasi(val, X, P_dasar, models, idx_kolom, par, boot, ulang, rng, prediksi):
    """Fitur diacak di dalam tahun validasi; rata-rata atas `ulang` pengacakan."""
    tahun = [_th(r) for r in val]
    ll0 = _ll(val, P_dasar, par["clip"])
    ak0 = [aksi(p, par) for p in P_dasar]
    s0 = _skor(val, P_dasar)
    d_ll, d_r = [0.0] * len(val), [0.0] * len(val)
    ubah, d_auc = 0.0, {k: [] for k in s0}
    for _ in range(ulang):
        P = prediksi_lipatan(models, val, acak_dalam_tahun(X, idx_kolom, tahun, rng), prediksi)
        ak = [aksi(p, par) for p in P]
        for i, (v, r) in enumerate(zip(_ll(val, P, par["clip"]), val)):
            d_ll[i] += (v - ll0[i]) / ulang
            d_r[i] += (_r(r, ak[i]) - _r(r, ak0[i])) / ulang
        ubah += sum(a != b for a, b in zip(ak, ak0)) / len(val) / ulang
        for k, (s, pos) in _skor(val, P).items():
            d_auc[k].append(auc(s, pos) - auc(s0[k][0], pos))
    sel = boot.selang({"ll": d_ll, "R": d_r})
    return {"ll": sel["ll"], "dR": sel["R"], "porsi_berubah": ubah,
            **{k: _rata(v) for k, v in d_auc.items()}}


# ---------------------------------------------------------------- analisis
def _encode(rows, cols):
    return [ablation.encode(r["fitur"], cols) for r in rows]


def analisis(rows, cols, par, tahun, *, n_boot=N_BOOT, ulang=ULANG, n_acak=N_ACAK, kandidat=None,
             latih=walk_forward.latih_lgbm, prediksi=walk_forward.prediksi_lgbm, catat=None):
    """Buang satu fitur, permutasi, patokan acak, dan (opsional) kandidat untuk himpunan `cols`."""
    common.assert_no_test_data(rows, source="saring_fitur")
    catat = catat or (lambda *_: None)
    X = _encode(rows, cols)
    iv = [i for i, r in enumerate(rows) if _th(r) in tahun]
    val, Xv = [rows[i] for i in iv], [X[i] for i in iv]
    models, P0 = prediksi_wf(rows, X, par, tahun, latih, prediksi)
    boot = Boot(val, n_boot)
    hasil = {"dasar": ringkas_dasar(val, P0, par), "buang": {}, "permutasi": {}}

    for f in cols:
        sisa = [c for c in cols if c != f]
        _, Pt = prediksi_wf(rows, _encode(rows, sisa), par, tahun, latih, prediksi)
        hasil["buang"][f] = efek(val, P0, Pt, par, boot)
        catat("buang", f, hasil["buang"][f])

    for f, idx in grup_kolom(cols).items():
        hasil["permutasi"][f] = efek_permutasi(val, Xv, P0, models, idx, par, boot, ulang,
                                               random.Random(f"{SEED_PERM}:{f}"), prediksi)
        catat("permutasi", f, hasil["permutasi"][f])

    ll0 = _ll(val, P0, par["clip"])
    a0 = auc(*_skor(val, P0)["auc_arah"])
    acak = {"ll": [], "auc_arah": []}
    for i in range(n_acak):
        rng = random.Random(SEED_ACAK + i)
        _, Pn = prediksi_wf(rows, [x + [rng.gauss(0, 1)] for x in X], par, tahun, latih, prediksi)
        acak["ll"].append(_rata([a - b for a, b in zip(ll0, _ll(val, Pn, par["clip"]))]))
        acak["auc_arah"].append(a0 - auc(*_skor(val, Pn)["auc_arah"]))
    for k in ("ll", "auc_arah"):
        s = sorted(acak[k])
        acak[f"rentang_{k}"] = [bootstrap.kuantil(s, 0.025), bootstrap.kuantil(s, 0.975)] if s else None
    hasil["acak"] = acak
    catat("acak", f"{n_acak} kolom", acak.get("rentang_ll"))

    def tandai(h):
        r = acak["rentang_ll"]
        h["dalam_rentang_acak"] = None if r is None else r[0] <= h["ll"]["rerata"] <= r[1]

    for h in hasil["buang"].values():
        tandai(h)
    if kandidat:
        hasil["kandidat"] = {}
        nama = list(next(iter(kandidat.values())))
        for c in nama:
            Xk = [x + [kandidat[r["event_id"]][c]] for r, x in zip(rows, X)]
            _, Pk = prediksi_wf(rows, Xk, par, tahun, latih, prediksi)
            h = efek(val, Pk, P0, par, boot)          # dengan = 17 fitur + calon, tanpa = 17 fitur
            tandai(h)
            hasil["kandidat"][c] = h
            catat("kandidat", c, h)
    return hasil


# ---------------------------------------------------------------- masukan
def baris(fitur_rows, label_rows, theta):
    base = pembanding.gabung(fitur_rows, label_rows, theta)
    return [{**b, "R_rev": float(lab["R_rev"]), "R_cont": float(lab["R_cont"]), "fitur": f}
            for b, f, lab in zip(base, fitur_rows, label_rows)]


def baca_kandidat(path, event_ids):
    """CSV `event_id` + kolom angka -> {event_id: {kolom: nilai}}; kosong = NaN."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "event_id" not in rows[0]:
        raise ValueError(f"{path}: butuh kolom event_id")
    kol = [c for c in rows[0] if c != "event_id"]
    ids = [r["event_id"] for r in rows]
    if not kol or len(set(ids)) != len(ids) or set(ids) != set(event_ids):
        raise ValueError(f"{path}: event_id harus sama persis dengan event dev ({len(event_ids)} event), "
                         "tanpa ganda, dengan minimal satu kolom calon")
    out = {}
    for r in rows:
        try:
            out[r["event_id"]] = {c: float(r[c]) if r[c] not in ("", None) else math.nan for c in kol}
        except ValueError as exc:
            raise ValueError(f"{path}: {r['event_id']}: nilai bukan angka ({exc})") from exc
    if any(math.isinf(v) for d in out.values() for v in d.values()):
        raise ValueError(f"{path}: ada nilai tak hingga")
    return out


def cek_reproduksi(rows, par, oof_path, latih, prediksi):
    """OOF model 17 fitur harus sama dengan `oof_A.csv` (model yang sedang disaring = model A)."""
    _, P = prediksi_wf(rows, _encode(rows, BLOK_A), par, TAHUN, latih, prediksi)
    val = [r for r in rows if _th(r) in TAHUN]
    acuan = {r["event_id"]: r for r in common.load_model_csv(oof_path)}
    if len(acuan) != len(val):
        raise RuntimeError(f"jumlah event OOF {len(val)} != {len(acuan)} di {oof_path}")
    beda = max(abs(p[j] - float(acuan[r["event_id"]][c])) for r, p in zip(val, P)
               for j, c in enumerate(("p_rev", "p_cont", "p_net")))
    if beda > TOLERANSI_REPRODUKSI:
        raise RuntimeError(f"OOF model A tidak tereproduksi: beda maksimum {beda:.2e}")
    return beda


def pilih_ulang(fitur_rows, label_rows, kunci, pemb, acuan, latih, prediksi, catat):
    """Cek kepekaan: tiap himpunan tanpa satu fitur memilih konfigurasinya sendiri (grid tesis)."""
    base = pembanding.gabung(fitur_rows, label_rows, kunci.theta)
    cfgs = walk_forward.konfigurasi_grid(kunci.teknis)
    out = {}
    for f in BLOK_A:
        h = ablation.jalankan_himpunan(base, fitur_rows, [c for c in BLOK_A if c != f], cfgs, kunci,
                                       pemb, latih, prediksi)
        d = {int(y): h["per_tahun"][y] - float(acuan["per_tahun"][str(y)]) for y in TAHUN}
        out[f] = {"terpilih": h["terpilih"], "ll": h["ll_oof"], "selisih": h["ll_oof"] - acuan["ll_oof"],
                  "n_lipatan_positif": sum(v > 0 for v in d.values()),
                  "n_lipatan_negatif": sum(v < 0 for v in d.values())}
        catat("pilih-ulang", f, out[f])
    return out


# ---------------------------------------------------------------- laporan
def _f(x, n=4):
    return "–" if x is None else f"{x:+.{n}f}"


def _ik(d, n=4):
    return f"{_f(d['rerata'], n)} [{_f(d['ik_bawah'], n)}; {_f(d['ik_atas'], n)}]"


def _tabel_efek(efek_per_fitur):
    L = ["| Fitur | Δ log loss [IK 95%] | Lipatan + / − | Δ AUC arah [IK] | Δ AUC Netral [IK] | "
         "Keputusan berubah | ΔR/event [IK] | Dalam rentang acak | Putusan |",
         "|---|---|---|---|---|---|---|---|---|"]
    urut = sorted(efek_per_fitur.items(), key=lambda kv: -kv[1]["ll"]["rerata"])
    for f, h in urut:
        def a(k):
            ik = h[k]["ik"]
            return f"{_f(h[k]['selisih'])} [{_f(ik[0])}; {_f(ik[1])}]" if ik else _f(h[k]["selisih"])
        dalam = {True: "ya", False: "tidak", None: "–"}[h.get("dalam_rentang_acak")]
        L.append(f"| {f} | {_ik(h['ll'])} | {h['n_lipatan_positif']} / {h['n_lipatan_negatif']} | "
                 f"{a('auc_arah')} | {a('auc_netral')} | {h['keputusan']['porsi_berubah']:.1%} | "
                 f"{_ik(h['keputusan']['dR'], 3)} | {dalam} | **{h['putusan']}** |")
    return L


def laporan(h):
    o, m = h["oof"], h["meta"]
    d = o["dasar"]
    hitung = Counter(x["putusan"] for x in o["buang"].values())
    L = ["# Penyaringan Fitur Model A (EKSPLORATIF)", "",
         "Rencana dan aturan bacaan: `docs/RENCANA_SARING_FITUR_MODEL_A.md`. Semua selisih berbentuk "
         "**tanpa fitur − dengan fitur**. Untuk log loss, nilai positif berarti fitur itu memperbaiki "
         "model; untuk AUC dan R, nilai negatif berarti fitur itu memperbaiki model.", "",
         f"Konfigurasi {m['konfigurasi']}; bootstrap klaster mingguan {m['n_boot']} ulangan; permutasi "
         f"{m['ulang']} ulangan; patokan acak {m['n_acak']} kolom.", "",
         "## 1. Model dasar (semua fitur), OOF", "",
         f"n = {d['n']}, log loss {d['ll']:.4f}, AUC arah {d['auc_arah']:.4f}, AUC Netral "
         f"{d['auc_netral']:.4f}, transaksi aturan keputusan {d['n_transaksi']}, R/event "
         f"{d['R_per_event']:+.4f}.", "",
         "## 2. Buang satu fitur (penentu putusan)", "",
         f"Ringkasan putusan: {hitung[BERDAMPAK]} {BERDAMPAK}, {hitung[MERUGIKAN]} {MERUGIKAN}, "
         f"{hitung[TIDAK_TERDETEKSI]} {TIDAK_TERDETEKSI}.", ""]
    L += _tabel_efek(o["buang"])
    L += ["", "## 3. Permutasi (model yang sekarang, fitur diacak)", "",
          "| Fitur | Δ log loss [IK 95%] | Δ AUC arah | Δ AUC Netral | Keputusan berubah | ΔR/event [IK] |",
          "|---|---|---|---|---|---|"]
    for f, p in sorted(o["permutasi"].items(), key=lambda kv: -kv[1]["ll"]["rerata"]):
        L.append(f"| {f} | {_ik(p['ll'])} | {_f(p['auc_arah'])} | {_f(p['auc_netral'])} | "
                 f"{p['porsi_berubah']:.1%} | {_ik(p['dR'], 3)} |")
    a = o["acak"]
    L += ["", "## 4. Patokan fitur acak", ""]
    if a["ll"]:
        L += [f"Menambahkan satu kolom N(0,1) ({len(a['ll'])} seed): kontribusi log loss rata-rata "
              f"{_f(_rata(a['ll']))}, rentang persentil 2,5–97,5 [{_f(a['rentang_ll'][0])}; "
              f"{_f(a['rentang_ll'][1])}]; Δ AUC arah [{_f(a['rentang_auc_arah'][0])}; "
              f"{_f(a['rentang_auc_arah'][1])}].",
              "Fitur yang kontribusinya di dalam rentang ini tidak bisa dibedakan dari noise murni."]
    else:
        L.append("Tidak dihitung.")
    if o.get("kandidat"):
        L += ["", "## 5. Calon fitur (semua fitur + satu calon lawan semua fitur)", ""]
        L += _tabel_efek(o["kandidat"])
    if h.get("pilih_ulang"):
        L += ["", "## Cek kepekaan: konfigurasi dipilih ulang per himpunan", "",
              "| Fitur dibuang | Konfigurasi terpilih | Log loss OOF | Δ log loss | Lipatan + / − |",
              "|---|---|---|---|---|"]
        for f, p in sorted(h["pilih_ulang"].items(), key=lambda kv: -kv[1]["selisih"]):
            L.append(f"| {f} | {p['terpilih']} | {p['ll']:.4f} | {_f(p['selisih'])} | "
                     f"{p['n_lipatan_positif']} / {p['n_lipatan_negatif']} |")
    c = h.get("cek_2024")
    if c:
        L += ["", "## Cek deskriptif: validasi 2024 (tidak menentukan putusan)", "",
              f"Model dasar 2024: n = {c['dasar']['n']}, log loss {c['dasar']['ll']:.4f}, AUC arah "
              f"{c['dasar']['auc_arah']:.4f}.", "",
              "| Fitur | Δ log loss [IK 95%] | Δ AUC arah | Δ AUC Netral | Keputusan berubah |",
              "|---|---|---|---|---|"]
        for f, x in sorted(c["buang"].items(), key=lambda kv: -kv[1]["ll"]["rerata"]):
            L.append(f"| {f} | {_ik(x['ll'])} | {_f(x['auc_arah']['selisih'])} | "
                     f"{_f(x['auc_netral']['selisih'])} | {x['keputusan']['porsi_berubah']:.1%} |")
    L += ["", "## Pasangan fitur berkorelasi tinggi (dev)", ""]
    if h["korelasi"]:
        L += ["| Fitur | Fitur | Korelasi |", "|---|---|---|"]
        L += [f"| {x} | {y} | {r:+.2f} |" for x, y, r in h["korelasi"]]
    else:
        L.append("Tidak ada.")
    L += ["", "## Catatan", "",
          "- Daya uji rendah: \"tidak terdeteksi\" bukan bukti fitur itu noise.",
          "- Banyak fitur dinilai sekaligus tanpa koreksi; satu atau dua putusan bisa terjadi karena kebetulan.",
          "- Fitur berkorelasi bisa saling menggantikan saat salah satunya dibuang.",
          "- τ dan m aturan keputusan berasal dari model akhir tersegel dan dipakai juga untuk model varian.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- CLI
def _catat(jenis, nama, h):
    if isinstance(h, dict) and "ll" in h and isinstance(h["ll"], dict):
        print(f"  [{jenis}] {nama:30s} Δll {_ik(h['ll'])}  {h.get('putusan', '')}", flush=True)
    else:
        print(f"  [{jenis}] {nama}: {h}", flush=True)


def run(cfg, runs_dir, kunci_dir, kandidat_path=None, dengan_pilih_ulang=False,
        latih=walk_forward.latih_lgbm, prediksi=walk_forward.prediksi_lgbm):
    kunci, _ = label_lain.kunci_untuk(cfg, kunci_dir)
    paths_gb = jalur.model_paths(cfg, runs_dir)
    out = paths_gb.run_root / "model" / "eksplorasi_fvg"
    param, _ = uji.verifikasi_model_akhir(out)                      # segel harus utuh
    pm = param["model"]["A"]
    par = {"cfg": pm["konfigurasi"], "teknis": kunci.teknis, "clip": kunci.clip, "tau": pm["tau"],
           "m": {"m_rev": pm["m_rev"], "m_cont": pm["m_cont"]}, "a": kunci.a, "b": kunci.b,
           "delta": kunci.delta}
    fd, ld = (common.load_model_csv(p) for p in (out / "data" / "fitur_dev.csv",
                                                 paths_gb.input / "labels_dev.csv"))
    fc, lc = (common.load_model_csv(p) for p in (out / "data" / "fitur_calib.csv",
                                                 paths_gb.input / "labels_calib.csv"))
    dev, cal = baris(fd, ld, kunci.theta), baris(fc, lc, kunci.theta)
    beda = cek_reproduksi(dev, par, out / "data" / "oof_A.csv", latih, prediksi)
    print(f"OOF model A tereproduksi (beda maksimum {beda:.1e})", flush=True)
    kandidat = baca_kandidat(kandidat_path, [r["event_id"] for r in dev]) if kandidat_path else None

    print("OOF 2019-2023:", flush=True)
    hasil = {"meta": {"konfigurasi": par["cfg"]["id"], "n_boot": N_BOOT, "ulang": ULANG,
                      "n_acak": N_ACAK, "seed": {"boot": SEED_BOOT, "permutasi": SEED_PERM,
                                                 "acak": SEED_ACAK},
                      "tau": par["tau"], "m": par["m"], "delta": par["delta"],
                      "kandidat": str(kandidat_path) if kandidat_path else None,
                      "dibuat_pada": dt.datetime.now().astimezone().isoformat(timespec="seconds")},
             "oof": analisis(dev, BLOK_A, par, TAHUN, kandidat=kandidat, latih=latih,
                             prediksi=prediksi, catat=_catat),
             "korelasi": korelasi_tinggi(dev, BLOK_A)}
    print("Validasi 2024 (cek deskriptif):", flush=True)
    c = analisis(dev + cal, BLOK_A, par, (TAHUN_CEK,), ulang=1, n_acak=0, latih=latih,
                 prediksi=prediksi, catat=_catat)                    # calon tidak dinilai di 2024
    acuan = pm["calib"]["sebelum"]["log_loss"]
    if abs(c["dasar"]["ll"] - acuan) > 1e-6:
        raise RuntimeError(f"log loss 2024 {c['dasar']['ll']:.6f} != model akhir {acuan:.6f}")
    # satu lipatan saja: aturan bacaan tidak berlaku, jadi putusan tidak disimpan
    hasil["cek_2024"] = {"dasar": c["dasar"],
                         "buang": {f: {k: v for k, v in h.items() if k != "putusan"}
                                   for f, h in c["buang"].items()}}
    if dengan_pilih_ulang:
        print("Cek kepekaan (konfigurasi dipilih ulang):", flush=True)
        ab = json.loads((out / "output" / "ablation_rekonsiliasi.json").read_text(encoding="utf-8"))["A"]
        pemb = common.load_model_csv(paths_gb.data / "pembanding_oof_dev.csv")
        hasil["pilih_ulang"] = pilih_ulang(fd, ld, kunci, pemb, ab, latih, prediksi, _catat)

    folder = out / "saring_fitur"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "saring_fitur.json").write_text(
        json.dumps(hasil, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (folder / "laporan_saring_fitur.md").write_text(laporan(hasil), encoding="utf-8")
    return hasil, folder


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.model_a_gb.saring_fitur")
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--kunci-dir", type=Path)
    ap.add_argument("--kandidat", type=Path, help="CSV event_id + kolom calon fitur (event dev)")
    ap.add_argument("--pilih-ulang-konfigurasi", action="store_true",
                    help="cek kepekaan: grid penuh dan aturan pemilihan tesis per himpunan")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    kunci_dir = args.kunci_dir or gb_kunci.kunci_dir_bawaan(args.config)
    hasil, folder = run(cfg, args.runs_dir, kunci_dir, args.kandidat, args.pilih_ulang_konfigurasi)
    hitung = Counter(x["putusan"] for x in hasil["oof"]["buang"].values())
    print(f"[selesai] {dict(hitung)}; keluaran di {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
