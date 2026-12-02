"""Kaskade Netral -> arah untuk label 2/1/12 (RENCANA_EKSPLORASI_FVG Bagian 11). EKSPLORATIF.

Tahap N: LightGBM biner Netral vs bukan. Tahap D: LightGBM biner Reversal vs Continuation, dilatih hanya
pada event bukan-Netral. Grid, parameter teknis, purging, dan aturan pemilihan sama dengan GB tesis.
Dibandingkan dengan model A tiga kelas (OOF tersimpan, lipatan sama). Data uji tidak dibaca.

    PYTHONPATH=src python kaskade.py <runs/fvg_2_1_12> <folder keluaran>
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

from model.eksplorasi_fvg import ablation, label_lain
from model.eksplorasi_fvg.spesifikasi import BLOK_A
from model.gradient_boosting import model_akhir as ma, pembanding, walk_forward
from pdhl_data import common
from pdhl_data.config import load_config

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
E = RUN / "model" / "eksplorasi_fvg"
cfg_run = load_config(Path("configs/fvg_2_1_12.json"))
kunci, _ = label_lain.kunci_untuk(cfg_run, Path("configs/kunci_1"))
CFGS = walk_forward.konfigurasi_grid(kunci.teknis)
TAHUN = walk_forward.TAHUN_VALIDASI
CLIP = kunci.clip
N_BOOT, SEED = 1000, 20261117


def params(cfg):
    lg = kunci.teknis["lightgbm"]
    return {"objective": "binary", "learning_rate": lg["learning_rate"], "max_depth": cfg["max_depth"],
            "min_child_samples": cfg["min_child_samples"], "seed": kunci.teknis["seed_model"],
            "deterministic": lg["deterministic"], "num_threads": lg["num_threads"], "verbose": -1}


def latih(X, y, cfg):
    return lgb.train(params(cfg), lgb.Dataset(np.asarray(X, float), label=np.asarray(y, int)),
                     num_boost_round=cfg["n_estimators"])


def ll_biner(p, y):
    p = min(max(p, CLIP), 1 - CLIP)
    return -math.log(p if y else 1 - p)


def muat(split):
    f = common.load_model_csv(E / "data" / f"fitur_{split}.csv")
    base = pembanding.gabung(f, common.load_model_csv(RUN / "data" / f"labels_{split}.csv"), kunci.theta)
    return [{**r, "x": ablation.encode(fr, BLOK_A)} for r, fr in zip(base, f)]


def target(tahap, r):
    return (r["label"] == "Netral") if tahap == "N" else (r["label"] == "Reversal")


def ikut(tahap, r):
    return tahap == "N" or r["label"] != "Netral"


def walk(rows, tahap):
    """OOF semua konfigurasi; tahap D dilatih dan dinilai pada event bukan-Netral, diprediksi untuk semua."""
    oof = {c["id"]: {} for c in CFGS}
    skor = {c["id"]: [] for c in CFGS}
    for y in TAHUN:
        data, _ = pembanding.data_latih(rows, dt.date(y, 1, 1))
        data = [r for r in data if ikut(tahap, r)]
        val = [r for r in rows if int(r["session_date"][:4]) == y]
        for c in CFGS:
            m = latih([r["x"] for r in data], [target(tahap, r) for r in data], c)
            p = m.predict(np.asarray([r["x"] for r in val], float))
            for r, pi in zip(val, p):
                oof[c["id"]][r["event_id"]] = float(pi)
                if ikut(tahap, r):
                    skor[c["id"]].append((y, ll_biner(pi, target(tahap, r))))
    rata = {cid: sum(v for _, v in s) / len(s) for cid, s in skor.items()}
    pil = walk_forward.ringkasan_pemilihan(rata, CFGS, kunci.toleransi_seri)
    return oof, rata, pil["terpilih"]


rows = muat("dev")
hasil = {}
for t in ("N", "D"):
    oof, rata, terpilih = walk(rows, t)
    hasil[t] = {"oof": oof[terpilih["id"]], "skor": rata, "cfg": terpilih}
    print(f"tahap {t}: terpilih {terpilih['id']}, log loss biner OOF {rata[terpilih['id']]:.4f}",
          {k: round(v, 4) for k, v in rata.items()})

# ---------- gabungan vs model A (OOF)
A = {r["event_id"]: r for r in common.load_model_csv(E / "data" / "oof_A.csv")}
lab = {r["event_id"]: r for r in common.load_model_csv(RUN / "data" / "labels_dev.csv")}
param = json.loads((E / "model_akhir" / "param_model_akhir.json").read_text())
m = {"m_rev": param["model"]["A"]["m_rev"], "m_cont": param["model"]["A"]["m_cont"]}
a_, b_ = param["a"], param["b"]
K = ("Reversal", "Continuation", "Netral")


def gabung(pn, pd):
    return [(1 - pn) * pd, (1 - pn) * (1 - pd), pn]


def ll3(p, label):
    return -math.log(max(p[K.index(label)], CLIP))


baris = []
for eid, a in A.items():
    pk = gabung(hasil["N"]["oof"][eid], hasil["D"]["oof"][eid])
    pa = [float(a["p_rev"]), float(a["p_cont"]), float(a["p_net"])]
    L = lab[eid]
    baris.append({"event_id": eid, "session_date": a["session_date"], "tahun": int(a["tahun_validasi"]),
                  "label": a["label"], "R_rev": float(L["R_rev"]), "R_cont": float(L["R_cont"]),
                  "k": pk, "a": pa, "pd": hasil["D"]["oof"][eid], "sa": pa[0] / (pa[0] + pa[1])})


def minggu(d):
    t = dt.date.fromisoformat(d)
    return (t - dt.timedelta(days=t.weekday())).isoformat()


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        mm = s == v
        if mm.sum() > 1:
            r[mm] = r[mm].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(rows_, f):
    w = np.array([minggu(r["session_date"]) for r in rows_]); u, inv = np.unique(w, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(u))]; rng = np.random.default_rng(SEED)
    return [f([rows_[j] for j in np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))])])
            for _ in range(N_BOOT)]


def ik(xs):
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]


def ringkas(rows_, nama):
    nn = [r for r in rows_ if r["label"] != "Netral"]
    f_arah = lambda rs, key: auc([r[key] for rs_ in [rs] for r in rs_ if r["label"] != "Netral"],
                                 [r["label"] == "Reversal" for r in rs if r["label"] != "Netral"])
    f_net = lambda rs, j: auc([r[j][2] for r in rs], [r["label"] == "Netral" for r in rs])
    out = {"n": len(rows_),
           "ll_kaskade": float(np.mean([ll3(r["k"], r["label"]) for r in rows_])),
           "ll_A": float(np.mean([ll3(r["a"], r["label"]) for r in rows_])),
           "auc_arah_kaskade": f_arah(rows_, "pd"), "auc_arah_A": f_arah(rows_, "sa"),
           "auc_netral_kaskade": f_net(rows_, "k"), "auc_netral_A": f_net(rows_, "a")}
    b = boot(rows_, lambda rs: (np.mean([ll3(r["k"], r["label"]) - ll3(r["a"], r["label"]) for r in rs]),
                                f_arah(rs, "pd") - f_arah(rs, "sa"), f_arah(rs, "pd")))
    out["ik_d_ll"] = ik([x[0] for x in b]); out["ik_d_auc_arah"] = ik([x[1] for x in b])
    out["ik_auc_arah_kaskade"] = ik([x[2] for x in b])
    for nm_, key in (("kaskade", "k"), ("A", "a")):
        aksi = [ma.rekomendasi(*ma.nilai_harapan(r[key], a_, b_, m), 0.1) for r in rows_]
        Rv = np.array([{"Reversal": r["R_rev"], "Continuation": r["R_cont"]}.get(x, 0.0) for r, x in zip(rows_, aksi)])
        bb = boot(list(range(len(rows_))) and rows_, lambda rs, nm_=nm_, key=key: np.mean(
            [{"Reversal": r["R_rev"], "Continuation": r["R_cont"]}.get(
                ma.rekomendasi(*ma.nilai_harapan(r[key], a_, b_, m), 0.1), 0.0) for r in rs]))
        out[f"sm_{nm_}"] = {"n_rev": aksi.count("Reversal"), "n_cont": aksi.count("Continuation"),
                            "n_abstain": aksi.count("Abstain"), "r_per_event": float(Rv.mean()), "ik": ik(bb),
                            "tepat_rev": sum(1 for r, x in zip(rows_, aksi) if x == "Reversal" and r["label"] == "Reversal"),
                            "tepat_cont": sum(1 for r, x in zip(rows_, aksi) if x == "Continuation" and r["label"] == "Continuation")}
    print(f"\n== {nama} (n {len(rows_)})")
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


res = {"tahap": {t: {"terpilih": hasil[t]["cfg"]["id"], "skor": hasil[t]["skor"]} for t in hasil}}
res["oof"] = ringkas(baris, "OOF 2019–2023")
res["oof_per_tahun"] = {y: {"ll_kaskade": float(np.mean([ll3(r["k"], r["label"]) for r in baris if r["tahun"] == y])),
                            "ll_A": float(np.mean([ll3(r["a"], r["label"]) for r in baris if r["tahun"] == y]))}
                        for y in TAHUN}
lebih = [y for y, v in res["oof_per_tahun"].items() if v["ll_kaskade"] < v["ll_A"]]
res["putusan"] = {"lipatan_kaskade_lebih_baik": lebih, "n": len(lebih), "syarat": 3, "lebih_baik": len(lebih) >= 3}
print("\nper tahun", res["oof_per_tahun"], "\nputusan", res["putusan"])

# ---------- 2024: model akhir kedua tahap pada seluruh dev, tanpa τ
data, _ = pembanding.data_latih(rows, dt.date(TAHUN[-1] + 1, 1, 1))
akhir = {}
for t in ("N", "D"):
    d_ = [r for r in data if ikut(t, r)]
    akhir[t] = latih([r["x"] for r in d_], [target(t, r) for r in d_], hasil[t]["cfg"])
(OUT / "model_akhir").mkdir(exist_ok=True)
for t in ("N", "D"):
    d_ = [r for r in data if ikut(t, r)]
    akhir[t].save_model(str(OUT / "model_akhir" / f"model_{t}.txt"))
    ll_in = float(np.mean([ll_biner(p_, target(t, r)) for r, p_ in zip(d_, akhir[t].predict(np.asarray([r["x"] for r in d_], float)))]))
    gain = akhir[t].feature_importance("gain"); tot = float(gain.sum())
    nama = ablation.kolom(BLOK_A)
    res.setdefault("model_akhir", {})[t] = {
        "konfigurasi": hasil[t]["cfg"]["id"], "n_latih": len(d_), "n_positif": int(sum(target(t, r) for r in d_)),
        "jumlah_pohon": akhir[t].num_trees(), "log_loss_dalam_sampel": ll_in, "log_loss_oof": hasil[t]["skor"][hasil[t]["cfg"]["id"]],
        "sha256": common.sha256_file(OUT / "model_akhir" / f"model_{t}.txt"),
        "gain": {n: float(g) / tot for n, g in zip(nama, gain)}}
cal = muat("calib")
labc = {r["event_id"]: r for r in common.load_model_csv(RUN / "data" / "labels_calib.csv")}
Am = lgb.Booster(model_file=str(E / "model_akhir" / "model_A.txt"))
X = np.asarray([r["x"] for r in cal], float)
pn, pdd, pa = akhir["N"].predict(X), akhir["D"].predict(X), Am.predict(X)
bc = []
for r, a1, a2, a3 in zip(cal, pn, pdd, pa):
    L = labc[r["event_id"]]; pa_ = [float(x) for x in a3]
    bc.append({"event_id": r["event_id"], "session_date": r["session_date"], "tahun": 2024, "label": L["label"],
               "R_rev": float(L["R_rev"]), "R_cont": float(L["R_cont"]), "k": gabung(float(a1), float(a2)),
               "a": pa_, "pd": float(a2), "sa": pa_[0] / (pa_[0] + pa_[1])})
acuan = param["model"]["A"]["calib"]["sebelum"]["log_loss"]
cek = float(np.mean([ll3(r["a"], r["label"]) for r in bc]))
assert abs(cek - acuan) < 1e-9, (cek, acuan)
res["calib"] = ringkas(bc, "Validasi 2024 (tanpa τ)")
with open(OUT / "kaskade_oof.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["event_id", "session_date", "label", "k_p_rev", "k_p_cont", "k_p_net", "p_D"])
    for r in baris:
        w.writerow([r["event_id"], r["session_date"], r["label"], *r["k"], r["pd"]])
with open(OUT / "kaskade_calib.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["event_id", "session_date", "label", "k_p_rev", "k_p_cont", "k_p_net", "p_D"])
    for r in bc:
        w.writerow([r["event_id"], r["session_date"], r["label"], *r["k"], r["pd"]])
(OUT / "kaskade.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
print("[selesai]", OUT)
