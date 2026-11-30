"""AUC latih vs validasi untuk model dengan kapasitas makin besar, dengan kontrol label diacak.

Tugas: Reversal vs Continuation (Netral dibuang) dan, sebagai kontrol positif, Netral vs lainnya.
Lipatan walk-forward 2019–2023 (latih = semua tahun dev sebelumnya). Untuk setiap model:
- AUC latih (in-sample) dan AUC validasi (gabungan 5 tahun validasi);
- hal yang sama dengan label latih diacak (5 kali): mengukur seberapa jauh model bisa "menghafal"
  derau. Bila AUC latih label asli ≈ AUC latih label acak, AUC latih yang tinggi hanya hafalan.

    python kapasitas.py <runs/tesis> <keluaran.json> lgbm   (venv dengan LightGBM)
    python kapasitas.py <runs/tesis> <keluaran.json> rf     (venv dengan scikit-learn)
"""
import json
import sys

import numpy as np

from data_diag import auc, lipatan, muat

N_ACAK = 5


def model_lgbm():
    import lightgbm as lgb
    umum = dict(objective="binary", verbose=-1, seed=1, deterministic=True, force_row_wise=True, num_threads=4)
    cfg = {
        "LGBM model A (kedalaman 2, 100 pohon, min 50/daun)":
            dict(max_depth=2, num_leaves=4, learning_rate=0.05, min_data_in_leaf=50, n=100),
        "LGBM sedang (kedalaman 6, 300 pohon, min 20/daun)":
            dict(max_depth=6, num_leaves=63, learning_rate=0.05, min_data_in_leaf=20, n=300),
        "LGBM sangat fleksibel (255 daun, 1000 pohon, min 1/daun, tanpa regularisasi)":
            dict(max_depth=-1, num_leaves=255, learning_rate=0.1, min_data_in_leaf=1,
                 min_sum_hessian_in_leaf=1e-6, lambda_l1=0, lambda_l2=0, min_gain_to_split=0, n=1000),
    }

    def bangun(p):
        p = dict(p)
        n = p.pop("n")

        def latih(X, y):
            b = lgb.train({**umum, **p}, lgb.Dataset(X, label=y.astype(int)), num_boost_round=n)
            return b.predict
        return latih
    return {k: bangun(v) for k, v in cfg.items()}


def model_rf():
    from sklearn.ensemble import RandomForestClassifier

    def bangun(**kw):
        def latih(X, y):
            m = RandomForestClassifier(n_estimators=500, random_state=1, n_jobs=-1, **kw).fit(X, y)
            return lambda Z: m.predict_proba(Z)[:, 1]
        return latih
    return {"Random Forest teregularisasi (min 20/daun)": bangun(min_samples_leaf=20),
            "Random Forest penuh (pohon tanpa batas, min 1/daun)": bangun(min_samples_leaf=1)}


def nilai(latih, X, y, tahun, acak=None):
    """(AUC latih rata-rata per lipatan, AUC validasi gabungan)."""
    a_latih, skor_v, y_v = [], [], []
    for k, (_, tr, va) in enumerate(lipatan(tahun)):
        yt = y[tr]
        if acak is not None:
            yt = np.random.default_rng(1000 * acak + k).permutation(yt)
        f = latih(X[tr], yt)
        a_latih.append(auc(f(X[tr]), yt))
        skor_v += list(f(X[va]))
        y_v += list(y[va])
    return float(np.mean(a_latih)), auc(skor_v, y_v)


def main(runs, keluar, jenis):
    X, lab, tahun, _ = muat(runs)
    model = model_lgbm() if jenis == "lgbm" else model_rf()
    tugas = {}
    m = lab != "Netral"
    tugas["Reversal vs Continuation"] = (X[m], lab[m] == "Reversal", tahun[m])
    tugas["Netral vs lainnya (kontrol positif)"] = (X, lab == "Netral", tahun)
    hasil = {}
    for t, (Xt, yt, th) in tugas.items():
        for nama, latih in model.items():
            asli = nilai(latih, Xt, yt, th)
            acak = [nilai(latih, Xt, yt, th, acak=s) for s in range(N_ACAK)]
            hasil[f"{t} | {nama}"] = {
                "auc_latih": asli[0], "auc_validasi": asli[1],
                "acak_auc_latih": float(np.mean([a[0] for a in acak])),
                "acak_auc_validasi": float(np.mean([a[1] for a in acak])),
                "acak_auc_validasi_min_maks": [float(min(a[1] for a in acak)),
                                               float(max(a[1] for a in acak))]}
            h = hasil[f"{t} | {nama}"]
            print(f"{t} | {nama}: latih {h['auc_latih']:.3f} (acak {h['acak_auc_latih']:.3f}) | "
                  f"validasi {h['auc_validasi']:.3f} (acak {h['acak_auc_validasi']:.3f})", flush=True)
    with open(keluar, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
