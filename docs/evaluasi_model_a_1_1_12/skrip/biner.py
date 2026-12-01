"""Metrik biner Reversal vs Continuation (event Netral dikeluarkan) untuk label 1/1/12, yang praktis biner.

Tebakan = Reversal bila p_rev > p_cont. Dibandingkan dengan selalu-Continuation. IK 95% bootstrap klaster
mingguan (1.000 ulangan, seed 20261117). Juga menggambar matriks konfusi biner (k10).

    python biner.py <folder baris> <folder keluaran>
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024", "uji": "Uji 2025–Jul 2026"}
SET = {k: v for k, v in SET.items() if (SRC / f"baris_{k}.csv").is_file()}   # himpunan tanpa berkas dilewati


def muat(s):
    with open(SRC / f"baris_{s}.csv", encoding="utf-8") as f:
        R = [r for r in csv.DictReader(f) if r["label"] != "Netral"]
    y = np.array([r["label"] == "Reversal" for r in R])
    yh = np.array([float(r["m_p_rev"]) > float(r["m_p_cont"]) for r in R])
    return y, yh, [r["session_date"] for r in R]


def metrik(y, yh):
    tp, tn = int((y & yh).sum()), int((~y & ~yh).sum())
    fp, fn = int((~y & yh).sum()), int((y & ~yh).sum())
    n = tp + tn + fp + fn
    acc = (tp + tn) / n
    rec_r, rec_c = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"akurasi": acc, "balanced_accuracy": (rec_r + rec_c) / 2,
            "kappa": (acc - pe) / (1 - pe) if pe < 1 else 0.0,
            "mcc": (tp * tn - fp * fn) / den if den > 0 else 0.0,
            "presisi_rev": tp / (tp + fp) if tp + fp else None, "recall_rev": rec_r,
            "presisi_cont": tn / (tn + fn) if tn + fn else None, "recall_cont": rec_c,
            "konfusi": [[tp, fn], [fp, tn]], "n": n}


def ik(y, yh, tgl, kunci):
    grup = {}
    for i, t in enumerate(tgl):
        d = dt.date.fromisoformat(t)
        grup.setdefault((d - dt.timedelta(days=d.weekday())).isoformat(), []).append(i)
    blok = list(grup.values())
    rng = np.random.default_rng(20261117)
    out = []
    for _ in range(1000):
        idx = np.concatenate([blok[b] for b in rng.integers(0, len(blok), len(blok))])
        out.append(metrik(y[idx], yh[idx])[kunci])
    return np.percentile(out, [2.5, 97.5]).tolist()


H = {}
for s in SET:
    y, yh, tgl = muat(s)
    h = metrik(y, yh)
    h["ik"] = {k: ik(y, yh, tgl, k) for k in ("akurasi", "balanced_accuracy", "kappa", "mcc")}
    h["mayoritas"] = metrik(y, np.zeros_like(y))
    H[s] = h
    print(SET[s], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items() if k not in ("ik", "mayoritas")},
          {k: [round(a, 3) for a in v] for k, v in h["ik"].items()}, "maj akurasi", round(h["mayoritas"]["akurasi"], 3))
(OUT / "biner.json").write_text(json.dumps(H, indent=1, ensure_ascii=False))
fig, axs = plt.subplots(1, len(SET), figsize=(10 * len(SET) / 3, 3.4), facecolor="#fcfcfb")
for ax, s in zip(axs, SET):
    M = np.array(H[s]["konfusi"])
    R_ = M / M.sum(1, keepdims=True)
    ax.imshow(R_, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]}\n{R_[i, j] * 100:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if R_[i, j] > .55 else "#0b0b0b")
    ax.set_xticks([0, 1], ["Rev", "Cont"])
    ax.set_yticks([0, 1], ["Rev", "Cont"])
    ax.set_xlabel("tebakan (p_rev > p_cont)")
    ax.set_ylabel("aktual")
    ax.set_title(f"{SET[s]}\nakurasi {H[s]['akurasi']:.3f} · MCC {H[s]['mcc']:.3f}".replace(".", ","), fontsize=9.5)
fig.suptitle("Matriks konfusi biner Reversal vs Continuation (Netral dikeluarkan)", x=.01, y=1.06, ha="left",
             fontsize=11.5, fontweight="bold")
fig.savefig(OUT / "k10_konfusi_biner.png", dpi=160, bbox_inches="tight")
