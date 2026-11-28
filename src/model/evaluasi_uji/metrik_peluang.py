"""Metrik kualitas peluang (RQ1): utama, pendukung probabilistik, dan pendukung klasifikasi.

Definisi (`docs/KETETAPAN_PENELITIAN.md` §6): log loss, Brier, ECE per kelas, reliabilitas, matriks
konfusi argmax, precision/recall/F1, macro-F1, ROC-AUC dan PR-AUC satu-lawan-semua. Konvensi (§10):

- seri argmax dimenangkan kelas yang lebih dulu pada urutan Kunci-1 [Reversal, Continuation, Netral];
- F1 dengan penyebut nol dihitung 0; precision/recall dengan penyebut nol bernilai `None`
  (dilaporkan kosong);
- ROC-AUC = statistik Mann–Whitney dengan peringkat rata-rata untuk skor seri;
- PR-AUC = average precision, ambang pada setiap nilai skor yang berbeda.

Semua penjumlahan memakai `math.fsum` agar hasil sama di Python 3.10 dan 3.13.
"""
import math

from pdhl_data.common import CLASSES


def rerata(xs):
    return math.fsum(xs) / len(xs) if xs else None


def log_loss(peluang, label, clip):
    """−ln p(label); peluang dipotong ke [clip, 1] lalu dinormalkan ulang."""
    if label not in CLASSES:
        raise ValueError(f"label tidak dikenal {label!r}")
    p = [min(max(x, clip), 1.0) for x in peluang]
    return -math.log(p[CLASSES.index(label)] / math.fsum(p))


def brier(P, labels):
    """Brier multikelas (1/N) Σ_i Σ_c (p_ic − y_ic)², rentang 0–2."""
    return math.fsum((p[j] - (CLASSES[j] == y)) ** 2
                     for p, y in zip(P, labels) for j in range(len(CLASSES))) / len(P)


def reliabilitas(P, labels, n_bin):
    """Per kelas (satu-lawan-semua): n, peluang rata-rata, dan frekuensi teramati per bin."""
    out = {}
    for j, k in enumerate(CLASSES):
        isi = [[] for _ in range(n_bin)]
        for p, y in zip(P, labels):
            isi[min(int(p[j] * n_bin), n_bin - 1)].append((p[j], y == k))
        out[k] = [{"bin": i, "batas": [i / n_bin, (i + 1) / n_bin], "n": len(b),
                   "p_rerata": rerata([v for v, _ in b]),
                   "frek": sum(o for _, o in b) / len(b) if b else None}
                  for i, b in enumerate(isi)]
    return out


def ece(P, labels, n_bin, rel=None):
    """ECE per kelas: Σ_bin (n_bin/N)·|p̄ − frekuensi|."""
    rel = rel or reliabilitas(P, labels, n_bin)
    return {k: math.fsum(b["n"] * abs(b["p_rerata"] - b["frek"]) for b in rel[k] if b["n"]) / len(P)
            for k in CLASSES}


def ringkas(P, labels, clip, n_bin, dengan_reliabilitas=True):
    if not P or len(P) != len(labels):
        raise ValueError("butuh peluang dan label dengan jumlah sama (> 0)")
    rel = reliabilitas(P, labels, n_bin)
    out = {"n": len(P), "log_loss": rerata([log_loss(p, y, clip) for p, y in zip(P, labels)]),
           "brier": brier(P, labels), "ece": ece(P, labels, n_bin, rel)}
    return {**out, "reliabilitas": rel} if dengan_reliabilitas else out


# ---------------------------------------------------------------- klasifikasi (pendukung)
def argmax_kelas(p):
    """Kelas berpeluang tertinggi; seri dimenangkan kelas yang lebih dulu pada urutan Kunci-1."""
    return CLASSES[max(range(len(CLASSES)), key=lambda j: (p[j], -j))]


def konfusi(P, labels):
    """Matriks {kelas aktual: {kelas prediksi: n}}."""
    m = {a: {b: 0 for b in CLASSES} for a in CLASSES}
    for p, y in zip(P, labels):
        m[y][argmax_kelas(p)] += 1
    return m


def auc_roc(skor, positif):
    """ROC-AUC lewat peringkat rata-rata (Mann–Whitney); None bila hanya satu kelas."""
    n_pos = sum(positif)
    n_neg = len(positif) - n_pos
    if not n_pos or not n_neg:
        return None
    urut = sorted(range(len(skor)), key=lambda i: skor[i])
    jumlah_pos, i = 0.0, 0
    while i < len(urut):
        j = i
        while j + 1 < len(urut) and skor[urut[j + 1]] == skor[urut[i]]:
            j += 1
        peringkat = (i + j) / 2 + 1                     # peringkat rata-rata blok seri (1-basis)
        jumlah_pos += peringkat * sum(positif[urut[t]] for t in range(i, j + 1))
        i = j + 1
    return (jumlah_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auc_pr(skor, positif):
    """Average precision: Σ (recall_k − recall_{k−1})·precision_k di setiap nilai skor berbeda."""
    n_pos = sum(positif)
    if not n_pos:
        return None
    urut = sorted(range(len(skor)), key=lambda i: -skor[i])
    tp = fp = 0
    ap, recall_lama, i = [], 0.0, 0
    while i < len(urut):
        j = i
        while j + 1 < len(urut) and skor[urut[j + 1]] == skor[urut[i]]:
            j += 1
        for t in range(i, j + 1):
            tp += positif[urut[t]]
            fp += not positif[urut[t]]
        recall = tp / n_pos
        ap.append((recall - recall_lama) * tp / (tp + fp))
        recall_lama, i = recall, j + 1
    return math.fsum(ap)


def klasifikasi(P, labels):
    """Matriks konfusi, precision/recall/F1 per kelas, macro-F1, akurasi, ROC-AUC, PR-AUC."""
    m = konfusi(P, labels)
    n = len(labels)
    per = {}
    for j, k in enumerate(CLASSES):
        tp = m[k][k]
        n_pred = sum(m[a][k] for a in CLASSES)
        n_aktual = sum(m[k].values())
        prec = tp / n_pred if n_pred else None
        rec = tp / n_aktual if n_aktual else None
        f1 = 2 * tp / (n_pred + n_aktual) if n_pred + n_aktual else 0.0
        pos = [y == k for y in labels]
        skor = [p[j] for p in P]
        per[k] = {"precision": prec, "recall": rec, "f1": f1, "n_prediksi": n_pred,
                  "n_aktual": n_aktual, "prevalensi": n_aktual / n,
                  "roc_auc": auc_roc(skor, pos), "pr_auc": auc_pr(skor, pos)}
    return {"konfusi": m, "per_kelas": per,
            "macro_f1": math.fsum(v["f1"] for v in per.values()) / len(CLASSES),
            "akurasi": sum(m[k][k] for k in CLASSES) / n}
