"""Metrik hasil seleksi sesudah biaya (RQ2).

Definisi: `docs/KETETAPAN_PENELITIAN.md` §7. Untuk setiap event i dan strategi (SM, S0, S1):

    R bersih_i(S) = R_i − S · c_i
    c_i = 1/(b·ATR_i) untuk Reversal, 1/(a·ATR_i) untuk Continuation, 0 untuk Abstain

S dalam USD per oz. Ukuran utama = rata-rata R bersih per event (abstain = 0). Spread impas
S* = Σ R_i / Σ c_i; bila Σ R_i ≤ 0 strategi dilaporkan tidak impas. Konvensi tambahan
(§10): urutan event untuk R kumulatif = (`decision_ts_ny`, `event_id`); maximum
drawdown = penurunan terbesar R kumulatif dari puncak sebelumnya, dengan titik awal 0.
"""
import math

ABSTAIN = "Abstain"
AKSI = ("Reversal", "Continuation", ABSTAIN)
LEBIH_BAIK, LEBIH_BURUK, TIDAK_SIMPUL = "lebih baik", "lebih buruk", "tidak dapat disimpulkan"


def r_kotor(rek, r_rev, r_cont):
    if rek not in AKSI:
        raise ValueError(f"rekomendasi tidak dikenal {rek!r}")
    return {"Reversal": r_rev, "Continuation": r_cont, ABSTAIN: 0.0}[rek]


def koef_biaya(rek, atr, a, b):
    """Koefisien biaya dalam R per 1 USD spread."""
    if rek not in AKSI:
        raise ValueError(f"rekomendasi tidak dikenal {rek!r}")
    if not atr > 0:
        raise ValueError(f"ATR harus > 0, didapat {atr}")
    return {"Reversal": 1.0 / (b * atr), "Continuation": 1.0 / (a * atr), ABSTAIN: 0.0}[rek]


def deret(reks, rows, a, b):
    """(R kotor per event, koefisien biaya per event) untuk satu strategi."""
    if len(reks) != len(rows):
        raise ValueError(f"{len(reks)} rekomendasi untuk {len(rows)} event")
    return ([r_kotor(k, r["R_rev"], r["R_cont"]) for k, r in zip(reks, rows)],
            [koef_biaya(k, r["atr"], a, b) for k, r in zip(reks, rows)])


def bersih(R, c, spread):
    return [r - spread * k for r, k in zip(R, c)]


def ringkas(reks, R, c, spread, labels):
    """Cakupan, jumlah transaksi, dan R bersih per event/per transaksi pada satu spread."""
    n = len(reks)
    nb = bersih(R, c, spread)
    n_trans = sum(k != ABSTAIN for k in reks)
    n_rev = reks.count("Reversal")
    benar_rev = sum(k == "Reversal" and y == "Reversal" for k, y in zip(reks, labels))
    total = math.fsum(nb)
    return {"n": n, "n_rev": n_rev, "n_cont": reks.count("Continuation"),
            "n_abstain": reks.count(ABSTAIN), "n_transaksi": n_trans, "cakupan": n_trans / n,
            "total_r": total, "r_per_event": total / n,
            "r_per_transaksi": total / n_trans if n_trans else None,
            "presisi_reversal": benar_rev / n_rev if n_rev else None}


def impas(R, c):
    """Spread impas satu strategi: S* = Σ R / Σ c; None bila tidak impas atau tanpa transaksi."""
    sum_r, sum_c = math.fsum(R), math.fsum(c)
    if sum_c <= 0:
        return {"sum_R": sum_r, "sum_c": sum_c, "S_impas": None, "status": "tanpa transaksi"}
    if sum_r <= 0:
        return {"sum_R": sum_r, "sum_c": sum_c, "S_impas": None, "status": "tidak impas"}
    return {"sum_R": sum_r, "sum_c": sum_c, "S_impas": sum_r / sum_c, "status": "impas"}


def impas_selisih(R_a, c_a, R_b, c_b):
    """Spread impas selisih A − B: S*Δ = ΔR̄(0) / Δc̄, beserta arah keunggulannya."""
    n = len(R_a)
    d_r = (math.fsum(R_a) - math.fsum(R_b)) / n
    d_c = (math.fsum(c_a) - math.fsum(c_b)) / n
    if d_c == 0:
        status = "selisih tidak bergantung spread" + (
            " (A unggul di semua S)" if d_r > 0 else " (A tidak unggul di S mana pun)")
        return {"delta_R0": d_r, "delta_c": d_c, "S_impas_selisih": None, "status": status}
    s = d_r / d_c
    if d_c > 0:
        status = f"A unggul untuk S < {s:.4f}" if d_r > 0 else "A tidak unggul di S >= 0 mana pun"
    else:
        status = ("A unggul di semua S >= 0 (keunggulan bertambah saat S naik)" if d_r > 0
                  else f"A unggul untuk S > {s:.4f}")
    return {"delta_R0": d_r, "delta_c": d_c, "S_impas_selisih": s, "status": status}


def drawdown(nilai):
    """R kumulatif dan maximum drawdown (R) atas deret yang sudah berurutan waktu."""
    kum, puncak, mdd, kurva = 0.0, 0.0, 0.0, []
    for x in nilai:
        kum += x
        puncak = max(puncak, kum)
        mdd = max(mdd, puncak - kum)
        kurva.append(kum)
    return {"r_kumulatif_akhir": kum, "maks_drawdown": mdd, "kurva": kurva}


def tafsir(ik_bawah, ik_atas):
    """Tafsir tiga arah selisih A − B dari interval 95%."""
    if ik_bawah > 0:
        return LEBIH_BAIK
    if ik_atas < 0:
        return LEBIH_BURUK
    return TIDAK_SIMPUL
