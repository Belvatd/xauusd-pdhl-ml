"""Bootstrap klaster mingguan untuk RQ1 dan RQ2.

Ketetapan (`docs/KETETAPAN_PENELITIAN.md` §8): klaster mingguan, 2.000 ulangan, seed 20261117,
statistik = rata-rata per event, indeks ulangan bersama, interval persentil 95%. Rinciannya:

- minggu = Senin dari `session_date`, diurutkan naik;
- pembangkit `random.Random(seed)`; setiap ulangan menarik `n_minggu` kali `randrange(n_minggu)`,
  ulangan demi ulangan;
- kuantil persentil dengan interpolasi linear;
- satu matriks indeks dipakai untuk semua deret (kedua model, kedua RQ, semua spread).

Penjumlahan memakai `math.fsum` agar hasilnya sama di semua versi Python.
"""
import datetime as dt
import math
import random


def week_start(session_date):
    """Senin (ISO) dari minggu kalender `session_date`."""
    d = dt.date.fromisoformat(session_date)
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def kuantil(urut, q):
    """Kuantil deret terurut dengan interpolasi linear (sama dengan numpy 'linear')."""
    if not urut:
        raise ValueError("kuantil butuh deret tidak kosong")
    h = (len(urut) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(urut) - 1)
    return urut[lo] + (h - lo) * (urut[hi] - urut[lo])


def indeks_bootstrap(n_minggu, n, seed):
    """Indeks minggu setiap ulangan; satu matriks dipakai bersama oleh semua deret."""
    if n_minggu < 1 or n < 1:
        raise ValueError(f"n_minggu dan n harus >= 1, didapat {n_minggu}, {n}")
    rng = random.Random(seed)
    return [[rng.randrange(n_minggu) for _ in range(n_minggu)] for _ in range(n)]


def klaster(tanggal):
    """(daftar minggu terurut, indeks minggu setiap event) dari `session_date` per event."""
    minggu = sorted({week_start(t) for t in tanggal})
    pos = {w: i for i, w in enumerate(minggu)}
    return minggu, [pos[week_start(t)] for t in tanggal]


def _jumlah_per_minggu(nilai, ke, n_minggu):
    isi = [[] for _ in range(n_minggu)]
    for i, x in zip(ke, nilai):
        isi[i].append(x)
    return [math.fsum(v) for v in isi]


def selang(seri, tanggal, indeks, tingkat=0.95, tingkat_lain=()):
    """Rata-rata per event dan interval persentil setiap deret {nama: [nilai per event]}.

    `tanggal` = session_date per event, urutannya sama dengan setiap deret. Mengembalikan
    ({nama: {...}}, n_minggu). `tingkat_lain` menambah interval pada tingkat lain (sensitivitas)."""
    minggu, ke = klaster(tanggal)
    n_minggu = len(minggu)
    if any(len(u) != n_minggu or max(u) >= n_minggu for u in indeks):
        raise ValueError("matriks indeks tidak cocok dengan jumlah minggu data")
    hitung = [0] * n_minggu
    for i in ke:
        hitung[i] += 1
    penyebut = [sum(hitung[i] for i in u) for u in indeks]
    out = {}
    for nama, v in seri.items():
        if len(v) != len(tanggal):
            raise ValueError(f"deret {nama}: {len(v)} nilai untuk {len(tanggal)} event")
        jumlah = _jumlah_per_minggu(v, ke, n_minggu)
        stat = sorted(math.fsum(jumlah[i] for i in u) / n for u, n in zip(indeks, penyebut))
        a = (1 - tingkat) / 2
        hasil = {"rerata": math.fsum(v) / len(v), "ik_bawah": kuantil(stat, a),
                 "ik_atas": kuantil(stat, 1 - a), "n": len(v),
                 "prop_negatif": sum(s < 0 for s in stat) / len(stat),
                 "prop_positif": sum(s > 0 for s in stat) / len(stat)}
        for t in tingkat_lain:
            b = (1 - t) / 2
            hasil[f"ik_{t:g}"] = [kuantil(stat, b), kuantil(stat, 1 - b)]
        out[nama] = hasil
    return out, n_minggu
