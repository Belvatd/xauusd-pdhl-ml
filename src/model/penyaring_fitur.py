"""Penyaring cepat calon fitur arah (Reversal vs Continuation) di data pengembangan.

Tujuannya menilai calon fitur dalam hitungan menit, sebelum masuk tahap rencana dan ablation.
Hanya event dev (session_date <= 2023-12-31) yang dibaca; kalibrasi 2024 dan data uji tidak
disentuh. Penyaring ini **bukan** bukti bahwa fitur membantu model. Fitur yang lolos tetap harus
dikunci di rencana, diuji pemotongan, lalu dinilai lewat ablation.

Kriteria otomatis (ambang di konstanta di bawah):

1. Memisahkan: IK 95% AUC arah (bootstrap klaster mingguan) tidak memuat 0,5, **dan** selisih porsi
   Reversal antara kuintil tertinggi dan terendah >= 10 poin persen. Kolom diskret (<= 10 nilai)
   dibandingkan per nilai, bukan per kuintil.
2. Konsisten: AUC arah per tahun berada di sisi 0,5 yang sama dengan AUC gabungan pada >= 6 dari
   8 tahun dev.
3. Bukan duplikat: |korelasi| tertinggi dengan kolom blok A < 0,5.

Opsi `--null N` (cek banyak-uji, gaya max-T Westfall–Young): label Reversal/Continuation event dev
diacak N kali; di setiap pengacakan diambil |AUC − 0,5| terbesar di antara semua kolom yang dinilai.
p banyak-uji sebuah kolom = porsi pengacakan yang maksimumnya >= |AUC − 0,5| kolom itu. Tiap kolom
tetap memakai event yang terisi saja.

Kriteria manual yang selalu diingatkan di laporan: mekanisme ditulis sebelum melihat data, bebas
bocor (uji pemotongan di kode fitur), dan bertahan di luar sampel (hanya lewat ablation dan uji).

Calon fitur harus dinyatakan relatif terhadap arah sentuhan (dikali d), seperti fitur lain, dan
dihitung point-in-time sampai bar keputusan.

Pemakaian (dari akar repo):

    PYTHONPATH=src python -m model.penyaring_fitur --kandidat calon.csv [--kolom a b] \\
        --runs runs/tesis --keluar hasil_saring/
"""
import argparse
import csv
import datetime as dt
import math
import random
import sys
from pathlib import Path

DEV_END = "2023-12-31"
N_BOOT, SEED = 1000, 20261117
AMBANG_SELISIH_KUINTIL = 0.10
AMBANG_TAHUN = 6
AMBANG_KORELASI = 0.5
FITUR_A = "model/eksplorasi_ms/data/fitur_ms_dev.csv"
LABEL = "data/labels_dev.csv"
BLOK_A_NUMERIK = ["c1_body_sentuhan", "c2_rentang_sentuhan", "f13_wick_penolakan", "f10_penetrasi",
                  "f09_posisi_close", "f03_jarak_level_open_sesi", "f06_rezim_volatilitas",
                  "f07_momentum_pendekatan", "d1_body_d1", "d2_wick_d1", "f02_rentang_hari_sebelumnya",
                  "a1_tren_harian_5", "a6_seberang_tersentuh", "f08_waktu_sejak_open_sesi",
                  "f01_jenis_level"]


# ---------------------------------------------------------------- statistik
def auc(skor, pos):
    """ROC-AUC Mann–Whitney dengan peringkat rata-rata untuk nilai seri; None bila satu kelas."""
    n1 = sum(pos)
    n0 = len(pos) - n1
    if not n1 or not n0:
        return None
    urut = sorted(range(len(skor)), key=lambda i: skor[i])
    jum, i = 0.0, 0
    while i < len(urut):
        j = i
        while j + 1 < len(urut) and skor[urut[j + 1]] == skor[urut[i]]:
            j += 1
        jum += ((i + j) / 2 + 1) * sum(pos[urut[t]] for t in range(i, j + 1))
        i = j + 1
    return (jum - n1 * (n1 + 1) / 2) / (n1 * n0)


def se_hanley(a, n1, n0):
    """Galat baku AUC (Hanley & McNeil 1982)."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def minggu(tanggal):
    d = dt.date.fromisoformat(tanggal)
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def ik_bootstrap(x, y, tgl, n=N_BOOT, seed=SEED):
    """IK 95% AUC dengan bootstrap klaster mingguan."""
    grup = {}
    for i, t in enumerate(tgl):
        grup.setdefault(minggu(t), []).append(i)
    blok = list(grup.values())
    rng = random.Random(seed)
    nilai = []
    for _ in range(n):
        idx = [i for _ in blok for i in rng.choice(blok)]
        a = auc([x[i] for i in idx], [y[i] for i in idx])
        if a is not None:
            nilai.append(a)
    nilai.sort()
    return nilai[int(.025 * len(nilai))], nilai[int(.975 * len(nilai)) - 1]


def korelasi(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if not sx or not sy:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


MAKS_NILAI_DISKRET = 10


def kuintil(x, y):
    """Porsi Reversal per kuintil x (y = True bila Reversal). Batas kuintil dari nilai x.

    Kolom diskret (<= MAKS_NILAI_DISKRET nilai berbeda, misalnya biner atau cacah) dikelompokkan per
    nilai, karena nilai seri menyatukan kuintil. Kelompok dengan < 20 event dibuang."""
    nilai = sorted(set(x))
    if len(nilai) <= MAKS_NILAI_DISKRET:
        out = []
        for i, v0 in enumerate(nilai):
            sel = [v for a, v in zip(x, y) if a == v0]
            if len(sel) >= 20:
                k = sum(sel)
                out.append({"q": i + 1, "label": f"={v0:g}", "n": len(sel), "porsi": k / len(sel),
                            "ik": wilson(k, len(sel))})
        return out
    urut = sorted(x)
    tepi = sorted({urut[min(len(urut) - 1, int(q * len(urut)))] for q in (.2, .4, .6, .8)})
    out = []
    for b in range(len(tepi) + 1):
        lo = tepi[b - 1] if b else -math.inf
        hi = tepi[b] if b < len(tepi) else math.inf
        sel = [v for a, v in zip(x, y) if lo <= a < hi] if b < len(tepi) else \
              [v for a, v in zip(x, y) if a >= lo]
        if len(sel) >= 20:
            k = sum(sel)
            out.append({"q": b + 1, "label": f"Q{b + 1}", "n": len(sel), "porsi": k / len(sel),
                        "ik": wilson(k, len(sel))})
    return out


# ---------------------------------------------------------------- data
def _angka(v):
    v = v.strip()
    if v == "":
        return None
    if v.lower() in ("true", "false"):
        return float(v.lower() == "true")
    return float(v)


def _baca_kandidat(kandidat, label):
    """Gabungkan satu atau beberapa berkas kandidat (event_id + kolom) menjadi satu baris per event."""
    kandidat = [kandidat] if isinstance(kandidat, (str, Path)) else list(kandidat)
    baris, kolom_semua = {}, []
    for path in kandidat:
        with open(path, encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if "event_id" not in rd.fieldnames:
                raise SystemExit(f"{path}: kolom event_id tidak ada")
            baru = [c for c in rd.fieldnames if c != "event_id"]
            ganda = [c for c in baru if c in kolom_semua]
            if ganda:
                raise SystemExit(f"kolom ganda antarberkas kandidat: {ganda}")
            kolom_semua += baru
            for r in rd:
                if r["event_id"] in label:
                    baris.setdefault(r["event_id"], {}).update({c: r[c] for c in baru})
    return baris, kolom_semua


def nama_label(runs_label):
    """Teks label a/b/T dari berkas label (misalnya "2/1/8")."""
    with open(runs_label / LABEL, encoding="utf-8") as f:
        r = next(csv.DictReader(f))
    if not all(r.get(k) for k in ("a", "b", "T")):
        return "(a/b/T tidak tercatat di berkas label)"
    g = lambda v: f"{float(v):g}"  # noqa: E731
    return f"{g(r['a'])}/{g(r['b'])}/{g(r['T'])}"


def muat(runs, kandidat, kolom, runs_label=None):
    """Label dari `runs_label` (bawaan: `runs`); blok A untuk cek duplikat selalu dari `runs`."""
    with open((runs_label or runs) / LABEL, encoding="utf-8") as f:
        label = {r["event_id"]: (r["label"], r["session_date"]) for r in csv.DictReader(f)
                 if r["session_date"] <= DEV_END}
    with open(runs / FITUR_A, encoding="utf-8") as f:
        blok_a = {r["event_id"]: r for r in csv.DictReader(f)}
    baris, kolom_semua = _baca_kandidat(kandidat, label)
    kolom = kolom or kolom_semua
    hilang = [c for c in kolom if c not in kolom_semua]
    if hilang:
        raise SystemExit(f"kolom tidak ada di berkas kandidat: {hilang}")
    calon = {}
    for eid, r in baris.items():
        if any(c not in r for c in kolom):
            raise SystemExit(f"{eid}: tidak ada di semua berkas kandidat")
        try:
            calon[eid] = {c: _angka(r[c]) for c in kolom}
        except ValueError as exc:
            raise SystemExit(f"{eid}: nilai bukan angka ({exc}); kodekan kategori "
                             "sebagai angka atau satu kolom per kategori") from None
    if not calon:
        raise SystemExit("tidak ada event dev yang cocok dengan berkas kandidat")
    return label, blok_a, calon, kolom


# ---------------------------------------------------------------- penilaian
def nilai_satu(c, label, blok_a, calon):
    ids = [i for i in calon if calon[i][c] is not None]
    terisi = len(ids) / len(label)
    arah = [i for i in ids if label[i][0] != "Netral"]
    x = [calon[i][c] for i in arah]
    y = [label[i][0] == "Reversal" for i in arah]
    tgl = [label[i][1] for i in arah]
    a = auc(x, y)
    if a is None:
        raise SystemExit(f"{c}: AUC tidak terdefinisi (hanya satu kelas)")
    ik = ik_bootstrap(x, y, tgl)
    per_tahun = {}
    for th in sorted({t[:4] for t in tgl}):
        sel = [k for k, t in enumerate(tgl) if t[:4] == th]
        n1 = sum(y[k] for k in sel)
        n0 = len(sel) - n1
        at = auc([x[k] for k in sel], [y[k] for k in sel])
        if at is not None:
            se = se_hanley(at, n1, n0)
            per_tahun[th] = {"auc": at, "ik": (at - 1.96 * se, at + 1.96 * se), "n": len(sel)}
    sisi = [(v["auc"] - .5) * (a - .5) > 0 for v in per_tahun.values()]
    kui = kuintil(x, y)
    selisih = max(k["porsi"] for k in kui) - min(k["porsi"] for k in kui) if kui else 0.0
    kor = {}
    for b in BLOK_A_NUMERIK:
        if b == c:
            continue
        pas = [(calon[i][c], float(blok_a[i][b])) for i in ids if i in blok_a and blok_a[i][b] != ""]
        if len(pas) > 30:
            kor[b] = korelasi(*zip(*pas))
    top = max(kor.items(), key=lambda kv: abs(kv[1])) if kor else (None, 0.0)
    an = auc([calon[i][c] for i in ids], [label[i][0] == "Netral" for i in ids])
    k1 = (ik[0] > .5 or ik[1] < .5) and selisih >= AMBANG_SELISIH_KUINTIL
    k2 = sum(sisi) >= AMBANG_TAHUN
    k3 = abs(top[1]) < AMBANG_KORELASI
    return {"kolom": c, "terisi": terisi, "n_arah": len(arah), "auc_arah": a, "ik_arah": ik,
            "per_tahun": per_tahun, "tahun_searah": sum(sisi), "n_tahun": len(sisi),
            "kuintil": kui, "selisih_kuintil": selisih, "korelasi_tertinggi": top, "auc_netral": an,
            "lolos": {"memisahkan": k1, "konsisten": k2, "bukan_duplikat": k3},
            "layak_ablation": k1 and k2 and k3, "_x": [calon[i][c] for i in ids],
            "_lab": [label[i][0] for i in ids]}


def null_maks(label, calon, kolom, n, seed=SEED):
    """p banyak-uji per kolom (max-T) dan sebaran maksimum |AUC − 0,5| dari label acak."""
    import numpy as np
    ids = [i for i in calon if label[i][0] != "Netral"]
    y = np.array([label[i][0] == "Reversal" for i in ids])
    per = []
    for c in kolom:
        idx = np.array([k for k, i in enumerate(ids) if calon[i][c] is not None])
        x = np.array([calon[ids[k]][c] for k in idx])
        o = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        s, i = x[o], 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            r[o[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        per.append((idx, r))

    def dev(yy):
        out = []
        for idx, r in per:
            yc = yy[idx]
            n1 = yc.sum()
            n0 = len(yc) - n1
            out.append(abs((r[yc].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) - .5))
        return np.array(out)
    obs = dev(y)
    rng = np.random.default_rng(seed)
    maks = np.array([dev(rng.permutation(y)).max() for _ in range(n)])
    return {"p": {c: float((maks >= o).mean()) for c, o in zip(kolom, obs)},
            "maks_null_p95": float(np.percentile(maks, 95)), "n": n}


# ---------------------------------------------------------------- keluaran
def gambar(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surf, ink2, grid = "#fcfcfb", "#52514e", "#e4e3df"
    warna = {"Reversal": "#2a78d6", "Continuation": "#eb6834", "Netral": "#1baf7a"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), facecolor=surf)
    kui = h["kuintil"]
    ax = axs[0]
    ax.errorbar([k["q"] for k in kui], [k["porsi"] for k in kui],
                yerr=[[k["porsi"] - k["ik"][0] for k in kui], [k["ik"][1] - k["porsi"] for k in kui]],
                fmt="o-", color=warna["Reversal"], capsize=2)
    ax.axhline(1 / 3, color=ink2, ls="--", lw=1)
    ax.set_xticks([k["q"] for k in kui], [k["label"] for k in kui])
    ax.set_ylim(0, .6)
    ax.set_title(f"Porsi Reversal per kuintil (selisih {h['selisih_kuintil']:.0%})", loc="left",
                 fontsize=9)
    ax = axs[1]
    th = list(h["per_tahun"])
    v = [h["per_tahun"][t] for t in th]
    ax.errorbar(range(len(th)), [p["auc"] for p in v],
                yerr=[[p["auc"] - p["ik"][0] for p in v], [p["ik"][1] - p["auc"] for p in v]],
                fmt="o", color=warna["Reversal"], capsize=2)
    ax.axhline(.5, color=ink2, ls="--", lw=1)
    ax.axhline(h["auc_arah"], color=warna["Continuation"], ls=":", lw=1.2)
    ax.set_xticks(range(len(th)), th, fontsize=8)
    ax.set_ylim(.2, .8)
    ax.set_title(f"AUC arah per tahun ({h['tahun_searah']}/{h['n_tahun']} searah)", loc="left",
                 fontsize=9)
    ax = axs[2]
    x = h["_x"]
    lo, hi = sorted(x)[int(.01 * len(x))], sorted(x)[int(.99 * len(x)) - 1]
    bins = [lo + (hi - lo) * i / 25 for i in range(26)] if hi > lo else 10
    for k, w in warna.items():
        xs = [min(max(a, lo), hi) for a, lab in zip(x, h["_lab"]) if lab == k]
        ax.hist(xs, bins=bins, density=True, histtype="step", lw=1.5, color=w, label=k)
    ax.set_yticks([])
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("Sebaran per kelas", loc="left", fontsize=9)
    for ax in axs:
        ax.set_facecolor(surf)
        ax.grid(axis="y", color=grid, lw=.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{h['kolom']}: AUC arah {h['auc_arah']:.3f} [{h['ik_arah'][0]:.3f}; "
                 f"{h['ik_arah'][1]:.3f}] · {'LAYAK diuji ablation' if h['layak_ablation'] else 'tidak lolos'}",
                 x=.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _daftar(kandidat):
    kandidat = [kandidat] if isinstance(kandidat, (str, Path)) else list(kandidat)
    return ", ".join(f"`{k}`" for k in kandidat)


def laporan(hasil, kandidat, null=None, label_teks="2/1/8"):
    ok = lambda b: "ya" if b else "tidak"  # noqa: E731
    L = ["# Hasil penyaringan calon fitur arah (data dev 2016–2023)", "",
         f"Berkas kandidat: {_daftar(kandidat)}. Label {label_teks}, Reversal vs Continuation (Netral dikeluarkan "
         "untuk AUC arah). Penyaring ini bukan bukti fitur membantu model.", "",
         "| Kolom | Terisi | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi tertinggi (blok A) | "
         "AUC Netral | Memisahkan | Konsisten | Bukan duplikat | Layak ablation |"
         + (" p banyak-uji |" if null else ""),
         "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if null else "")]
    for h in hasil:
        b, kr = h["lolos"], h["korelasi_tertinggi"]
        L.append(f"| {h['kolom']} | {h['terisi']:.0%} | {h['auc_arah']:.3f} [{h['ik_arah'][0]:.3f}; "
                 f"{h['ik_arah'][1]:.3f}] | {h['selisih_kuintil']:.0%} | {h['tahun_searah']}/{h['n_tahun']} | "
                 f"{kr[0] or '–'} {kr[1]:+.2f} | {h['auc_netral']:.3f} | {ok(b['memisahkan'])} | "
                 f"{ok(b['konsisten'])} | {ok(b['bukan_duplikat'])} | **{ok(h['layak_ablation'])}** |"
                 + (f" {null['p'][h['kolom']]:.3f} |" if null else ""))
    L += ["", "Ambang: IK AUC arah tidak memuat 0,5 dan selisih porsi Reversal antar kuintil ≥ "
          f"{AMBANG_SELISIH_KUINTIL:.0%}; searah pada ≥ {AMBANG_TAHUN} tahun; |korelasi| < "
          f"{AMBANG_KORELASI}.", ""]
    if null:
        L += [f"Cek banyak-uji: {null['n']} pengacakan label; p95 maksimum |AUC − 0,5| dari label acak = "
              f"{null['maks_null_p95']:.3f} untuk {len(hasil)} kolom. Kolom di atas derau bila p < 0,05.", ""]
    L += [
          "Cek manual sebelum ablation: (1) mekanisme ditulis sebelum melihat data; (2) uji pemotongan "
          "di kode fitur; (3) fitur dikunci di rencana. Lolos penyaring belum berarti lolos ablation.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m model.penyaring_fitur",
                                 description="Penyaring cepat calon fitur arah di data dev.")
    ap.add_argument("--kandidat", type=Path, nargs="+", required=True,
                    help="satu atau beberapa CSV berisi event_id dan kolom calon fitur")
    ap.add_argument("--kolom", nargs="*", help="kolom yang dinilai (bawaan: semua selain event_id)")
    ap.add_argument("--runs", type=Path, default=Path("runs/tesis"))
    ap.add_argument("--runs-label", type=Path,
                    help="run tempat berkas label dibaca (bawaan: --runs); blok A tetap dari --runs")
    ap.add_argument("--keluar", type=Path, required=True)
    ap.add_argument("--tanpa-gambar", action="store_true")
    ap.add_argument("--null", type=int, default=0, help="jumlah pengacakan untuk cek banyak-uji (0 = tidak)")
    args = ap.parse_args(argv)
    label, blok_a, calon, kolom = muat(args.runs, args.kandidat, args.kolom, args.runs_label)
    label_teks = nama_label(args.runs_label or args.runs)
    args.keluar.mkdir(parents=True, exist_ok=True)
    hasil = []
    for c in kolom:
        h = nilai_satu(c, label, blok_a, calon)
        hasil.append(h)
        if not args.tanpa_gambar:
            gambar(h, args.keluar / f"saring_{c}.png")
        print(f"{c}: AUC arah {h['auc_arah']:.3f} [{h['ik_arah'][0]:.3f}; {h['ik_arah'][1]:.3f}], "
              f"selisih kuintil {h['selisih_kuintil']:.0%}, searah {h['tahun_searah']}/{h['n_tahun']}, "
              f"korelasi {h['korelasi_tertinggi'][1]:+.2f} -> "
              f"{'LAYAK ablation' if h['layak_ablation'] else 'tidak lolos'}")
    null = null_maks(label, calon, kolom, args.null) if args.null else None
    if null:
        for c in kolom:
            print(f"   p banyak-uji {c}: {null['p'][c]:.3f}")
    (args.keluar / "laporan_saring.md").write_text(laporan(hasil, args.kandidat, null, label_teks), encoding="utf-8")
    print(f"[selesai] {args.keluar / 'laporan_saring.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
