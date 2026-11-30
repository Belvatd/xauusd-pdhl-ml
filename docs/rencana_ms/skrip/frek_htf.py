"""Frekuensi MS1 versi H4 dan D1 pada event dev (tanpa label) + uji pemotongan.

    python frek_htf.py <runs/tesis/data> <features_dev.csv GB> <ms_dev.csv> <keluaran.csv>
"""
import csv
import statistics as st
import sys
from collections import Counter

from ms_lib import ms1_tf, muat, struktur_tf

data_dir, fgb, ms_csv, keluar = sys.argv[1:5]
bars, ev = muat(data_dir)
TF = ("H4", "D1")
S = {tf: struktur_tf(bars, tf) for tf in TF}
rows = [{"event_id": e["event_id"], "level": e["level_type"],
         **{f"MS1_{tf}": ms1_tf(e, S[tf][0], S[tf][2]) for tf in TF}} for e in ev]
with open(keluar, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
n = len(rows)
for tf in TF:
    besar, brk, _ = S[tf]
    jarak = [brk[i]["t"] - brk[i - 1]["t"] for i in range(1, len(brk))]
    print(f"{tf}: {len(besar)} bar, break {len(brk)} (BOS {sum(b['jenis'] == 'BOS' for b in brk)}, "
          f"CHoCH {sum(b['jenis'] == 'CHoCH' for b in brk)}), jarak antar break median "
          f"{st.median(jarak)} bar {tf}")
    c = Counter(r[f"MS1_{tf}"] for r in rows)
    print(f"   MS1_{tf}: " + ", ".join(f"{k}: {v} ({100 * v / n:.1f}%)" for k, v in sorted(c.items())))
    for lv in ("PDH", "PDL"):
        sub = [r for r in rows if r["level"] == lv]
        c = Counter(r[f"MS1_{tf}"] for r in sub)
        print(f"      {lv}: " + ", ".join(f"{k}: {100 * v / len(sub):.1f}%" for k, v in sorted(c.items())))

with open(ms_csv, encoding="utf-8") as f:
    H1 = {r["event_id"]: int(r["MS1_arah_struktur"]) for r in csv.DictReader(f)}
print("\ntabel silang MS1 H1 × H4 × D1 (jumlah event):")
c = Counter((H1[r["event_id"]], r["MS1_H4"], r["MS1_D1"]) for r in rows)
for k, v in sorted(c.items(), key=lambda x: -x[1]):
    print(f"   H1 {k[0]:+d} H4 {k[1]:+d} D1 {k[2]:+d}: {v} ({100 * v / n:.1f}%)")
print(f"H4 = D1: {sum(r['MS1_H4'] == r['MS1_D1'] for r in rows) / n:.1%}")

with open(fgb, encoding="utf-8") as f:
    G = {r["event_id"]: r for r in csv.DictReader(f)}


def korel(x, y):
    mx, my = st.mean(x), st.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** .5
    sy = sum((b - my) ** 2 for b in y) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


print("\nkorelasi dengan fitur tesis:")
for tf in TF:
    for fg in ("f07_momentum_pendekatan", "f11_jarak_ema50", "f12_return_minggu", "f09_posisi_close"):
        pas = [(float(r[f"MS1_{tf}"]), float(G[r["event_id"]][fg])) for r in rows
               if G[r["event_id"]][fg] != ""]
        print(f"   MS1_{tf} vs {fg}: {korel(*zip(*pas)):+.2f}")

beda = 0
cek = ev[::40]
for e in cek:
    t = int(e["decision_bar_idx"])
    b2 = bars[:t + 1]
    for tf in TF:
        s2 = struktur_tf(b2, tf)
        p = next(r for r in rows if r["event_id"] == e["event_id"])
        beda += ms1_tf(e, s2[0], s2[2]) != p[f"MS1_{tf}"]
print(f"\nuji pemotongan: {len(cek)} event × 2 tf, berbeda {beda}")
