"""Frekuensi MS1–MS8 pada event dev (tanpa label) + uji pemotongan + kaitan dengan f10/f13/a1.

    python frek_ms.py <runs/tesis/data> <features_dev.csv GB> <keluaran.csv>
"""
import csv
import statistics as st
import sys
from collections import Counter

from ms_lib import fitur, jalankan, muat

data_dir, fgb, keluar = sys.argv[1:4]
bars, ev = muat(data_dir)
sh, sl, brk, status = jalankan(bars)
rows = [{"event_id": e["event_id"], "level": e["level_type"], **fitur(e, bars, sh, sl, brk, status)}
        for e in ev]
kol = list(rows[0])
with open(keluar, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, kol)
    w.writeheader()
    w.writerows(rows)

n = len(rows)
print(f"event dev: {n}; bar: {len(bars)}; swing high {sum(sh)}, swing low {sum(sl)}; "
      f"break {len(brk)} (BOS {sum(b['jenis'] == 'BOS' for b in brk)}, "
      f"CHoCH {sum(b['jenis'] == 'CHoCH' for b in brk)})")
jarak = [brk[i]["t"] - brk[i - 1]["t"] for i in range(1, len(brk))]
print(f"bar antar break: median {st.median(jarak)}, p90 {sorted(jarak)[int(.9 * len(jarak))]}")


def pct(c):
    return ", ".join(f"{k}: {v} ({100 * v / n:.1f}%)" for k, v in sorted(c.items(), key=lambda x: str(x[0])))


print("\nMS1 arah struktur (d·tren):", pct(Counter(r["MS1_arah_struktur"] for r in rows)))
for lv in ("PDH", "PDL"):
    sub = [r for r in rows if r["level"] == lv]
    c = Counter(r["MS1_arah_struktur"] for r in sub)
    print(f"   {lv}: " + ", ".join(f"{k}: {100 * v / len(sub):.1f}%" for k, v in sorted(c.items())))
print("MS2 break terakhir CHoCH:", pct(Counter(r["MS2_choch_terakhir"] for r in rows)))
u = [r["MS3_umur_break"] for r in rows if r["MS3_umur_break"] != ""]
print(f"MS3 umur break (bar): median {st.median(u)}, p10 {sorted(u)[n // 10]}, p90 {sorted(u)[9 * n // 10]}, "
      f"=0 (break di candle sentuhan) {sum(x == 0 for x in u)}")
print("MS4 BOS beruntun (bertanda):", pct(Counter(r["MS4_bos_beruntun"] for r in rows)))
for k in ("MS5_jarak_swing_terus", "MS6_jarak_swing_balik"):
    v = [r[k] for r in rows if r[k] != ""]
    q = sorted(v)
    print(f"{k}: terisi {len(v)} ({100 * len(v) / n:.1f}%), median {st.median(v):.2f} ATR, "
          f"p25 {q[len(q) // 4]:.2f}, p75 {q[3 * len(q) // 4]:.2f}")
print("MS7 break saat sentuh (1 BOS, 2 CHoCH):", pct(Counter(r["MS7_break_saat_sentuh"] for r in rows)))
print("MS8 sweep saat sentuh:", pct(Counter(r["MS8_sweep_saat_sentuh"] for r in rows)))
print("bantu: level ≤0,1 ATR dari swing aktif:", pct(Counter(r["_level_dekat_swing"] for r in rows)))

# kaitan dengan fitur tesis (bukan label)
with open(fgb, encoding="utf-8") as f:
    G = {r["event_id"]: r for r in csv.DictReader(f)}


def korel(x, y):
    mx, my = st.mean(x), st.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** .5
    sy = sum((b - my) ** 2 for b in y) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


ada = [r for r in rows if r["event_id"] in G]
print(f"\nkorelasi dengan fitur tesis (n {len(ada)}):")
for m in ("MS1_arah_struktur", "MS7_break_saat_sentuh", "MS8_sweep_saat_sentuh"):
    for fg in ("f07_momentum_pendekatan", "f09_posisi_close", "f10_penetrasi", "f13_wick_penolakan",
               "f12_return_minggu"):
        pas = [(float(r[m]), float(G[r["event_id"]][fg])) for r in ada if G[r["event_id"]][fg] != ""]
        print(f"   {m} vs {fg}: {korel(*zip(*pas)):+.2f}")

# uji pemotongan: hitung ulang dengan bar dipotong di bar keputusan beberapa event
beda = 0
cek = ev[::40]
for e in cek:
    t = int(e["decision_bar_idx"])
    b2 = bars[:t + 1]
    s2 = jalankan(b2)
    a = fitur(e, b2, *s2)
    p = next(r for r in rows if r["event_id"] == e["event_id"])
    beda += any(a[k] != p[k] for k in a)
print(f"\nuji pemotongan: {len(cek)} event, berbeda {beda}")
