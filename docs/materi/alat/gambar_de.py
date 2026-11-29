"""Gambar untuk dokumen Proses Data Engineering (tahap ini tidak punya tahap `gambar` sendiri).

Pemakaian (dari akar repo, dengan Python yang punya matplotlib, mis. `.venv` repo):

    .venv/bin/python docs/materi/alat/gambar_de.py

Menulis tiga PNG ke `runs/<config>/materi/data_engineering/`, di luar folder milik pipeline data:
    d1_contoh_event.png    grafik candle satu event beserta level dan batas labelnya
    d2_jam_sentuhan.png    jumlah event per jam New York
    d3_waktu_barrier.png   candle ke berapa batas pertama tersentuh

Data hanya dibaca lewat `load_model_csv`, yang menolak data uji; `de_output/` dan `kunci_uji/`
tidak dibaca. Angka pada gambar dicek terhadap `output/label_rekonsiliasi.json` dan jumlah event
yang diketahui; bila berbeda, skrip berhenti sebelum menulis apa pun.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model.gradient_boosting.gambar import gaya  # noqa: E402
from pdhl_data import load_model_csv  # noqa: E402

CONTOH = "2023-03-06_PDH"                 # sentuhan di tengah sesi, berlabel Reversal
JAM_SESI = [*range(18, 24), *range(0, 17)]          # urutan jam dalam satu sesi (tanpa jeda 17.00)
SESI = (("Asia", range(18, 24), gaya.KATEGORI[0]), ("Asia", range(0, 3), gaya.KATEGORI[0]),
        ("London", range(3, 8), gaya.KATEGORI[1]), ("New York", range(8, 17), gaya.KATEGORI[2]))


def muat(runs):
    data = runs / "data"
    D = {"bars": load_model_csv(data / "bars_devcalib.csv")}
    for bagian in ("dev", "calib"):
        D[f"events_{bagian}"] = load_model_csv(data / f"events_{bagian}.csv")
        D[f"labels_{bagian}"] = load_model_csv(data / f"labels_{bagian}.csv")
    D["recon"] = json.loads((runs / "output" / "label_rekonsiliasi.json").read_text())
    if (len(D["events_dev"]), len(D["events_calib"])) != (1841, 227):
        raise SystemExit("jumlah event dev/calib tidak sama dengan 1.841/227")
    return D


def contoh_event(D, plt, path):
    ev = next(e for e in D["events_dev"] if e["event_id"] == CONTOH)
    lb = next(x for x in D["labels_dev"] if x["event_id"] == CONTOH)
    d, t_idx, akhir = int(ev["direction_d"]), int(ev["decision_bar_idx"]), int(lb["label_end_bar_idx"])
    sesi_lalu = [b for b in D["bars"] if b["session_date"] == ev["prev_session_date"]]
    awal = int(sesi_lalu[0]["bar_idx"])
    bars = D["bars"][awal:akhir + 3]
    batas_sesi = int(sesi_lalu[-1]["bar_idx"]) + 0.5
    pdh, pdl, entry = float(ev["pdh"]), float(ev["pdl"]), float(ev["entry_price"])
    target, stop = float(lb["target_price"]), float(lb["stop_price"])
    kena = t_idx + int(lb["barrier_bar_offset"])

    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.axvspan(awal - 0.6, batas_sesi, color=gaya.NETRAL_ABU, zorder=0)
    for b in bars:
        x, o, h, l, c = (int(b["bar_idx"]), *(float(b[k]) for k in ("open", "high", "low", "close")))
        ax.vlines(x, l, h, color=gaya.TEKS_2, linewidth=1, zorder=2)
        ax.add_patch(plt.Rectangle((x - 0.32, min(o, c)), 0.64, max(abs(c - o), 0.05), zorder=3,
                                   facecolor=gaya.TEKS_2 if c < o else gaya.SURFACE,
                                   edgecolor=gaya.TEKS_2, linewidth=1))
    kanan = akhir + 2.6
    for nilai, nama in ((pdh, "PDH"), (pdl, "PDL")):
        ax.hlines(nilai, batas_sesi, kanan, color=gaya.TEKS_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(awal, nilai, f"{nama} {gaya.angka(nilai)}  ", ha="left", color=gaya.TEKS_2,
                fontsize=8.5, va="bottom" if nama == "PDH" else "top")
    warna_t, warna_s = gaya.KELAS_WARNA["Reversal"], gaya.KELAS_WARNA["Continuation"]
    for nilai, warna, nama in ((target, warna_t, "target: 2 ATR ke arah berbalik"),
                               (stop, warna_s, "stop: 1 ATR ke arah menembus")):
        ax.hlines(nilai, t_idx + 0.5, akhir + 0.5, color=warna, linewidth=2)
        ax.text(akhir + 0.7, nilai, nama, color=warna, fontsize=8.5, va="center", fontweight="bold")
    ax.vlines(akhir + 0.5, min(target, stop), max(target, stop), color=gaya.TEKS_2, linewidth=1.2,
              linestyle=":")
    ax.text(akhir + 0.7, (entry + target) / 2, "batas waktu: 8 candle", color=gaya.TEKS_2, fontsize=8.5,
            va="center")
    puncak = float(D["bars"][t_idx]["high"]) if d == 1 else float(D["bars"][t_idx]["low"])
    ax.annotate("sentuhan pertama\n= saat keputusan", (t_idx, puncak), (t_idx - 7.5, stop + 0.6 * d),
                fontsize=8.5, color=gaya.TEKS, ha="center",
                arrowprops={"arrowstyle": "-", "color": gaya.TEKS_2, "linewidth": 0.8})
    ax.annotate("target tersentuh\nlebih dulu: Reversal", (kena, target), (kena - 5, target - 5.5 * d),
                fontsize=8.5, color=warna_t, ha="center", fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": warna_t, "linewidth": 0.8})
    ax.text((awal + batas_sesi) / 2, ax.get_ylim()[0], "sesi sebelumnya: membentuk PDH dan PDL\n",
            ha="center", va="bottom", fontsize=8.5, color=gaya.TEKS_2)
    letak = [int(b["bar_idx"]) for b in bars if b["ny_hour"] in ("18", "0", "6", "12")]
    ax.set_xticks(letak, [f"{D['bars'][i]['ts_ny'][8:10]}/{D['bars'][i]['ts_ny'][5:7]}\n"
                          f"{D['bars'][i]['ts_ny'][11:16].replace(':', '.')}" for i in letak])
    ax.set_xlim(awal - 0.6, kanan + 9)
    ax.set_xlabel("Waktu New York (tanggal/bulan, jam buka candle)")
    ax.set_ylabel("Harga XAUUSD")
    ax.grid(axis="x", visible=False)
    gaya.format_sumbu(ax, 0)
    gaya.bingkai(fig, "Contoh satu event: sentuhan PDH pada sesi 6 Maret 2023",
                 f"ATR saat keputusan {gaya.angka(float(ev['atr14_h1']))}; harga masuk "
                 f"{gaya.angka(entry)}. Candle berisi = turun, candle kosong = naik.")
    return gaya.simpan(fig, path, plt)


def jam_sentuhan(D, plt, path):
    events = D["events_dev"] + D["events_calib"]
    hitung = Counter(int(e["touch_ts_ny"][11:13]) for e in events)
    if sum(hitung.values()) != 2068 or 17 in hitung:
        raise SystemExit("jam sentuhan: jumlah event bukan 2.068 atau ada sentuhan di jam jeda")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    posisi = {jam: i for i, jam in enumerate(JAM_SESI)}
    total = {}
    for nama, jam_jam, warna in SESI:
        ax.bar([posisi[j] for j in jam_jam], [hitung[j] for j in jam_jam], color=warna, width=0.8)
        total[nama] = total.get(nama, 0) + sum(hitung[j] for j in jam_jam)
    for jam in JAM_SESI:
        if hitung[jam] >= 150:
            ax.text(posisi[jam], hitung[jam] + 4, gaya.bulat(hitung[jam]), ha="center", fontsize=8,
                    color=gaya.TEKS)
    for nama, tengah, warna in (("Asia", 4, gaya.KATEGORI[0]), ("London", 11, gaya.KATEGORI[1]),
                                ("New York", 18, gaya.KATEGORI[2])):
        ax.text(tengah, max(hitung.values()) * 1.13,
                f"{nama}: {gaya.bulat(total[nama])} ({gaya.persen(total[nama] / 2068)})",
                ha="center", color=warna, fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(hitung.values()) * 1.22)
    ax.set_xticks(range(len(JAM_SESI)), [f"{j:02d}" for j in JAM_SESI])
    ax.set_xlabel("Jam buka candle sentuhan (waktu New York), urut dari awal sesi")
    ax.set_ylabel("Jumlah event")
    ax.grid(axis="x", visible=False)
    gaya.bingkai(fig, "Kapan harga pertama kali menyentuh PDH/PDL",
                 "2.068 event valid 2016–2024. Sesi dibuka pukul 18.00; pasar New York dibuka sekitar "
                 "pukul 08.00.")
    return gaya.simpan(fig, path, plt)


def waktu_barrier(D, plt, path):
    lb, r = D["labels_dev"], D["recon"]
    per = {k: Counter(int(x["barrier_bar_offset"]) for x in lb if x["label"] == k)
           for k in ("Reversal", "Continuation")}
    netral = sum(x["label"] == "Netral" for x in lb)
    jumlah = sum(n * (per["Reversal"][n] + per["Continuation"][n]) for n in range(1, 9))
    if (sum(per["Reversal"].values()), sum(per["Continuation"].values()), netral, jumlah) != (
            r["dev_Reversal"], r["dev_Continuation"], r["dev_Netral"], r["dev_sum_barrier_offset"]):
        raise SystemExit("waktu barrier: angka tidak sama dengan label_rekonsiliasi.json")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = list(range(1, 9))
    rev = [per["Reversal"][n] for n in x]
    cont = [per["Continuation"][n] for n in x]
    ax.bar(x, cont, color=gaya.KELAS_WARNA["Continuation"], width=0.7, label="Continuation (stop tersentuh)")
    ax.bar(x, rev, bottom=cont, color=gaya.KELAS_WARNA["Reversal"], width=0.7,
           label="Reversal (target tersentuh)")
    ax.bar([9.6], [netral], color=gaya.KELAS_WARNA["Netral"], width=0.7, label="Netral (tidak ada yang tersentuh)")
    for n, c, v in zip(x, cont, rev):
        ax.text(n, c + v + 6, f"{gaya.bulat(c + v)}\n{gaya.persen((c + v) / len(lb))}", ha="center",
                fontsize=8, color=gaya.TEKS)
    ax.text(9.6, netral + 6, f"{gaya.bulat(netral)}\n{gaya.persen(netral / len(lb))}", ha="center",
            fontsize=8, color=gaya.TEKS)
    ax.set_xticks([*x, 9.6], [*(str(n) for n in x), "tidak tersentuh\ndalam 8 candle"])
    ax.set_ylim(0, max(c + v for c, v in zip(cont, rev)) * 1.2)
    ax.set_xlabel("Candle ke berapa sesudah keputusan batas pertama tersentuh")
    ax.set_ylabel("Jumlah event")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncols=3)
    gaya.bingkai(fig, "Seberapa cepat hasil sebuah event ditentukan",
                 "1.841 event pengembangan 2016–2023. Angka di atas batang: jumlah event dan porsinya.",
                 catatan="Deskriptif; hanya data dev 2016–2023. Data uji 2025–2026 tidak dipakai.")
    return gaya.simpan(fig, path, plt)


DAFTAR = (("d1_contoh_event.png", contoh_event), ("d2_jam_sentuhan.png", jam_sentuhan),
          ("d3_waktu_barrier.png", waktu_barrier))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(REPO / "runs" / "tesis"))
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = Path(args.runs)
    D = muat(runs)
    tujuan = runs / "materi" / "data_engineering"
    with plt.rc_context(gaya.RC):
        for nama, fungsi in DAFTAR:
            print(fungsi(D, plt, tujuan / nama))
    return 0


if __name__ == "__main__":
    sys.exit(main())
