"""Gambar ringkas penyaringan fitur model A dari `saring_fitur.json`. EKSPLORATIF.

    python gambar_saring.py <saring_fitur.json> <keluaran.png>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WARNA = {"berdampak": "#1b7837", "merugikan (noise)": "#b2182b", "tidak terdeteksi": "#6b6b6b"}

h = json.load(open(sys.argv[1], encoding="utf-8"))["oof"]
buang, perm, acak = h["buang"], h["permutasi"], h["acak"]["rentang_ll"]
urut = sorted(buang, key=lambda f: buang[f]["ll"]["rerata"])
y = range(len(urut))

fig, axs = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
for ax, sumber, judul in ((axs[0], buang, "Buang satu fitur (model dilatih ulang)"),
                          (axs[1], perm, "Permutasi (model sekarang, fitur diacak)")):
    for i, f in enumerate(urut):
        d = sumber[f]["ll"]
        c = WARNA[buang[f]["putusan"]]
        ax.plot([d["ik_bawah"], d["ik_atas"]], [i, i], color=c, lw=2)
        ax.plot(d["rerata"], i, "o", color=c, ms=6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(judul, fontsize=10)
    ax.set_xlabel("Δ log loss OOF (tanpa − dengan); kanan = fitur membantu")
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
axs[0].axvspan(acak[0], acak[1], color="#f0c96a", alpha=0.35, lw=0)
axs[0].text(acak[0], len(urut) - 0.4, " rentang fitur acak", fontsize=8, va="bottom", color="#7a5c00")
axs[0].set_yticks(list(y), urut, fontsize=9)
axs[0].set_ylim(-0.7, len(urut) + 0.3)
for nama, c in WARNA.items():
    axs[1].plot([], [], "o-", color=c, label=nama)
axs[1].legend(title="Putusan (dari panel kiri)", fontsize=8, title_fontsize=8, loc="lower right")
fig.suptitle("Penyaringan fitur model A, OOF 2019–2023 (titik = rata-rata, garis = IK 95%)", fontsize=11)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=160)
