"""Dokumen tabel 17 fitur model A: nilai per analisis penyaringan dan implikasi bila dibuang.

Angka diambil langsung dari `saring_fitur.json`; arti fitur dan teks implikasi ditulis di sini.

    python tabel_fitur.py <saring_fitur.json> <keluaran.md>
"""
import json
import sys

# kode -> (nama, arti, kelompok implikasi, implikasi bila dibuang)
JANGAN, PERILAKU, TUMPANG, JARANG, NETRAL = (
    "Jangan dibuang", "Skor tetap, perilaku berubah", "Tumpang tindih", "Hampir tidak dipakai",
    "Tidak ada pengaruh jelas")
FITUR = {
    "f06_rezim_volatilitas": (
        "f06 rezim volatilitas", "ATR saat sentuhan dibanding 120 candle terakhir", JANGAN,
        "Model memburuk di semua lipatan. Kemampuan mengenali Netral dan arah sama-sama turun, dan "
        "sekitar seperlima keputusan berubah. Ini fitur terpenting model. Catatan: di 2024 efeknya "
        "tidak terulang jelas."),
    "f08_waktu_sejak_open_sesi": (
        "f08 waktu sejak open sesi", "Urutan candle sentuhan di dalam sesi", JANGAN,
        "Model memburuk di 4 dari 5 lipatan dan juga di 2024. Terutama melemahkan pengenalan Netral. "
        "Batas bawah selangnya hampir nol, jadi buktinya lebih tipis daripada f06."),
    "f07_momentum_pendekatan": (
        "f07 momentum pendekatan", "Arah dan besar gerak 6 candle sebelum sentuhan", PERILAKU,
        "Skor log loss hampir sama karena c1 dan f09 menggantikannya, tetapi lebih dari seperempat "
        "keputusan berubah dan jumlah transaksi turun. Model memakai fitur ini untuk arah. "
        "Membuangnya menghasilkan model yang berperilaku lain, bukan model yang sama tapi lebih ringkas."),
    "f03_jarak_level_open_sesi": (
        "f03 jarak level ke open sesi", "Seberapa jauh level dari harga pembukaan sesi", PERILAKU,
        "Skor hampir sama, tetapi hampir seperlima keputusan berubah. Saat diacak, model nyaris "
        "memburuk secara nyata, artinya model cukup bergantung padanya. Tidak ada bukti R membaik."),
    "a1_tren_harian_5": (
        "a1 tren harian 5", "Arah harga penutupan 5 sesi terakhir", PERILAKU,
        "Skor hampir sama, 15% keputusan berubah. Tidak punya fitur kembar, jadi informasi tren "
        "beberapa hari hilang sepenuhnya dari model."),
    "d1_body_d1": (
        "d1 body D1", "Arah dan besar body candle harian kemarin", PERILAKU,
        "Skor hampir sama, tetapi model jadi lebih sering bertransaksi dan 15% keputusan berubah. "
        "Tidak ada bukti R berubah."),
    "c1_body_sentuhan": (
        "c1 body sentuhan", "Arah dan besar body candle yang menyentuh level", TUMPANG,
        "Paling dekat ke merugikan: model sedikit membaik tanpanya di 4 dari 5 lipatan, tetapi "
        "selangnya memuat nol. Informasinya hampir sama dengan f09 (korelasi 0,80). Calon pertama "
        "bila ingin menyederhanakan, namun belum terbukti."),
    "f09_posisi_close": (
        "f09 posisi close", "Posisi close candle sentuhan terhadap level", TUMPANG,
        "Skor hampir sama karena c1 dan f10 membawa informasi serupa. 12% keputusan berubah."),
    "f10_penetrasi": (
        "f10 penetrasi", "Seberapa jauh candle sentuhan menembus level", TUMPANG,
        "Model tidak memburuk, titik perkiraannya malah sedikit membaik. Tumpang tindih dengan f09 "
        "dan c2. 15% keputusan berubah tanpa arah R yang jelas."),
    "c2_rentang_sentuhan": (
        "c2 rentang sentuhan", "Tinggi candle sentuhan (high − low)", TUMPANG,
        "Skor hampir sama; f10 dan c1 membawa informasi serupa. Di 2024 ada sedikit tanda membantu, "
        "tetapi selangnya memuat nol."),
    "f13_wick_penolakan": (
        "f13 wick penolakan", "Porsi sumbu candle sentuhan yang menolak level", TUMPANG,
        "Model tidak memburuk. Perlu diingat f13 tetap harus dihitung walau dibuang dari model, "
        "karena pembanding B1 memakainya."),
    "a6_seberang_tersentuh": (
        "a6 seberang tersentuh", "Apakah level seberang sudah tersentuh di sesi yang sama", JARANG,
        "Praktis tidak ada yang berubah: hanya 1,6% keputusan berbeda, dan mengacaknya tidak "
        "mengubah satu keputusan pun. Paling aman dibuang."),
    "f04_sesi": (
        "f04 sesi", "Sesi saat sentuhan (Asia, London, New York)", JARANG,
        "Hampir tidak dipakai: 2% keputusan berubah. R tampak sedikit naik, tetapi ini 1 dari 17 "
        "uji tanpa koreksi, jadi kemungkinan kebetulan."),
    "f01_jenis_level": (
        "f01 jenis level", "PDH atau PDL", JARANG,
        "Hampir tidak dipakai: 4% keputusan berubah. Wajar, karena fitur lain sudah dinyatakan "
        "relatif terhadap arah sentuhan."),
    "d2_wick_d1": (
        "d2 wick D1", "Sumbu candle harian kemarin di sisi level", NETRAL,
        "Model sedikit membaik tanpanya di 4 dari 5 lipatan, tetapi selangnya memuat nol. Hanya "
        "6,5% keputusan berubah."),
    "f02_rentang_hari_sebelumnya": (
        "f02 rentang hari sebelumnya", "Jarak PDH ke PDL dibanding ATR harian", NETRAL,
        "Tidak ada perubahan yang terbaca di skor maupun R. 9% keputusan berubah."),
    "f05_hari": (
        "f05 hari", "Hari dalam minggu", NETRAL,
        "Tidak ada perubahan yang terbaca. 10% keputusan berubah tanpa arah R yang jelas."),
}
URUT_KELOMPOK = [JANGAN, PERILAKU, TUMPANG, JARANG, NETRAL]


def a(x, n=4):
    if round(x, n) == 0:
        return f"{0:.{n}f}".replace(".", ",")
    return f"{x:+.{n}f}".replace(".", ",").replace("-", "−")


def ik(d, n=4):
    return f"{a(d['rerata'], n)} [{a(d['ik_bawah'], n)}; {a(d['ik_atas'], n)}]"


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


h = json.load(open(sys.argv[1], encoding="utf-8"))
o, c24, pu = h["oof"], h["cek_2024"]["buang"], h["pilih_ulang"]
B, P, acak, d = o["buang"], o["permutasi"], o["acak"]["rentang_ll"], o["dasar"]
if set(B) != set(FITUR):
    sys.exit("daftar fitur di JSON tidak sama dengan daftar di skrip")
urut = sorted(B, key=lambda f: -B[f]["ll"]["rerata"])
kembar = {}
for x, y, r in h["korelasi"]:
    kembar.setdefault(x, []).append((y, r))
    kembar.setdefault(y, []).append((x, r))
kode = lambda f: FITUR[f][0].split()[0]

L = ["# Tabel 17 Fitur Model A: Nilai per Analisis dan Implikasi Bila Dibuang", "",
     "**Sifat:** EKSPLORATIF, pasca-hoc. Model A = Gradient Boosting, label 2/1/12, 17 fitur.",
     "**Sumber angka:** `saring_fitur.json` (run 4 Desember 2026), OOF walk-forward 2019–2023, "
     + f"{d['n']:,}".replace(",", ".") + " event.",
     "**Aturan bacaan:** `docs/RENCANA_SARING_FITUR_MODEL_A.md`. **Ringkasan hasil:** "
     "[HASIL_SARING_FITUR_MODEL_A.md](HASIL_SARING_FITUR_MODEL_A.md).", "",
     "## Cara membaca", "",
     "- Semua selisih berbentuk **tanpa fitur − dengan fitur**.",
     "- **Δ log loss positif** = model memburuk tanpa fitur itu, jadi fitur itu membantu.",
     "- **Δ AUC negatif** = kemampuan membedakan turun tanpa fitur itu, jadi fitur itu membantu.",
     "- Angka dalam kurung siku adalah selang kepercayaan 95%. Bila selang memuat nol, efeknya "
     "tidak bisa dibedakan dari nol.",
     f"- Model dasar (17 fitur): log loss {d['ll']:.4f}, AUC arah {d['auc_arah']:.3f}, AUC Netral "
     f"{d['auc_netral']:.3f}, {d['n_transaksi']} transaksi, R {a(d['R_per_event'], 3)} per event.".replace("0.", "0,"),
     "", "## 1. Nilai per analisis (log loss)", "",
     "Empat analisis: **buang** (model dilatih ulang tanpa fitur itu; penentu putusan), "
     "**permutasi** (model tetap, nilai fitur diacak), **2024** (buang, pada validasi 2024; cek "
     "saja), dan **pilih ulang** (buang, dengan konfigurasi dipilih ulang; cek kepekaan). "
     f"Rentang fitur acak: {a(acak[0])} sampai {a(acak[1])}.", "",
     "| Fitur | Putusan | Buang: Δ log loss | Lipatan memburuk / membaik | Permutasi: Δ log loss | "
     "Di dalam rentang acak | 2024: Δ log loss | Pilih ulang: Δ log loss |",
     "|---|---|---|---|---|---|---|---|"]
for f in urut:
    b = B[f]
    L.append(f"| {FITUR[f][0]} | **{b['putusan']}** | {ik(b['ll'])} | {b['n_lipatan_positif']} / "
             f"{b['n_lipatan_negatif']} | {ik(P[f]['ll'])} | {'ya' if b['dalam_rentang_acak'] else 'tidak'} | "
             f"{ik(c24[f]['ll'])} | {a(pu[f]['selisih'])} |")
L += ["", "Jumlah lipatan bisa kurang dari 5 bila selisih di suatu tahun tepat nol.", "",
      "## 2. Nilai per analisis (arah, Netral, dan keputusan)", "",
      "Semua dari analisis **buang**. Keputusan memakai aturan nilai harapan δ = 0,1.", "",
      "| Fitur | Δ AUC arah | Δ AUC Netral | Keputusan berubah | Transaksi (dari "
      f"{d['n_transaksi']}) | ΔR per event |", "|---|---|---|---|---|---|"]
for f in urut:
    b, k = B[f], B[f]["keputusan"]

    def auc(nm):
        s = b[nm]
        return f"{a(s['selisih'])} [{a(s['ik'][0])}; {a(s['ik'][1])}]"
    L.append(f"| {FITUR[f][0]} | {auc('auc_arah')} | {auc('auc_netral')} | {pct(k['porsi_berubah'])} | "
             f"{k['n_transaksi_tanpa']} | {ik(k['dR'], 3)} |")
L += ["", "## 3. Implikasi bila fitur dibuang", "",
      "Kolom **Kelompok** dan **Implikasi** adalah tafsiran atas angka di Bagian 1 dan 2, bukan "
      "keluaran penyaring. Fitur kembar = fitur lain dengan |korelasi| ≥ 0,5.", "",
      "| Fitur | Arti | Kelompok | Fitur kembar | Implikasi bila dibuang |", "|---|---|---|---|---|"]
for g in URUT_KELOMPOK:
    for f in urut:
        nama, arti, kel, teks = FITUR[f]
        if kel != g:
            continue
        kb = ", ".join(f"{kode(x)} ({a(r, 2)})" for x, r in sorted(kembar.get(f, []), key=lambda t: -abs(t[1])))
        L.append(f"| {nama} | {arti} | {kel} | {kb or '–'} | {teks} |")
hit = {g: [kode(f) for f in urut if FITUR[f][2] == g] for g in URUT_KELOMPOK}
L += ["", "## 4. Ringkasan per kelompok", "",
      "| Kelompok | Fitur | Arti kelompok |", "|---|---|---|",
      f"| {JANGAN} | {', '.join(hit[JANGAN])} | Terbukti berdampak. Membuangnya membuat model lebih buruk |",
      f"| {PERILAKU} | {', '.join(hit[PERILAKU])} | Skor tidak berubah nyata, tetapi 15% sampai 27% keputusan berubah. Membuangnya menghasilkan model yang berbeda |",
      f"| {TUMPANG} | {', '.join(hit[TUMPANG])} | Lima fitur candle sentuhan yang saling berkorelasi. Satu bisa dibuang tanpa terasa karena yang lain menggantikan |",
      f"| {JARANG} | {', '.join(hit[JARANG])} | Kurang dari 5% keputusan berubah. Paling aman dibuang |",
      f"| {NETRAL} | {', '.join(hit[NETRAL])} | Tidak ada pengaruh yang terbaca ke arah mana pun |",
      "", "## 5. Batas kesimpulan", "",
      "1. **Implikasi di atas berlaku untuk membuang satu fitur saja.** Membuang beberapa fitur "
      "sekaligus belum diuji. Pada kelompok tumpang tindih, membuang dua atau tiga fitur bersamaan "
      "bisa berakibat lain karena penggantinya ikut hilang.",
      "2. **\"Tidak terdeteksi\" bukan berarti noise.** Dengan 1.100 event, hanya efek sebesar f08 "
      "ke atas yang bisa terbaca.",
      "3. **Membuang fitur berarti membuat model baru.** Segel model A terikat pada daftar 17 fitur. "
      "Pemangkasan perlu adendum, dan angka OOF sesudah pemangkasan sudah ikut terpilih sehingga "
      "terlalu optimistis.",
      "4. **Tidak ada fitur yang terbukti merugikan.** Jadi belum ada alasan kinerja untuk memangkas; "
      "alasan yang tersisa hanya penyederhanaan.", ""]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(L))
