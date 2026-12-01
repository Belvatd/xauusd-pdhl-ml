"""Tulis laporan metrik klasifikasi GB dan LSTM tesis dari `klasifikasi.json` (semua angka tabel diambil
otomatis; paragraf bacaan per model ditulis di `CATATAN`).

    python tulis_laporan.py <docs/evaluasi_klasifikasi_tesis>
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
K = ("Reversal", "Continuation", "Netral")
SET = {"oof": "OOF 2019–2023", "calib": "Validasi 2024", "uji": "Uji 2025–Jul 2026"}
SINGKAT = {"oof": "OOF", "calib": "2024", "uji": "Uji"}
INFO = {
    "gb": {"nama": "Gradient Boosting (LightGBM)", "pendek": "GB", "konfig": "`d2_n100_m50` (kedalaman 2, "
           "100 pohon, minimal 50 event per daun)", "fitur": "15 fitur tesis", "tau": "1,010",
           "lain": ("LSTM", "KLASIFIKASI_LSTM_TESIS.md")},
    "lstm": {"nama": "LSTM", "pendek": "LSTM", "konfig": "`L46_h32` (sekuens 46 bar H1, 32 unit "
             "tersembunyi)", "fitur": "sekuens bar H1 dan fitur event tesis", "tau": "1,238",
             "lain": ("Gradient Boosting", "KLASIFIKASI_GB_TESIS.md")},
}


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}".replace(".", ",")


def ik(v):
    return f"[{f(v[0])}; {f(v[1])}]"


def pct(a, b):
    return f"{100 * a / b:.0f}%"


def tabel_konfusi(H, kunci, kolom):
    L = ["| Aktual \\ Tebakan | " + " | ".join(f"{SINGKAT[s]}: {kolom[0]}" if j == 0 else kolom[j]
                                                for s in SET for j in range(3)) + " |",
         "|---|" + "---|" * 9]
    for i, k in enumerate(("Rev", "Cont", "Net")):
        sel = []
        for s in SET:
            M = H[s][kunci]
            n = sum(M[i])
            sel += [f"{M[i][j]} ({pct(M[i][j], n)})" for j in range(3)]
        L.append(f"| {k} | " + " | ".join(sel) + " |")
    return "\n".join(L)


def laporan(kode, H, catatan):
    I = INFO[kode]
    a = {s: H[s]["argmax"] for s in SET}
    L = [f"# Laporan Metrik Klasifikasi Model {I['nama']} Tesis, Label 2/1/8", "",
         f"Model {I['pendek']} tesis memakai {I['fitur']}, dengan konfigurasi terpilih {I['konfig']}. "
         "Labelnya triple-barrier 2/1/8 (target 2 ATR, stop 1 ATR, batas 8 bar H1), dengan tiga kelas: "
         "**Reversal**, **Continuation**, dan **Netral**.", "",
         "Laporan ini membahas **metrik klasifikasi** di tiga set data, dan setiap metrik diberi penjelasan. "
         f"Struktur dan cara hitungnya sama dengan laporan model {I['lain'][0]} tesis "
         f"([{I['lain'][1]}]({I['lain'][1]})); kedua model dilaporkan setara, satu laporan per model. "
         "Putusan RQ1/RQ2 tesis yang disegel tidak berubah oleh laporan ini.", "",
         "## 0. Ringkasan", "",
         "| | OOF 2019–2023 | Validasi 2024 | Uji 2025–Jul 2026 |", "|---|---|---|---|",
         "| Jumlah event | " + " | ".join(f"{H[s]['n']:,}".replace(",", ".") for s in SET) + " |",
         f"| Akurasi {I['pendek']} | " + " | ".join(f(a[s]["akurasi"]) for s in SET) + " |",
         "| Akurasi \"selalu Continuation\" | " + " | ".join(f(H[s]["mayoritas"]["akurasi"]) for s in SET) + " |",
         "| Balanced accuracy | " + " | ".join(f(a[s]["balanced_accuracy"]) for s in SET) + " |",
         "| Macro-F1 | " + " | ".join(f(a[s]["macro_f1"]) for s in SET) + " |",
         "| Cohen's kappa | " + " | ".join(f(a[s]["kappa"]) for s in SET) + " |",
         "| MCC | " + " | ".join(f(a[s]["mcc"]) for s in SET) + " |",
         "| ROC-AUC Reversal / Continuation / Netral | " + " | ".join(
             " / ".join(f(H[s]["roc_auc"][k]) for k in K) for s in SET) + " |",
         "| AUC arah (Reversal vs Continuation) | " + " | ".join(f(H[s]["auc_arah"]) for s in SET) + " |",
         "| Tebakan Reversal (argmax) | " + " | ".join(str(a[s]["per_kelas"]["Reversal"]["n_prediksi"])
                                                     for s in SET) + " |", "",
         "**Inti temuan:**", "", catatan["ringkasan"], "",
         "## 1. Data dan cara membaca", "",
         "| Set | Isi | Peluang yang dinilai |", "|---|---|---|",
         "| **OOF 2019–2023** | Lima lipatan walk-forward: tiap tahun diprediksi model yang dilatih dari 2016 "
         "sampai tahun sebelumnya | Mentah (tanpa kalibrasi) |",
         f"| **Validasi 2024** | Model akhir (latih 2016–2023) memprediksi 2024 | Sesudah temperature scaling "
         f"(τ = {I['tau']}, dicari di 2024) |",
         "| **Uji 2025–Jul 2026** | Model akhir yang sama memprediksi data uji. Laporan ini hanya membaca "
         "berkas prediksi dari pembukaan per model (30 Nov 2026) | Sesudah τ |", "",
         "Ada tiga cara mengubah peluang menjadi kelas, dan masing-masing dilaporkan terpisah:", "",
         "- **Argmax** (Bagian 3–6): kelas dengan peluang tertinggi. Ini cara baku metrik klasifikasi.",
         "- **Argmax setelah koreksi prior** (Bagian 8): peluang dibagi frekuensi kelas di data latih sebelum "
         "argmax, untuk menghilangkan efek \"kelas mayoritas selalu menang\".",
         "- **Aturan keputusan tesis** (Bagian 9): aksi Reversal/Continuation/Abstain berdasarkan nilai "
         "harapan dengan ambang δ = 0,1R. Di OOF, aksi dihitung ulang dengan aturan dan parameter yang sama. "
         "Di 2024, aksi yang dihitung ulang sama persis dengan keputusan tersimpan (0 beda).", "",
         "IK 95% memakai bootstrap klaster mingguan, 1.000 ulangan.", "",
         "## 2. Distribusi kelas aktual dan kelas tebakan", "",
         "![Distribusi](" + kode + "/k01_distribusi_aktual_prediksi.png)", "",
         "| Set | Aktual Rev / Cont / Net | Tebakan argmax Rev / Cont / Net |", "|---|---|---|"]
    for s in SET:
        pk = a[s]["per_kelas"]
        n = H[s]["n"]
        akt = " / ".join(str(pk[k]["n_aktual"]) for k in K)
        akp = " / ".join(pct(pk[k]["n_aktual"], n).rstrip("%") for k in K)
        prd = " / ".join(str(pk[k]["n_prediksi"]) for k in K)
        prp = " / ".join(pct(pk[k]["n_prediksi"], n).rstrip("%") for k in K)
        L.append(f"| {SINGKAT[s]} | {akt} ({akp}%) | {prd} ({prp}%) |")
    L += ["", catatan["distribusi"], "",
          "## 3. Matriks konfusi (argmax)", "", "![Konfusi argmax](" + kode + "/k02_konfusi_argmax.png)", "",
          "Baris = kelas aktual, kolom = kelas tebakan; persen per baris.", "",
          tabel_konfusi(H, "konfusi", ("Rev", "Cont", "Net")), "", catatan["konfusi"], "",
          "## 4. Metrik keseluruhan", "", "![Metrik keseluruhan](" + kode + "/k06_metrik_keseluruhan.png)", "",
          "| Metrik | OOF [IK 95%] | 2024 [IK 95%] | Uji [IK 95%] | Selalu Continuation (OOF / 2024 / Uji) |",
          "|---|---|---|---|---|"]
    for m, nm in (("akurasi", "Akurasi"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"),
                  ("weighted_f1", "Weighted-F1"), ("kappa", "Cohen's kappa"), ("mcc", "MCC")):
        sel = [f(a[s][m]) + (" " + ik(H[s]["ik_argmax"][m]) if m in H[s]["ik_argmax"] else "") for s in SET]
        maj = " / ".join(f(H[s]["mayoritas"][m]) for s in SET)
        L.append(f"| {nm} | " + " | ".join(sel) + f" | {maj} |")
    L += ["", "Penjelasan tiap metrik:", "",
          "- **Akurasi** = porsi event yang tebakannya benar. Di data tidak seimbang akurasi menyesatkan: "
          "menebak Continuation untuk semua event sudah memberi akurasi setinggi porsi Continuation.",
          "- **Balanced accuracy** = rata-rata recall ketiga kelas. Nilai 1/3 setara menebak satu kelas saja.",
          "- **Macro-F1** = rata-rata F1 ketiga kelas, dengan bobot sama untuk setiap kelas.",
          "- **Weighted-F1** = rata-rata F1 yang dibobot jumlah event, sehingga didominasi Continuation.",
          "- **Cohen's kappa** = kesesuaian tebakan dengan label setelah dikurangi kesesuaian karena kebetulan "
          "(0 = setara kebetulan, 1 = sempurna; 0–0,20 kategori terendah \"slight\" pada skala Landis–Koch).",
          "- **MCC** = korelasi antara tebakan dan label versi multikelas. Dianggap paling jujur untuk data "
          "tidak seimbang; 0 = tidak lebih baik dari kebetulan.", "", catatan["keseluruhan"], "",
          "## 5. Metrik per kelas", "", "![Per kelas](" + kode + "/k05_metrik_per_kelas.png)", "",
          "| Set | Kelas | Aktual | Ditebak | Presisi | Recall | Spesifisitas | F1 |", "|---|---|---|---|---|---|---|---|"]
    for s in SET:
        for i, k in enumerate(K):
            p = a[s]["per_kelas"][k]
            L.append(f"| {SINGKAT[s] if i == 0 else ''} | {k} | {p['n_aktual']} | {p['n_prediksi']} | "
                     f"{f(p['presisi'], 2)} | {f(p['recall'], 2)} | {f(p['spesifisitas'], 2)} | {f(p['f1'], 2)} |")
    L += ["", "- **Presisi** = dari yang ditebak kelas k, berapa yang benar k.",
          "- **Recall (sensitivitas)** = dari yang aktualnya k, berapa yang tertebak.",
          "- **Spesifisitas** = dari yang aktualnya bukan k, berapa yang tidak ditebak k.",
          "- **F1** = rata-rata harmonik presisi dan recall.", "", catatan["per_kelas"], "",
          "## 6. ROC-AUC dan PR-AUC per kelas", "",
          "ROC-AUC dan PR-AUC menilai **urutan peluang** dan tidak bergantung pada ambang argmax.", "",
          "![ROC](" + kode + "/k07_roc_per_kelas.png)", "", "![PR](" + kode + "/k08_pr_per_kelas.png)", "",
          "| Set | ROC-AUC Rev | ROC-AUC Cont | ROC-AUC Net | ROC-AUC makro | PR-AUC Rev (prevalensi) | "
          "PR-AUC Cont (prev.) | PR-AUC Net (prev.) |", "|---|---|---|---|---|---|---|---|"]
    for s in SET:
        h = H[s]
        L.append(f"| {SINGKAT[s]} | " + " | ".join(f(h["roc_auc"][k]) for k in K) + f" | {f(h['roc_auc_makro'])} | "
                 + " | ".join(f"{f(h['pr_auc'][k])} ({f(h['prevalensi'][k], 2)})" for k in K) + " |")
    L += ["", "- **ROC-AUC** = peluang event acak dari kelas k mendapat skor k lebih tinggi daripada event acak "
          "dari kelas lain (0,5 = acak).",
          "- **PR-AUC (average precision)** dibandingkan dengan **prevalensi** kelas, yaitu nilai PR-AUC untuk "
          "tebakan acak.", "", catatan["roc"], "",
          "## 7. AUC arah: Reversal vs Continuation", "",
          "Hanya event Reversal dan Continuation, dengan skor p_rev / (p_rev + p_cont).", "",
          "![ROC arah](" + kode + "/k09_roc_arah.png)", "",
          "| Set | AUC arah |", "|---|---|"] + [f"| {SET[s]} | {f(H[s]['auc_arah'])} |" for s in SET] + [
          "", catatan["arah"], "",
          "## 8. Matriks konfusi setelah koreksi prior", "",
          "Peluang dibagi frekuensi kelas di data latih 2016–2023 (Reversal 22,5%, Continuation 56,6%, Netral "
          "20,9%), lalu diambil argmax-nya.", "",
          "![Konfusi koreksi prior](" + kode + "/k03_konfusi_koreksi_prior.png)", "",
          tabel_konfusi(H, "konfusi_prior", ("Rev", "Cont", "Net")), "",
          "| Metrik | OOF | 2024 | Uji |", "|---|---|---|---|"]
    for m, nm in (("akurasi", "Akurasi"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"),
                  ("kappa", "Kappa"), ("mcc", "MCC")):
        L.append(f"| {nm} | " + " | ".join(f(H[s]["argmax_prior"][m]) for s in SET) + " |")
    L += ["", catatan["prior"], "",
          "## 9. Konfusi aturan keputusan (cara model dipakai)", "",
          "Aturan keputusan tesis memilih **Reversal** atau **Continuation** bila nilai harapannya ≥ 0,1R, "
          "dan **Abstain** bila tidak.", "",
          "![Konfusi aturan](" + kode + "/k04_konfusi_aturan_keputusan.png)", "",
          tabel_konfusi(H, "konfusi_aturan", ("Rev", "Cont", "Abstain")), "",
          "| Set | Transaksi Reversal | Tepat (aktual Reversal) | Presisi | Titik impas |", "|---|---|---|---|---|"]
    for s in SET:
        M = H[s]["konfusi_aturan"]
        n_rev = sum(M[i][0] for i in range(3))
        L.append(f"| {SINGKAT[s]} | {n_rev} | {M[0][0]} | {f(100 * M[0][0] / n_rev, 1)}% | 33,3% |")
    L += ["", catatan["aturan"], "", "## 10. Temuan", "", catatan["temuan"], "",
          "Semua angka di laporan ini bersifat deskriptif dan tidak mengubah putusan tesis yang disegel.", "",
          "## Lampiran: cara membuat ulang", "",
          "`skrip/baris_tesis.py` merakit baris per event dari keluaran tesis (OOF walk-forward konfigurasi "
          "terpilih, prediksi 2024, dan berkas pembukaan uji per model). Lalu "
          "`docs/evaluasi_model_a_218/skrip/klasifikasi.py` (awalan kolom `m_`) menghitung metrik dan gambar, "
          "dan `skrip/tulis_laporan.py` menulis laporan ini. Folder `eksekusi_uji/` tidak dibaca.", ""]
    return "\n".join(L)


def main():
    from catatan import CATATAN
    for kode in ("gb", "lstm"):
        H = json.loads((D / kode / "klasifikasi.json").read_text())
        nama = "KLASIFIKASI_GB_TESIS.md" if kode == "gb" else "KLASIFIKASI_LSTM_TESIS.md"
        (D / nama).write_text(laporan(kode, H, CATATAN[kode]), encoding="utf-8")
        print("tulis", nama)


if __name__ == "__main__":
    main()
