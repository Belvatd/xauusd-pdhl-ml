"""Laporan Markdown evaluasi data uji, disusun per pertanyaan penelitian.

Keluaran yang diwajibkan `docs/KETETAPAN_PENELITIAN.md` §12: Tabel R1-1 s.d. R1-4, Tabel R2-1 s.d.
R2-4, dan rujukan ke Gambar R1-1, R2-1, R2-2. Setiap putusan ditulis per model (§1) dengan kriteria yang
dikunci sebelum data uji dibuka. Laporan tidak memuat klaim profitabilitas di luar periode uji.
"""
from pdhl_data.common import CLASSES

from . import metrik_strategi as ms
from .evaluasi import ACUAN, LEVEL, MODELS, PEMBANDING

STRATEGI = ("SM", "S0", "S1")
PENDEK = {"Reversal": "Rev", "Continuation": "Cont", "Netral": "Net"}


def _f(x, nd=4):
    return "–" if x is None else f"{x:.{nd}f}"


def _d(x, nd=4):
    return "–" if x is None else f"{x:+.{nd}f}"


def _p(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def _ik(s, nd=4):
    return f"[{s['ik_bawah']:+.{nd}f}; {s['ik_atas']:+.{nd}f}]"


def _tabel(kepala, baris, rata=None):
    rata = rata or ["---"] + ["---:"] * (len(kepala) - 1)
    return ["| " + " | ".join(kepala) + " |", "|" + "|".join(rata) + "|",
            *["| " + " | ".join(str(c) for c in b) + " |" for b in baris], ""]


def _rentang_spread(daftar, semua):
    if not daftar:
        return "tidak ada spread pada grid"
    if len(daftar) == len(semua):
        return "seluruh grid (" + "; ".join(f"{s:g}" for s in semua) + " USD/oz)"
    return "; ".join(f"{s:g}" for s in daftar) + " USD/oz"


# ---------------------------------------------------------------- bagian
def _ringkasan_putusan(h):
    spread = h["parameter"]["spread_usd"]
    baris = [[f"**{M}**", f"**{h['rq1']['model'][M]['putusan']}**",
              _rentang_spread(h["rq2"]["model"][M]["spread_didukung"], spread)] for M in MODELS]
    return ["## Ringkasan putusan", "",
            *_tabel(["Model", "RQ1 (peluang lebih baik daripada B0 dan B1)",
                     "RQ2 didukung pada spread"], baris, ["---", "---", "---"]),
            "Kriteria dikunci sebelum data uji dibuka dan diputus per model "
            "(docs/KETETAPAN_PENELITIAN.md §1, §6, §7). RQ1 didukung bila batas atas interval 95% selisih log loss "
            "< 0 terhadap B0 **dan** B1. RQ2 didukung pada spread S bila batas bawah interval 95% "
            "selisih R bersih per event > 0 terhadap S0 **dan** S1. Interval yang mencakup 0 "
            "berarti *tidak dapat disimpulkan*, bukan *tidak lebih baik*. Tidak ada klaim "
            "profitabilitas di luar periode uji.", ""]


def _eksekusi(h, r, meta):
    jk, n = h["jumlah_kelas"], h["n"]
    d = h["deskriptif"]
    lines = ["## 0. Eksekusi", "",
             f"- **Data:** {meta['nama_data']}, `session_date` {h['rentang_session_date'][0]} s.d. "
             f"{h['rentang_session_date'][1]}; {r['n_event_semua']} event tercatat, "
             f"{r['n_event_valid']} valid, **{n} dievaluasi** dalam {h['n_minggu']} minggu.",
             f"- **Event dikeluarkan saat pelabelan:** {len(r['dikeluarkan'])}"
             + ("" if not r["dikeluarkan"] else " (" + ", ".join(
                 f"{x['event_id']}: {x['alasan']}" for x in r["dikeluarkan"]) + ")") + ".",
             "- **Kelas:** " + ", ".join(f"{k} {jk[k]} ({_p(jk[k] / n)})" for k in CLASSES)
             + f"; PDH {d['per_level']['PDH']}, PDL {d['per_level']['PDL']}; aturan *wick* "
             f"(f13 ≥ 2/3) terpenuhi pada {d['b1_terpenuhi']} event.",
             f"- **Nilai fitur kosong (GB):** {r['n_nilai_kosong_gb']} "
             "(diteruskan ke LightGBM sebagai NaN, yang oleh model akhir diperlakukan sama "
             "dengan 0; KETETAPAN_PENELITIAN.md §11).",
             f"- **Sidik prediksi sebelum pelabelan:** `{r['sidik_prediksi_sebelum_label']}`.",
             f"- **Label:** triple barrier a = {h['parameter']['a']:g}, b = {h['parameter']['b']:g}, "
             "aturan dan R sama dengan data pengembangan (`pdhl_data.labels.label_event`)."]
    for M in MODELS:
        s, env = r["segel"][M], r["lingkungan"][M] or {}
        versi = ", ".join(f"{k} {v}" for k, v in env.items() if k != "platform")
        lines.append(f"- **Kunci-2 {M}:** disegel {s['dikunci_pada']}, manifest "
                     f"`{s['manifest_sha256'][:16]}…`; prediksi dijalankan dengan {versi}.")
    return lines + [""]


def _r1_1(h):
    baris = []
    sumber = [(M, h["rq1"]["model"][M]) for M in MODELS] + [(b, h["rq1"]["pembanding"][b])
                                                            for b in PEMBANDING]
    for nama, m in sumber:
        baris.append([f"**{nama}**", m["n"], _f(m["log_loss"]), _f(m["brier"]),
                      *[_f(m["ece"][k]) for k in CLASSES]])
        for lv in LEVEL:
            s = m["per_level"][lv]
            if s:
                baris.append([f"{nama}, {lv}", s["n"], _f(s["log_loss"]), _f(s["brier"]),
                              *[_f(s["ece"][k]) for k in CLASSES]])
    return ["### Tabel R1-1. Log loss, Brier, dan ECE per kelas", "",
            *_tabel(["Prediktor", "n", "Log loss", "Brier", "ECE Rev", "ECE Cont", "ECE Net"], baris),
            "Log loss: logaritma natural, peluang dipotong ke [1e-15, 1] lalu dinormalkan ulang. "
            f"ECE: satu-lawan-semua, {h['parameter']['ece_bin']} bin selebar 0,1. Nilai lebih kecil "
            "lebih baik.", ""]


def _r1_2(h):
    sens = f"ik_{h['parameter']['bootstrap']['tingkat_sensitivitas']:g}"
    baris = []
    for M in MODELS:
        m = h["rq1"]["model"][M]
        for k in PEMBANDING:
            s = m["selisih"][k]
            baris.append([f"{M} − {k}", _d(s["rerata"]), _ik(s), _p(s["prop_negatif"]),
                          f"[{s[sens][0]:+.4f}; {s[sens][1]:+.4f}]",
                          "ya" if s["ik_atas"] < 0 else "tidak"])
        baris.append([f"**Putusan RQ1, {M}**", "", "", "", f"({m['putusan_sensitivitas']})",
                      f"**{m['putusan']}**"])
    b = h["parameter"]["bootstrap"]
    return ["### Tabel R1-2. Selisih log loss berpasangan dan putusan RQ1", "",
            *_tabel(["Selisih", "D (rerata)", "Interval 95%", "Ulangan D < 0",
                     f"Interval {100 * b['tingkat_sensitivitas']:g}% (sensitivitas)",
                     "Batas atas < 0"], baris),
            f"Bootstrap klaster mingguan: {b['n']} ulangan, seed {b['seed']}, {b['n_minggu']} minggu, "
            "indeks ulangan bersama untuk semua selisih. D negatif berarti model lebih baik. Putusan "
            f"memakai interval 95%; interval {100 * b['tingkat_sensitivitas']:g}% hanya memperlihatkan "
            "apakah putusan bertahan bila dua model diperlakukan sebagai satu keluarga uji "
            "(dalam kurung).", ""]


def _r1_3(h):
    lines = ["### Tabel R1-3. Metrik klasifikasi pendukung (kelas prediksi = argmax)", ""]
    baris = []
    sumber = [(M, h["rq1"]["model"][M]) for M in MODELS] + [(b, h["rq1"]["pembanding"][b])
                                                            for b in PEMBANDING]
    for nama, m in sumber:
        kl = m["klasifikasi"]
        for k in CLASSES:
            v = kl["per_kelas"][k]
            baris.append([f"{nama}, {k}", v["n_prediksi"], _f(v["precision"], 3), _f(v["recall"], 3),
                          _f(v["f1"], 3), _f(v["roc_auc"], 3), _f(v["pr_auc"], 3),
                          _f(v["prevalensi"], 3)])
        baris.append([f"**{nama}, makro**", "", "", "", f"**{_f(kl['macro_f1'], 3)}**", "", "",
                      f"akurasi {_f(kl['akurasi'], 3)}"])
    lines += _tabel(["Prediktor, kelas", "n diprediksi", "Precision", "Recall", "F1", "ROC-AUC",
                     "PR-AUC", "Prevalensi (acuan PR-AUC)"], baris)
    for M in MODELS:
        kf = h["rq1"]["model"][M]["klasifikasi"]["konfusi"]
        lines += [f"Matriks konfusi {M} (baris = kelas aktual, kolom = kelas prediksi):", "",
                  *_tabel(["Aktual \\ Prediksi", *CLASSES],
                          [[k, *[kf[k][j] for j in CLASSES]] for k in CLASSES])]
    impas = h["rq2"]["titik_impas_presisi_reversal"]
    baris = []
    for M in MODELS:
        st = h["rq2"]["model"][M]["per_spread"][0]["strategi"]
        baris += [[f"SM {M}", st["SM"]["n_rev"], _p(st["SM"]["presisi_reversal"])]]
    st = h["rq2"]["model"][MODELS[0]]["per_spread"][0]["strategi"]
    baris += [[k, st[k]["n_rev"], _p(st[k]["presisi_reversal"])] for k in ACUAN]
    lines += [f"*Precision* rekomendasi *reversal* (titik impas b/(a + b) = {_p(impas)}, tanpa "
              "memperhitungkan Netral):", "",
              *_tabel(["Strategi", "n rekomendasi reversal", "Precision"], baris),
              "Metrik klasifikasi bersifat pendukung; tidak ada putusan yang bergantung padanya. "
              "B0 selalu menebak kelas yang sama, sehingga ROC-AUC-nya 0,5 dan PR-AUC-nya sama "
              "dengan prevalensi.", ""]
    return lines


def _r1_4(konteks):
    lines = ["### Tabel R1-4. Kestabilan walk-forward 2019–2023 (pengembangan; bukan bukti keunggulan)",
             ""]
    baris = []
    for M in MODELS:
        b = (konteks or {}).get("walk_forward", {}).get(M)
        if not b:
            continue
        for t in b["per_tahun"]:
            baris.append([f"{M}, {t['tahun']}", t["n"], _f(t["ll_model"]), _f(t["ll_b0"]),
                          _f(t["ll_b1"]), _d(t["D_b0"]), _d(t["D_b1"])])
        g = b.get("gabungan")
        if g:
            baris.append([f"**{M}, gabungan**", g["n"], _f(g["ll_model"]), _f(g["ll_b0"]),
                          _f(g["ll_b1"]), _d(g["D_b0"]), _d(g["D_b1"])])
    if not baris:
        return lines + ["Rekonsiliasi walk-forward tidak tersedia.", ""]
    return lines + _tabel(["Model, tahun validasi", "n", "LL model", "LL B0", "LL B1", "D0", "D1"],
                          baris) + ["Prediksi *out-of-fold* tanpa kalibrasi τ; B0 dan B1 diestimasi "
                                    "ulang pada data latih setiap lipatan.", ""]


def _r2_1(h, M):
    lines = [f"### Tabel R2-1 ({M}). SM, S0, dan S1 pada setiap spread", ""]
    baris = []
    for b in h["rq2"]["model"][M]["per_spread"]:
        for k in STRATEGI:
            s = b["strategi"][k]
            baris.append([f"{b['spread']:g}", k, _p(s["cakupan"]), s["n_transaksi"],
                          _d(s["r_per_event"]), _d(s["r_per_transaksi"]), _d(s["total_r"], 2),
                          _f(s["maks_drawdown"], 2)])
    lines += _tabel(["S (USD/oz)", "Strategi", "Cakupan", "Transaksi", "R bersih/event",
                     "R bersih/transaksi", "R kumulatif", "Maks. drawdown (R)"], baris,
                    ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:"])
    baris = []
    for b in h["rq2"]["model"][M]["per_spread"]:
        sel = b["selisih"]
        baris.append([f"{b['spread']:g}",
                      *[x for k in ACUAN for x in (_d(sel[f"SM-{k}"]["rerata"]), _ik(sel[f"SM-{k}"]),
                                                   sel[f"SM-{k}"]["tafsir"])],
                      f"**{b['putusan']}**"])
    lines += [f"Selisih R bersih per event dan putusan RQ2 ({M}):", "",
              *_tabel(["S (USD/oz)", "ΔR̄ SM − S0", "Interval 95%", "Tafsir", "ΔR̄ SM − S1",
                       "Interval 95%", "Tafsir", "RQ2"], baris,
                      ["---:", "---:", "---", "---", "---:", "---", "---", "---"])]
    return lines


def _r2_2(h):
    baris = []
    for M in MODELS:
        m = h["rq2"]["model"][M]
        for k in STRATEGI:
            i = m["impas"][k]
            if k != "SM" and M != MODELS[0]:
                continue
            baris.append([f"SM {M}" if k == "SM" else k, _d(i["sum_R"], 2), _f(i["sum_c"], 3),
                          _f(i["S_impas"], 3) if i["S_impas"] is not None else i["status"]])
    lines = ["### Tabel R2-2. Spread impas", "",
             *_tabel(["Strategi", "Σ R kotor", "Σ c", "S* (USD/oz)"], baris)]
    baris = []
    for M in MODELS:
        for k in ACUAN:
            s = h["rq2"]["model"][M]["impas_selisih"][f"SM-{k}"]
            baris.append([f"SM {M} − {k}", _d(s["delta_R0"]), _d(s["delta_c"]),
                          _f(s["S_impas_selisih"], 3), s["status"].replace("A ", "SM ")])
    return lines + ["Spread impas selisih S*Δ = ΔR̄(0) / Δc̄:", "",
                    *_tabel(["Selisih", "ΔR̄(0)", "Δc̄", "S*Δ (USD/oz)", "Arah"], baris,
                            ["---", "---:", "---:", "---:", "---"]),
                    "S* = Σ R / Σ c: spread tertinggi yang masih membuat rata-rata R bersih ≥ 0. "
                    "Strategi dengan Σ R ≤ 0 dilaporkan tidak impas. Semuanya deskriptif.", ""]


def _kurva_delta(h):
    baris = []
    for M in MODELS:
        for k in h["rq2"]["model"][M]["kurva_delta"]:
            s0 = k["per_spread"][0]
            baris.append([M, f"{k['delta']:g}", _p(s0["cakupan"]), s0["n_rev"], s0["n_cont"],
                          *[_d(x["r_per_event"]) for x in k["per_spread"]]])
    spread = h["parameter"]["spread_usd"]
    return ["### Tabel R2-5. Kurva cakupan–kinerja δ (data Gambar R2-2)", "",
            *_tabel(["Model", "δ (R)", "Cakupan", "Rev", "Cont",
                     *[f"R bersih/event, S = {s:g}" for s in spread]], baris),
            f"Analisis utama memakai δ = {h['parameter']['delta']:g}R; δ tidak dipilih dari data uji.",
            ""]


def _pendukung(h, konteks, nama_data):
    dev = (konteks or {}).get("dev")
    lines = ["### Tabel R2-3. Proporsi kelas per tahun", ""]
    baris = []
    for sumber, d in ((nama_data, h["deskriptif"]), ("dev", dev)):
        if not d:
            continue
        for t, v in d["per_tahun"].items():
            baris.append([sumber, t, v["n"], *[f"{v[k]} ({_p(v[k] / v['n'])})" for k in CLASSES]])
    lines += _tabel(["Data", "Tahun", "n", *CLASSES], baris, ["---", "---", "---:", "---:", "---:", "---:"])
    lines += ["### Tabel R2-4. Waktu hingga barrier pertama (candle sesudah keputusan)", ""]
    baris = []
    for sumber, d in ((nama_data, h["deskriptif"]), ("dev", dev)):
        if not d:
            continue
        total = sum(d["waktu_hingga_barrier"].values()) + d["n_netral"]
        baris.append([sumber, total, *[d["waktu_hingga_barrier"].get(str(o), 0) for o in range(1, 9)],
                      f"{d['n_netral']} ({_p(d['n_netral'] / total)})"])
    return lines + _tabel(["Data", "n", *[str(o) for o in range(1, 9)], "Netral (tanpa barrier)"],
                          baris)


def _gb_vs_lstm(h):
    g = h["gb_vs_lstm"]
    d = g["log_loss_LSTM_minus_GB"]
    k = g["kesepakatan_SM"]
    baris = [[f"{x['spread']:g}", _d(x["rerata"]), _ik(x),
              {ms.LEBIH_BAIK: "SM GB lebih baik", ms.LEBIH_BURUK: "SM LSTM lebih baik"}.get(
                  x["tafsir"], x["tafsir"])] for x in g["r_bersih_SM_GB_minus_SM_LSTM"]]
    return ["## 3. GB dan LSTM berdampingan (deskriptif)", "",
            f"- **Log loss LSTM − GB:** {_d(d['rerata'])}, interval 95% {_ik(d)}: **{d['tafsir']}**.",
            f"- **Kesepakatan rekomendasi SM (δ utama):** {_p(k['proporsi_sepakat'])} event sama; "
            f"{k['n_berlawanan_arah']} event berlawanan arah.", "",
            *_tabel(["S (USD/oz)", "ΔR̄ SM GB − SM LSTM", "Interval 95%", "Tafsir"], baris,
                    ["---:", "---:", "---", "---"]),
            "Matriks kesepakatan (baris = SM GB, kolom = SM LSTM):", "",
            *_tabel(["GB \\ LSTM", *ms.AKSI], [[a, *[k["matriks"][a][b] for b in ms.AKSI]]
                                              for a in ms.AKSI]),
            "Perbandingan antarmodel ini tidak mengubah putusan RQ1 maupun RQ2 dan tidak dipakai "
            "untuk memilih model sesudah hasil terlihat (KETETAPAN_PENELITIAN.md §9).", ""]


def _shap(r):
    s = r.get("shap_dev")
    lines = ["## 4. Interpretasi model GB (TreeSHAP)", ""]
    if not s:
        return lines + ["Ringkasan SHAP dev tidak tersedia.", ""]
    fitur = sorted(s["rerata_abs"][CLASSES[0]],
                   key=lambda c: -sum(s["rerata_abs"][k][c] for k in CLASSES))
    baris = [[f"`{c}`", *[_f(s["rerata_abs"][k][c]) for k in CLASSES],
              _f(sum(s["rerata_abs"][k][c] for k in CLASSES))] for c in fitur]
    return lines + _tabel(["Fitur", *[f"rerata \\|SHAP\\| {k}" for k in CLASSES], "Jumlah"], baris) + [
        f"Rata-rata |SHAP| pada {s['n']} event dev, satuan skor mentah (logit) per kelas; kolom "
        "one-hot f04/f05 dijumlahkan per fitur asal. Nilai SHAP setiap event uji ada di "
        "`shap_uji_gb.csv`. SHAP adalah aproksimasi kontribusi fitur terhadap prediksi, bukan "
        "bukti bahwa prediksi benar atau bahwa hubungannya kausal. LSTM tidak punya padanan "
        "TreeSHAP dan tidak diinterpretasi di sini.", ""]


def _gambar(gambar, nama, judul):
    if gambar and nama in gambar:
        return [f"**{judul}:** `{gambar[nama]}`", "", f"![{judul}]({gambar[nama]})", ""]
    return [f"**{judul}:** tidak dibuat (matplotlib tidak terpasang).", ""]


def tulis(h, ringkasan, konteks, meta, gambar=None):
    """Teks laporan. `meta`: {"judul", "nama_data", "peringatan", "audit": [baris]}."""
    lines = [f"# {meta['judul']}", ""]
    if meta.get("peringatan"):
        lines += [f"> **{meta['peringatan']}**", ""]
    lines += _ringkasan_putusan(h) + _eksekusi(h, ringkasan, meta)
    lines += ["## 1. RQ1: kualitas estimasi peluang", "",
              "Apakah model mengestimasi peluang *reversal* dan *continuation* lebih baik daripada "
              "peluang dasar (B0) dan aturan heuristik *wick* penolakan (B1)?", ""]
    lines += _r1_1(h) + _r1_2(h) + _r1_3(h)
    lines += _gambar(gambar, "r1_1", "Gambar R1-1. Diagram reliabilitas 2024 (sebelum/sesudah τ) "
                                     "dan data yang dievaluasi")
    lines += _r1_4(konteks)
    lines += ["## 2. RQ2: hasil seleksi sesudah biaya", "",
              "Apakah seleksi sentuhan berdasarkan peluang model (SM, δ = "
              f"{h['parameter']['delta']:g}R) menghasilkan R bersih per event yang lebih baik "
              "daripada mengambil semua sentuhan sebagai *reversal* (S0) dan seleksi heuristik "
              "*wick* ≥ 2/3 (S1)? R bersih = R − S · c, dengan c = 1/(b·ATR) untuk *reversal*, "
              "1/(a·ATR) untuk *continuation*, 0 untuk abstain.", ""]
    for M in MODELS:
        lines += _r2_1(h, M)
    lines += _r2_2(h)
    lines += _gambar(gambar, "r2_1", "Gambar R2-1. R kumulatif SM, S0, dan S1")
    lines += _gambar(gambar, "r2_2", "Gambar R2-2. Kurva cakupan–kinerja δ")
    lines += _kurva_delta(h) + _pendukung(h, konteks, meta["nama_data"])
    lines += _gb_vs_lstm(h) + _shap(ringkasan)
    lines += _gambar(gambar, "shap", "Gambar S-1. Rata-rata |SHAP| dan ketergantungan f13 (dev)")
    lines += ["## 5. Yang tidak dikerjakan di sini", "",
              "- Sensitivitas label (9 kombinasi a/T) dan pembanding responden: analisis pendukung "
              "yang hanya memakai data dev, ditunda (KETETAPAN_PENELITIAN.md §13).",
              "- Uji level plasebo dan evaluasi pengguna: tidak dipakai (KETETAPAN_PENELITIAN.md §13).",
              "- Penjelasan SHAP lokal berbentuk kalimat: tidak dibuat.", "",
              "## Lampiran audit", "", *[f"- {b}" for b in meta.get("audit", [])], ""]
    return "\n".join(lines)


def ringkas_konsol(h):
    spread = h["parameter"]["spread_usd"]
    out = [f"Evaluasi: {h['n']} event, {h['n_minggu']} minggu"]
    for M in MODELS:
        m = h["rq1"]["model"][M]
        out.append(f"  {M}: log loss {m['log_loss']:.4f} | D0 {m['selisih']['B0']['rerata']:+.4f} "
                   f"{_ik(m['selisih']['B0'])}, D1 {m['selisih']['B1']['rerata']:+.4f} "
                   f"{_ik(m['selisih']['B1'])} | RQ1 {m['putusan']} | RQ2 didukung pada: "
                   f"{_rentang_spread(h['rq2']['model'][M]['spread_didukung'], spread)}")
    return "\n".join(out)

