"""Laporan Markdown ringkas untuk evaluasi data uji satu model (keluaran `evaluasi_satu.evaluasi`)."""
from pdhl_data.common import CLASSES

from .laporan import _d, _f, _ik, _p, _tabel


def _t(kepala, baris):
    return "\n".join(_tabel(kepala, baris))


def _rq1(h, M):
    r = h["rq1"]
    baris = [[nama, _f(s["log_loss"]), _f(s["brier"]), *(_f(s["ece"][k]) for k in CLASSES)]
             for nama, s in ((M, r["model"][M]), ("B0", r["pembanding"]["B0"]),
                             ("B1", r["pembanding"]["B1"]))]
    m = r["model"][M]
    sel = [[f"{M} − {k}", _d(s["rerata"]), _ik(s),
            f"[{s['ik_0.975'][0]:+.4f}; {s['ik_0.975'][1]:+.4f}]", _p(s["prop_negatif"])]
           for k, s in m["selisih"].items()]
    return (f"## RQ1: kualitas peluang\n\n"
            f"{_t(['Model', 'Log loss', 'Brier', *(f'ECE {k}' for k in CLASSES)], baris)}\n"
            f"{_t(['Selisih log loss', 'Rerata D', 'IK 95%', 'IK 97,5%', 'Boot D < 0'], sel)}\n"
            "Kriteria: RQ1 didukung bila batas atas IK 95% D < 0 terhadap B0 dan B1.\n\n"
            f"**Putusan RQ1 {M}: {m['putusan']}** (sensitivitas IK 97,5%: "
            f"{m['putusan_sensitivitas']}).\n")


def _klasifikasi(h, M):
    k = h["rq1"]["model"][M]["klasifikasi"]
    per = k["per_kelas"]
    baris = [[c, _f(per[c]["precision"]), _f(per[c]["recall"]), _f(per[c]["f1"]),
              _f(per[c]["roc_auc"]), _f(per[c]["pr_auc"]), per[c]["n_aktual"]] for c in CLASSES]
    kon = [[a, *(k["konfusi"][a][b] for b in CLASSES)] for a in CLASSES]
    return (f"## Metrik klasifikasi (pendukung)\n\nAkurasi {_f(k['akurasi'])}, macro-F1 "
            f"{_f(k['macro_f1'])}.\n\n"
            f"{_t(['Kelas', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC', 'n aktual'], baris)}\n"
            + _t(["Aktual / Prediksi", *CLASSES], kon))


def _rq2(h, M):
    r = h["rq2"]["model"][M]
    baris = []
    for b in r["per_spread"]:
        st, sel = b["strategi"], b["selisih"]
        baris.append([f"{b['spread']:g}", _d(st["SM"]["r_per_event"]), _p(st["SM"]["cakupan"]),
                      _d(st["S0"]["r_per_event"]), _d(st["S1"]["r_per_event"]),
                      f"{_d(sel['SM-S0']['rerata'])} {_ik(sel['SM-S0'])}",
                      f"{_d(sel['SM-S1']['rerata'])} {_ik(sel['SM-S1'])}", b["putusan"]])
    impas = [[k, _d(v["sum_R"]), v["status"], _f(v["S_impas"])] for k, v in r["impas"].items()]
    didukung = ", ".join(f"{s:g}" for s in r["spread_didukung"]) or "tidak ada"
    return (f"## RQ2: hasil seleksi sesudah biaya (δ = {h['parameter']['delta']:g})\n\n"
            + _t(["Spread (USD)", "R̄ SM", "Cakupan SM", "R̄ S0", "R̄ S1", "ΔR̄ SM−S0 [IK 95%]",
                  "ΔR̄ SM−S1 [IK 95%]", "Putusan"], baris)
            + "\nKriteria: RQ2 didukung pada spread S bila batas bawah IK 95% ΔR̄ > 0 untuk SM − S0 "
            f"dan SM − S1.\n\n**Spread tempat RQ2 {M} didukung: {didukung}.**\n\n"
            + _t(["Strategi", "Σ R", "Status", "Spread impas (USD)"], impas))


def _cocok(cek):
    baris = []
    for c in cek:
        rincian = c.get("rincian") or ", ".join(f"{k}: {n}" for k, n in c.get("kolom_beda", {}).items())
        baris.append([c["cek"], c["status"], rincian or "–"])
    return "## Pencocokan dengan hasil tersegel\n\n" + _t(["Cek", "Status", "Rincian"], baris)


def tulis(h, meta, cek):
    M = h["model"]
    kelas = ", ".join(f"{k} {n}" for k, n in h["jumlah_kelas"].items())
    kepala = (f"# Evaluasi Data Uji per Model: {M}\n\n"
              f"- Dibuka: {meta['waktu']} (commit `{meta.get('commit') or '-'}`)\n"
              f"- Event berlabel: {h['n']} ({kelas}); {h['n_minggu']} minggu, "
              f"{h['rentang_session_date'][0]} s.d. {h['rentang_session_date'][1]}\n"
              f"- Event valid {meta['n_event_valid']}, dikeluarkan saat pelabelan "
              f"{meta['n_dikeluarkan']}\n"
              f"- Bootstrap klaster mingguan: {h['parameter']['bootstrap']['n']} ulangan, seed "
              f"{h['parameter']['bootstrap']['seed']}\n")
    return "\n".join([kepala, _rq1(h, M), _klasifikasi(h, M), _rq2(h, M), _cocok(cek)])
