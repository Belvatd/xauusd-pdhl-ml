"""Definisi diagram alur kedua dokumen materi. Setiap entri: nama berkas SVG -> isi SVG."""
from alur import alur, pita

TAHUN = list(range(2016, 2027))


def _s(id_, judul, isi="", jenis="proses"):
    return {"id": id_, "judul": judul, "isi": isi, "jenis": jenis}


def pembagian_data():
    def rentang(awal, akhir, jenis):
        return {t: jenis for t in range(awal, akhir + 1)}
    baris = [(f"Lipatan {i} walk-forward", {**rentang(2016, 2017 + i, "latih"), 2018 + i: "validasi"})
             for i in range(1, 6)]
    baris += [("Model akhir", rentang(2016, 2023, "latih")),
              ("Kalibrasi τ", {2024: "kalibrasi"}),
              ("Data uji", rentang(2025, 2026, "uji"))]
    return pita(baris, TAHUN, "Pembagian data menurut waktu",
                catatan="Data uji: 341 event, Januari 2025 – Juli 2026; belum dibuka pada tahap mana pun.")


def keputusan():
    return alur([
        _s("p", "Peluang terkalibrasi", "p(rev), p(cont), p(net) dari softmax(skor / τ)", "data"),
        _s("e", "Nilai harapan", "E(rev) = 2·p(rev)\n− p(cont) + m_rev·p(net)\nE(cont) = −0,5·E(rev)"),
        _s("d", "Bandingkan dengan δ", "δ = 0,1R, ditetapkan sebelum model dilatih"),
        _s("r", "Rekomendasi dari E(rev)", "≥ +0,1R: Reversal\n≤ −0,2R: Continuation\nselain itu: abstain (0R)", "hasil"),
    ], kolom=4, judul="Dari peluang ke rekomendasi")


def gb_gambaran_besar():
    return alur([
        _s("data", "Data berlabel", "candle H1, event sentuhan PDH/PDL, label triple barrier", "data"),
        _s("fitur", "Proses 1\nFitur", "15 fitur point-in-time untuk dev dan calib"),
        _s("banding", "Proses 2\nPembanding", "B0 dan B1; versi akhir dan OOF 2019–2023"),
        _s("wf", "Proses 3\nWalk-forward", "8 konfigurasi × 5 lipatan; terpilih d2_n100_m50"),
        _s("akhir", "Proses 4\nModel akhir", "dilatih sekali pada dev 2016–2023 (1.841 event)"),
        _s("tau", "Proses 5\nKalibrasi τ", "temperature scaling pada calib 2024; τ = 1,0100"),
        _s("aturan", "Proses 6\nAturan keputusan", "E(rev), E(cont), ambang δ = 0,1R", "hasil"),
        _s("nanti", "Berikutnya", "pembekuan model, satu kali uji pada data uji, evaluasi", "nanti"),
    ], kolom=4, judul="Alur pemodelan Gradient Boosting", lompat=[("fitur", "wf")], putus=["nanti"])


def lstm_gambaran_besar():
    return alur([
        _s("data", "Data berlabel", "candle H1, event sentuhan PDH/PDL, label triple barrier", "data"),
        _s("fitur", "Proses 1\nFitur sekuensial", "13 fitur per candle, jendela L candle"),
        _s("banding", "Proses 2\nPembanding", "B0 dan B1; identik dengan Gradient Boosting"),
        _s("wf", "Proses 3\nWalk-forward", "10 konfigurasi × 5 lipatan × 5 seed; terpilih L46_h32"),
        _s("akhir", "Proses 4\nModel akhir", "5 checkpoint + scaler dari dev 2016–2023"),
        _s("tau", "Proses 5\nKalibrasi τ", "temperature scaling pada calib 2024; τ = 1,2375"),
        _s("aturan", "Proses 6\nAturan keputusan", "E(rev), E(cont), ambang δ = 0,1R", "hasil"),
        _s("kunci", "Proses 7\nPembekuan", "semua komponen dibekukan sebelum data uji dibuka", "kunci"),
        _s("nanti", "Berikutnya", "satu kali uji pada data uji, lalu evaluasi", "nanti"),
    ], kolom=5, judul="Alur pemodelan LSTM", lompat=[("fitur", "wf")], putus=["nanti"])


def lstm_tensor():
    return alur([
        _s("event", "Event sentuhan", "candle keputusan t* (k = 0: sama dengan candle sentuhan)", "data"),
        _s("jendela", "Jendela 46 candle", "candle H1 t* − 45 sampai t*; tidak ada candle sesudah t*"),
        _s("fitur", "13 fitur per candle", "membentuk matriks 46 × 13 untuk setiap event"),
        _s("skala", "Penskalaan", "z-score dengan statistik data latih, dipotong ke ±10"),
        _s("lstm", "LSTM 1 lapis, 32 unit", "membaca candle berurutan; diambil keadaan tersembunyi terakhir"),
        _s("kepala", "Dropout dan lapis linear", "dropout 0,3 lalu 3 skor mentah (logit)"),
        _s("rata", "Rata-rata 5 seed", "logit lima model dirata-rata per event"),
        _s("prob", "Peluang 3 kelas", "softmax(logit / τ): Reversal, Continuation, Netral", "hasil"),
    ], kolom=4, judul="Dari event sentuhan ke peluang pada model LSTM")


def de_alur():
    return alur([
        _s("mentah", "Data mentah", "100.000 candle 1 jam, 2009–2026, waktu UTC", "data"),
        _s("bersih", "Pembersihan", "waktu New York; 126 candle artefak dibuang; tersisa 68.436 candle"),
        _s("sesi", "Sesi dan level", "2.988 sesi; PDH dan PDL diambil dari sesi sebelumnya"),
        _s("event", "Deteksi event", "sentuhan pertama pada tiap level per sesi: 2.524 event"),
        _s("saring", "Penyaringan", "115 event dikeluarkan; tersisa 2.409 event valid"),
        _s("bagi", "Pembagian data", "pengembangan 1.841, kalibrasi 227, uji 341 event"),
        _s("label", "Pelabelan", "Reversal, Continuation, atau Netral untuk 2.068 event "
                                 "pengembangan dan kalibrasi", "hasil"),
    ], kolom=4, judul="Alur data engineering")


def de_pembagian_data():
    tahun = list(range(2015, 2027))
    baris = [("Pemanasan indikator", {2015: "pemanasan"}),
             ("Pengembangan", {t: "latih" for t in range(2016, 2024)}),
             ("Kalibrasi", {2024: "kalibrasi"}),
             ("Uji", {2025: "uji", 2026: "uji"})]
    return pita(baris, tahun, "Pembagian data menurut waktu",
                catatan="Data uji berakhir Juli 2026. Riwayat 2009–2014 hanya dipakai untuk "
                        "menghitung nilai awal indikator.",
                nama={"pemanasan": "Tanpa event", "latih": "1.841 event", "kalibrasi": "227 event",
                      "uji": "341 event, disimpan terpisah"})


def evaluasi_alur():
    return alur([
        _s("beku", "Model dibekukan", "bobot, kalibrasi τ, ambang δ, dan pembanding dikunci", "kunci"),
        _s("buka", "Data uji dibuka satu kali", "341 event, Januari 2025 – Juli 2026", "data"),
        _s("prediksi", "Prediksi dicatat", "peluang dan rekomendasi disimpan sebelum label dihitung"),
        _s("label", "Label dihitung", "aturan triple barrier yang sama dengan data pengembangan"),
        _s("metrik", "Metrik dan interval", "log loss, Brier, ECE, R bersih; bootstrap klaster mingguan "
                                            "2.000 ulangan"),
        _s("putusan", "Putusan", "dibandingkan dengan kriteria yang ditetapkan sebelumnya", "hasil"),
    ], kolom=3, judul="Alur pengujian pada data uji")


DIAGRAM = {
    "evaluasi_gb": {"alur_evaluasi.svg": evaluasi_alur},
    "evaluasi_lstm": {"alur_evaluasi.svg": evaluasi_alur},
    "data_engineering": {
        "alur_data.svg": de_alur,
        "alur_pembagian_data.svg": de_pembagian_data,
    },
    "gradient_boosting": {
        "alur_gambaran_besar.svg": gb_gambaran_besar,
        "alur_pembagian_data.svg": pembagian_data,
        "alur_keputusan.svg": keputusan,
    },
    "lstm": {
        "alur_gambaran_besar.svg": lstm_gambaran_besar,
        "alur_pembagian_data.svg": pembagian_data,
        "alur_event_ke_peluang.svg": lstm_tensor,
        "alur_keputusan.svg": keputusan,
    },
}
