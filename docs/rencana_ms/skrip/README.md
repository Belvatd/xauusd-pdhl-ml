# Skrip pemeriksaan rencana market structure

Skrip ini dipakai untuk frekuensi dan gambar di `docs/RENCANA_EKSPLORASI_MS.md`. Semuanya hanya
membaca bar dan event pengembangan, tanpa membaca label. Ini **bukan** kode fitur model.

Kebutuhan: Python dengan `matplotlib`. Jalankan dari folder ini; `<runs>` = folder `runs/tesis`.

```bash
python frek_ms.py <runs>/data <runs>/model/gradient_boosting/data/features_dev.csv ms_dev.csv
```

```bash
python frek_htf.py <runs>/data <runs>/model/gradient_boosting/data/features_dev.csv ms_dev.csv ms_htf_dev.csv
```

```bash
python plot_ms.py <runs>/data ms_dev.csv ../ilustrasi_ms.png
```

```bash
python plot_htf.py <runs>/data ms_dev.csv ms_htf_dev.csv ../ilustrasi_ms_htf.png
```

| Skrip | Isi |
|---|---|
| `ms_lib.py` | Swing fraktal N = 3, BOS/CHoCH dengan close, MS1–MS8 (draf), bar H4/D1 |
| `frek_ms.py` | Frekuensi MS H1, korelasi dengan fitur tesis, uji pemotongan |
| `frek_htf.py` | Frekuensi MS1 H4/D1, tabel silang, uji pemotongan |
| `plot_ms.py`, `plot_htf.py` | `ilustrasi_ms.png`, `ilustrasi_ms_htf.png` |
