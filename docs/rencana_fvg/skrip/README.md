# Skrip pemeriksaan rencana FVG

Skrip ini dipakai untuk menghitung frekuensi dan membuat gambar di `docs/RENCANA_EKSPLORASI_FVG.md`.
Semuanya hanya membaca event pengembangan dan tidak membaca label. Ini **bukan** kode fitur model.

Kebutuhan: Python dengan `pandas` dan `matplotlib`. Jalankan dari folder ini, karena keluaran
sementara (`fitur_dev.pkl`, `ev.csv`) ditulis ke folder kerja.

```bash
python frek2.py ../../../runs/tesis/data
```

```bash
python plot2.py ../../../runs/tesis/data ..
```

```bash
python prep.py ../../../data/raw/XAUUSD_H1.csv ev.csv
```

```bash
python plot.py ../ilustrasi_f06_f07_f10.png
```

| Skrip | Keluaran |
|---|---|
| `fvg_lib.py` | Definisi FVG H1/Daily, fresh, belum tertutup, F3–F6 (draf) |
| `frek2.py` | Frekuensi Bagian 5 dan K |
| `plot2.py` | `ilustrasi_F5_F6.png`, `ilustrasi_F3_F4_h1.png` (butuh `fitur_dev.pkl` dari `frek2.py`) |
| `prep.py`, `plot.py` | `ilustrasi_f06_f07_f10.png` (event dihitung ulang dari data mentah, hanya untuk penjelasan) |
