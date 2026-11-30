"""Eksplorasi fitur FVG dan candle sentuhan (Gradient Boosting, label 2/1/8). EKSPLORATIF.

Spesifikasi dikunci di `docs/RENCANA_EKSPLORASI_FVG.md` (commit 47e4de1) sebelum fitur dihitung.

Modul:
    spesifikasi    parameter terkunci dan daftar kolom blok A / blok F
    fvg            deteksi FVG H1/Daily (SIBI/BISI), fresh, belum tertutup
    fitur          fitur point-in-time per event + uji pemotongan
    ablation       walk-forward LightGBM model A vs A+F dengan grid dan aturan GB tesis

CLI: `python -m model.eksplorasi_fvg <fitur|ablation|semua> --config configs/tesis.json`.
Keluaran ditulis ke `runs/<config>/model/eksplorasi_fvg/`. Data uji tidak dibaca.
"""
