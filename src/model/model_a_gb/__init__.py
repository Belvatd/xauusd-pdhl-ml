"""Model A: Gradient Boosting (LightGBM) tiga kelas dengan 17 fitur blok A. EKSPLORATIF.

Spesifikasi fitur dan adendum label 2/1/12 ada di `docs/RENCANA_EKSPLORASI_FVG.md` (Bagian 4 dan 10).

Modul:
    spesifikasi    parameter terkunci dan daftar 17 fitur blok A
    fitur          fitur point-in-time per event + uji pemotongan
    ablation       walk-forward LightGBM model A dengan grid dan aturan GB tesis
    label_lain     label selain Kunci-1 (2/1/12) dan pembanding B0/B1-nya
    uji            model akhir, kalibrasi τ, gladi, dan pembukaan data uji
    uji_label_lain gladi dan pembukaan data uji untuk label selain Kunci-1

CLI: `python -m model.model_a_gb <tahap> --config configs/fvg_2_1_12.json`.
Keluaran ditulis ke `runs/<config>/model/eksplorasi_fvg/` (nama folder run lama dipertahankan).
"""
