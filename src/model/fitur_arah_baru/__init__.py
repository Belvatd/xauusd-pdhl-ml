"""Kerangka calon fitur arah baru (docs/RENCANA_SARING_FITUR_ARAH.md). EKSPLORATIF.

Setiap grup calon adalah satu modul di paket ini yang berisi:

- `KOLOM`: daftar nama kolom calon;
- `hitung(e, bar)`: nilai kolom untuk satu event dari bar keputusannya, **atau**
  `hitung_semua(events, bars)`: bila butuh bar sebelumnya (dict event_id -> nilai kolom);
- opsional `BUTUH_SUMBER = True` dan `SUMBER = None` bila butuh berkas data lain (`--sumber`).

Modul didaftarkan di `GRUP` pada `__main__.py`. `python -m model.fitur_arah_baru <grup>` menghitung
fitur, menjalankan uji pemotongan (wajib 0 beda), dan menulis CSV untuk `model.penyaring_fitur`.
Grup lama (AB, LK, VO, AP, MT, WF) dihapus 4 Desember 2026; kodenya ada di riwayat git (`d690417`).
"""
