# Hasil Penyaringan Calon Fitur Arah (EKSPLORATIF)

Rencana: [RENCANA_SARING_FITUR_ARAH.md](RENCANA_SARING_FITUR_ARAH.md). Register lengkap ada di
rencana Bagian 7. Semua angka dari data dev 2016–2023, label 2/1/8, Reversal vs Continuation
(1.456 event). Data uji tidak dibaca.

## Grup AB — angka bulat (30 November 2026)

**Pelaksanaan:**
- Definisi dikunci di `70ad613`. Kode ada di `src/model/fitur_arah_baru/ab.py`, dengan 5 tes unit
  (kelipatan, contoh PDH, tembus angka bulat, cermin PDH/PDL, entry = close).
- Uji pemotongan di 4 titik (2.068 event): 0 beda.
- Penyaring dijalankan dengan cek banyak-uji, 300 pengacakan. Keluaran:
  [saring_fitur_arah/ab/laporan_saring.md](saring_fitur_arah/ab/laporan_saring.md).

| Kolom | AUC arah [IK 95%] | Selisih kuintil | Tahun searah | Korelasi maks blok A | p banyak-uji | Layak? |
|---|---|---|---|---|---|---|
| AB1 jarak ke $50 di arah tembus | 0,525 [0,492; 0,554] | 7% | 6/8 | −0,17 | 0,483 | tidak |
| AB2 jarak ke $50 di arah balik | 0,475 [0,440; 0,512] | 8% | 6/8 | −0,18 | 0,503 | tidak |
| AB3 jarak ke $100 di arah tembus | 0,528 [0,498; 0,558] | 8% | 6/8 | −0,16 | 0,363 | tidak |
| AB4 jarak ke $10 di arah tembus | 0,519 [0,486; 0,554] | 7% | 7/8 | −0,12 | 0,747 | tidak |
| AB5 close sentuhan melewati $10 | 0,495 [0,470; 0,521] | 1% | 4/8 | +0,54 | 1,000 | tidak |
| AB6 posisi dalam kisi $10 | 0,481 [0,448; 0,512] | 5% | 5/8 | −0,07 | 0,760 | tidak |

p95 maksimum |AUC − 0,5| dari label acak untuk 6 kolom: 0,042. Penyimpangan terbesar yang teramati 0,028 (AB3).

**Bacaan:**

1. **Tidak ada calon AB yang lolos.** IK AUC semua kolom memuat 0,5. Selisih antar kuintil
   1–8% (syarat 10%). p banyak-uji 0,36–1,00.
2. **Arah efeknya berlawanan dengan dugaan Osler**, walaupun lemah:
   - AB1 dan AB3: makin **jauh** angka bulat di depan level, sedikit **lebih banyak** Reversal.
     Dugaannya justru angka bulat yang dekat di depan memicu reversal.
   - AB2: angka bulat yang baru dilewati tidak diikuti lebih banyak Continuation.

   Karena semuanya di dalam derau, ini dibaca sebagai "tidak ada efek", bukan "efek terbalik".
3. **AB5 hampir duplikat c1** (body candle sentuhan, korelasi +0,54). Candle yang menembus angka
   bulat biasanya candle dengan body besar.
4. Kemungkinan penyebab:
   - Penumpukan order di angka bulat yang dilaporkan Osler berasal dari FX antarbank 1999–2000.
     Pola itu mungkin tidak ada, atau sudah habis diperdagangkan, di XAUUSD 2016–2023.
   - Fitur ini mungkin terlalu kasar untuk H1. Kisi $10 hanya 1–3 ATR H1, jadi efek di sekitar angka
     bulat (beberapa dolar) mungkin terjadi di dalam satu candle.

**Status grup:** selesai, tidak ada calon untuk ablation. Lanjut ke grup LK (likuiditas di luar
level).
