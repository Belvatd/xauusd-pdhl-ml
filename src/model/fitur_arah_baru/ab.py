"""Grup AB: angka bulat (RENCANA_SARING_FITUR_ARAH.md Bagian 4, dikunci di commit `70ad613`).

Mekanisme (Osler 2003): take-profit menumpuk di angka bulat (pembalik), stop-loss sedikit di luarnya
(pemercepat). Semua harga dihitung dalam bilangan bulat seperseribu USD supaya kelipatan $10/$50/$100
tepat, tanpa galat pembulatan.

- AB1/AB3/AB4: jarak (ATR) dari level ke kelipatan $50/$100/$10 terdekat **di arah tembus**, ketat
  (kelipatan yang sama dengan level tidak dihitung).
- AB2: jarak ke kelipatan $50 terdekat **di arah balik** (boleh 0 bila level tepat di angka bulat).
- AB5: 1 bila close candle sentuhan melewati kelipatan $10 yang belum dilewati saat candle dibuka
  (searah d).
- AB6: posisi level dalam kisi $10, dicerminkan dengan d (0 = di angka bulat, mendekati 1 = tepat
  sebelum angka bulat berikutnya di arah tembus).

Hanya level (sesi sebelumnya), ATR bar keputusan, dan open/close candle keputusan yang dipakai.
"""
SKALA = 1000                      # harga XAUUSD bertiga desimal
KOLOM = ["AB1_jarak_b50_terus", "AB2_jarak_b50_balik", "AB3_jarak_b100_terus", "AB4_jarak_b10_terus",
         "AB5_lewat_bulat_sentuh", "AB6_posisi_kisi10"]


def _int(x):
    return int(round(float(x) * SKALA))


def bulat_terus(level, d, grid):
    """Kelipatan grid terdekat di arah d, ketat (bilangan bulat seperseribu)."""
    g = grid * SKALA
    if d == 1:
        return (level // g + 1) * g
    return -((-level) // g + 1) * g          # kelipatan terbesar yang < level


def bulat_balik(level, d, grid):
    """Kelipatan grid terdekat di arah −d, boleh sama dengan level."""
    g = grid * SKALA
    if d == 1:
        return (level // g) * g
    return -((-level) // g) * g               # kelipatan terkecil yang >= level


def lewat(o, c, d, grid=10):
    """1 bila ada kelipatan grid m dengan o < m <= c (d = +1) atau c <= m < o (d = −1)."""
    g = grid * SKALA
    if d == 1:
        return int(c // g > o // g)
    return int((-c) // g > (-o) // g)          # cermin: −o < −m <= −c


def hitung(e, bar):
    d = int(e["direction_d"])
    if d not in (1, -1):
        raise ValueError(f"{e['event_id']}: d tidak dikenal")
    lvl, atr = _int(e["level_price"]), float(e["atr14_h1"])
    if not atr > 0:
        raise ValueError(f"{e['event_id']}: ATR tidak positif")
    o, c = _int(bar["open"]), _int(bar["close"])
    if abs(c - _int(e["entry_price"])) > 1:
        raise ValueError(f"{e['event_id']}: close bar keputusan != entry")
    jarak = lambda b: abs(b - lvl) / SKALA / atr  # noqa: E731
    g10 = 10 * SKALA
    pos = (lvl % g10) / g10 if d == 1 else ((-lvl) % g10) / g10
    return {"AB1_jarak_b50_terus": jarak(bulat_terus(lvl, d, 50)),
            "AB2_jarak_b50_balik": jarak(bulat_balik(lvl, d, 50)),
            "AB3_jarak_b100_terus": jarak(bulat_terus(lvl, d, 100)),
            "AB4_jarak_b10_terus": jarak(bulat_terus(lvl, d, 10)),
            "AB5_lewat_bulat_sentuh": lewat(o, c, d),
            "AB6_posisi_kisi10": pos}
