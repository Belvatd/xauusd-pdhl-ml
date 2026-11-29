"""Diagram alur SVG yang melebar dulu sampai lebar isi kertas Letter, baru turun ke baris berikutnya.

Dua bentuk:
    alur()  kotak berurutan kiri → kanan; bila baris penuh, panah turun dan baris baru mulai dari kiri.
    pita()  pita waktu per tahun (mis. lipatan walk-forward dan pembagian data).

Lebar kanvas tetap 672 px = 7 inci pada 96 dpi, yaitu lebar isi Letter potret dengan margin 0,75 inci.
Teks dibungkus dengan perkiraan lebar huruf; bila ada kata yang tetap tidak muat, pembuatan gagal
(`TidakMuat`) supaya diagram yang melewati tepi kertas tidak pernah tertulis diam-diam.

Hanya pustaka standar. Palet mengikuti `src/model/gradient_boosting/gambar/gaya.py`.
"""
from html import escape

LEBAR = 672
TEKS = "#0b0b0b"
TEKS_2 = "#52514e"
GARIS = "#8a8983"
HURUF = "Helvetica Neue, Helvetica, Arial, sans-serif"

# jenis kotak -> (isi, garis tepi)
WARNA = {
    "data": ("#f0efec", "#8a8983"),
    "proses": ("#e6f0fd", "#2a78d6"),
    "hasil": ("#fdeee6", "#eb6834"),
    "kunci": ("#e3f6ee", "#1baf7a"),
    "nanti": ("#fcfcfb", "#8a8983"),
}
PITA_WARNA = {
    "pemanasan": ("#b9b8b2", "Pemanasan indikator"),
    "latih": ("#2a78d6", "Latih"),
    "validasi": ("#eb6834", "Validasi (di luar sampel)"),
    "kalibrasi": ("#1baf7a", "Kalibrasi τ"),
    "uji": ("#52514e", "Uji (tersegel)"),
}

UKURAN_JUDUL, UKURAN_BARIS = 11.0, 10.0
FAKTOR_TEBAL, FAKTOR_BIASA = 0.60, 0.54      # perkiraan lebar rata-rata huruf per ukuran huruf
PAD_X, PAD_Y, JARAK_BARIS = 8, 9, 13
CELAH_X, CELAH_Y, TINGGI_LENGKUNG = 26, 30, 16


class TidakMuat(ValueError):
    """Teks atau kotak melewati lebar kanvas."""


def _lebar_teks(teks, ukuran, tebal):
    return len(teks) * ukuran * (FAKTOR_TEBAL if tebal else FAKTOR_BIASA)


def bungkus(teks, lebar, ukuran, tebal=False):
    """Pecah `teks` per kata menjadi baris-baris yang lebarnya tidak melebihi `lebar` piksel.

    Tanda baris baru di `teks` selalu memulai baris baru."""
    baris = []
    for potong in teks.split("\n"):
        kini = ""
        for kata in potong.split():
            if _lebar_teks(kata, ukuran, tebal) > lebar:
                raise TidakMuat(f"kata '{kata}' lebih lebar daripada kotak ({lebar:.0f} px)")
            calon = f"{kini} {kata}".strip()
            if kini and _lebar_teks(calon, ukuran, tebal) > lebar:
                baris.append(kini)
                kini = kata
            else:
                kini = calon
        if kini:
            baris.append(kini)
    return baris


def _kepala():
    return ('<defs><marker id="p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{GARIS}"/></marker></defs>')


def _svg(tinggi, isi, judul):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LEBAR} {tinggi:.0f}" '
            f'width="{LEBAR}" height="{tinggi:.0f}" font-family="{HURUF}" role="img">'
            f'<title>{escape(judul)}</title>{_kepala()}{"".join(isi)}</svg>\n')


def _teks(x, y, isi, ukuran, tebal=False, warna=TEKS, jangkar="middle"):
    berat = ' font-weight="700"' if tebal else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{ukuran}" fill="{warna}" '
            f'text-anchor="{jangkar}"{berat}>{escape(isi)}</text>')


def alur(simpul, kolom, judul, lompat=(), putus=()):
    """Diagram alur berurutan.

    simpul: daftar dict {id, judul, isi, jenis}; `isi` satu kalimat pendek (boleh kosong).
    kolom:  jumlah kotak per baris. Kotak ke-(kolom+1) pindah ke baris berikutnya.
    lompat: pasangan (id_asal, id_tujuan) untuk panah tambahan; keduanya harus sebaris.
    putus:  id simpul yang panah masuknya digambar putus-putus (langkah yang belum dijalankan).
    """
    lebar_kotak = (LEBAR - (kolom - 1) * CELAH_X - 2) / kolom
    if lebar_kotak < 90:
        raise TidakMuat(f"{kolom} kotak per baris terlalu sempit ({lebar_kotak:.0f} px)")
    dalam = lebar_kotak - 2 * PAD_X
    kotak = []
    for s in simpul:
        j = bungkus(s["judul"], dalam, UKURAN_JUDUL, tebal=True)
        b = bungkus(s.get("isi", ""), dalam, UKURAN_BARIS)
        kotak.append({**s, "j": j, "b": b,
                      "tinggi": 2 * PAD_Y + JARAK_BARIS * (len(j) + len(b)) + (3 if b else 0)})
    indeks = {s["id"]: i for i, s in enumerate(simpul)}
    if len(indeks) != len(simpul):
        raise ValueError("id simpul harus unik")
    baris_lompat = set()
    for a, t in lompat:
        if indeks[a] // kolom != indeks[t] // kolom or indeks[t] - indeks[a] < 2:
            raise ValueError(f"lompat {a} → {t} harus sebaris dan melewati minimal satu kotak")
        baris_lompat.add(indeks[a] // kolom)

    isi, y = [], 1.0
    posisi = {}
    for r in range(0, len(kotak), kolom):
        deret = kotak[r:r + kolom]
        if r // kolom in baris_lompat:
            y += TINGGI_LENGKUNG
        tinggi = max(k["tinggi"] for k in deret)
        for c, k in enumerate(deret):
            x = 1 + c * (lebar_kotak + CELAH_X)
            posisi[k["id"]] = (x, y, tinggi)
            warna_isi, warna_tepi = WARNA[k.get("jenis", "proses")]
            garis = ' stroke-dasharray="5 3"' if k.get("jenis") == "nanti" else ""
            isi.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{lebar_kotak:.1f}" '
                       f'height="{tinggi:.1f}" rx="6" fill="{warna_isi}" stroke="{warna_tepi}" '
                       f'stroke-width="1.3"{garis}/>')
            ty = y + (tinggi - k["tinggi"]) / 2 + PAD_Y + UKURAN_JUDUL - 1
            for teks_j in k["j"]:
                isi.append(_teks(x + lebar_kotak / 2, ty, teks_j, UKURAN_JUDUL, tebal=True))
                ty += JARAK_BARIS
            ty += 3
            for teks_b in k["b"]:
                isi.append(_teks(x + lebar_kotak / 2, ty, teks_b, UKURAN_BARIS, warna=TEKS_2))
                ty += JARAK_BARIS
        y += tinggi + CELAH_Y

    def gaya(tujuan):
        return ' stroke-dasharray="5 3"' if tujuan in putus else ""

    for i in range(len(kotak) - 1):
        a, t = kotak[i]["id"], kotak[i + 1]["id"]
        ax, ay, at = posisi[a]
        tx, ty, _ = posisi[t]
        if (i + 1) % kolom:                                   # sebaris: panah mendatar
            d = f"M{ax + lebar_kotak:.1f},{ay + at / 2:.1f} H{tx - 2:.1f}"
        else:                                                 # ganti baris: turun lalu ke kiri
            tengah = ay + at + CELAH_Y / 2 - (TINGGI_LENGKUNG / 2 if (i + 1) // kolom in baris_lompat else 0)
            d = (f"M{ax + lebar_kotak / 2:.1f},{ay + at:.1f} V{tengah:.1f} "
                 f"H{tx + lebar_kotak / 2:.1f} V{ty - 2:.1f}")
        isi.append(f'<path d="{d}" fill="none" stroke="{GARIS}" stroke-width="1.4" '
                   f'marker-end="url(#p)"{gaya(t)}/>')
    for a, t in lompat:
        ax, ay, _ = posisi[a]
        tx, ty, _ = posisi[t]
        atas = ay - TINGGI_LENGKUNG + 4
        d = (f"M{ax + lebar_kotak / 2 + 14:.1f},{ay:.1f} V{atas:.1f} "
             f"H{tx + lebar_kotak / 2 - 14:.1f} V{ty - 2:.1f}")
        isi.append(f'<path d="{d}" fill="none" stroke="{GARIS}" stroke-width="1.4" '
                   f'marker-end="url(#p)"{gaya(t)}/>')
    return _svg(y - CELAH_Y + 2, isi, judul)


def pita(baris, tahun, judul, catatan=None, nama=None):
    """Pita waktu: satu baris per tahap, satu sel per tahun.

    baris: daftar (label, {tahun: jenis}) dengan jenis salah satu kunci `PITA_WARNA`.
    tahun: urutan tahun yang menjadi kolom.
    nama:  pengganti teks legenda per jenis (mis. {"latih": "Pengembangan"}).
    """
    lebar_label, tinggi_sel, celah = 150, 20, 4
    lebar_sel = (LEBAR - lebar_label - 2) / len(tahun)
    if lebar_sel < 30:
        raise TidakMuat(f"{len(tahun)} tahun terlalu banyak untuk lebar kanvas")
    isi, y = [], 14.0
    for c, th in enumerate(tahun):
        isi.append(_teks(lebar_label + c * lebar_sel + lebar_sel / 2, y, str(th), UKURAN_BARIS,
                         warna=TEKS_2))
    y += 8
    dipakai = []
    for label, sel in baris:
        if _lebar_teks(label, UKURAN_BARIS, False) > lebar_label - 6:
            raise TidakMuat(f"label '{label}' lebih lebar daripada kolom label")
        isi.append(_teks(0, y + tinggi_sel / 2 + 3.5, label, UKURAN_BARIS, jangkar="start"))
        for c, th in enumerate(tahun):
            jenis = sel.get(th)
            warna = PITA_WARNA[jenis][0] if jenis else "#f0efec"
            if jenis and jenis not in dipakai:
                dipakai.append(jenis)
            isi.append(f'<rect x="{lebar_label + c * lebar_sel + 1:.1f}" y="{y:.1f}" '
                       f'width="{lebar_sel - 2:.1f}" height="{tinggi_sel}" rx="3" fill="{warna}"/>')
        y += tinggi_sel + celah
    y += 12
    x = float(lebar_label)
    for jenis in PITA_WARNA:
        if jenis not in dipakai:
            continue
        warna, teks = PITA_WARNA[jenis][0], (nama or {}).get(jenis, PITA_WARNA[jenis][1])
        isi.append(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="11" height="11" rx="2" fill="{warna}"/>')
        isi.append(_teks(x + 16, y, teks, UKURAN_BARIS, warna=TEKS_2, jangkar="start"))
        x += 16 + _lebar_teks(teks, UKURAN_BARIS, False) + 22
    if x > LEBAR:
        raise TidakMuat("legenda pita melewati lebar kanvas")
    if catatan:
        y += 16
        if _lebar_teks(catatan, 9, False) > LEBAR:
            raise TidakMuat("catatan pita melewati lebar kanvas")
        isi.append(_teks(0, y, catatan, 9, warna=TEKS_2, jangkar="start"))
    return _svg(y + 6, isi, judul)
