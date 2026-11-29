"""Bangun dokumen materi: siapkan gambar yang dirujuk, lalu Markdown → HTML → PDF Letter.

Pemakaian (dari akar repo, dengan Python yang punya paket `markdown`):

    python docs/materi/alat/bangun.py                    # semua dokumen
    python docs/materi/alat/bangun.py gradient_boosting  # satu dokumen
    python docs/materi/alat/bangun.py --tanpa-pdf        # hanya gambar dan pemeriksaan

Folder `gambar/` tiap dokumen diisi ulang dari tautan gambar di Markdown-nya: PNG disalin apa
adanya dari folder run (keluaran tahap `gambar` model dan `gambar_de.py`; tidak ada model yang
dijalankan), SVG dibuat dari `diagram.py`. Berkas yang tidak lagi dirujuk dihapus. PDF dicetak
dengan Google Chrome tanpa tampilan (`--chrome` untuk lokasi lain).

Dokumen ini untuk pembaca luar (dosen), jadi build gagal bila:
- gambar yang dirujuk tidak ada di sumber mana pun;
- nomor "Gambar N." atau "Tabel N." tidak berurutan;
- istilah internal (lihat `TERLARANG`) atau blok kode muncul di Markdown;
- halaman PDF bukan Letter (612 × 792 pt).
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ALAT = Path(__file__).resolve().parent
MATERI = ALAT.parent
REPO = MATERI.parent.parent
sys.path.insert(0, str(ALAT))

from diagram import DIAGRAM  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
# md dokumen, lalu folder sumber PNG (relatif terhadap folder run) menurut urutan pencarian
_GB, _LSTM, _BANDING = (f"model/{m}/gambar" for m in ("gradient_boosting", "lstm", "perbandingan"))
DOKUMEN = {
    "data_engineering": {"md": "PROSES_DATA_ENGINEERING.md",
                         "sumber": ("materi/data_engineering", _GB)},   # dibuat gambar_de.py
    "gradient_boosting": {"md": "PEMODELAN_GRADIENT_BOOSTING.md", "sumber": (_GB, _BANDING)},
    "lstm": {"md": "PEMODELAN_LSTM.md", "sumber": (_LSTM, _GB, _BANDING)},
    # dibuat gambar_evaluasi.py dari berkas beku evaluasi data uji
    "evaluasi_gb": {"md": "EVALUASI_GRADIENT_BOOSTING.md", "sumber": ("materi/evaluasi_uji/gb",)},
    "evaluasi_lstm": {"md": "EVALUASI_LSTM.md", "sumber": ("materi/evaluasi_uji/lstm",)},
}
TERLARANG = ("Proposal Final", "kuesioner", "DSS", "Databricks", "Adendum", "Kunci-1", "Kunci-2",
             "SHA", "rekonsiliasi")


class BuildGagal(RuntimeError):
    pass


def tautan_gambar(teks):
    return re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", teks)


def siapkan_gambar(nama, teks, runs):
    """Isi `gambar/` hanya dengan berkas yang dirujuk Markdown; kembalikan jumlahnya."""
    tujuan = MATERI / nama / "gambar"
    tujuan.mkdir(parents=True, exist_ok=True)
    dirujuk = []
    for t in tautan_gambar(teks):
        jalur = Path(t)
        if jalur.parent != Path("gambar"):
            raise BuildGagal(f"{nama}: gambar harus di folder gambar/, didapat {t}")
        dirujuk.append(jalur.name)
    for berkas in dirujuk:
        if berkas.endswith(".svg"):
            if berkas not in DIAGRAM[nama]:
                raise BuildGagal(f"{nama}: diagram {berkas} tidak didefinisikan di diagram.py")
            (tujuan / berkas).write_text(DIAGRAM[nama][berkas](), encoding="utf-8")
            continue
        calon = [runs / folder / berkas for folder in DOKUMEN[nama]["sumber"]]
        sumber = next((c for c in calon if c.is_file()), None)
        if sumber is None:
            raise BuildGagal(f"{nama}: {berkas} tidak ada di " + ", ".join(DOKUMEN[nama]["sumber"]))
        shutil.copyfile(sumber, tujuan / berkas)
    for lama in tujuan.iterdir():
        if lama.name not in dirujuk:
            lama.unlink()
    return len(dirujuk)


def periksa_md(nama, teks):
    galat = []
    for jenis, pola in (("Gambar", r"^\*Gambar (\d+)\."), ("Tabel", r"^\*\*Tabel (\d+)\.\*\*")):
        nomor = [int(n) for n in re.findall(pola, teks, flags=re.M)]
        if nomor != list(range(1, len(nomor) + 1)):
            galat.append(f"nomor {jenis} tidak berurutan: {nomor}")
        dirujuk = {int(n) for n in re.findall(rf"{jenis} (\d+)", teks)}
        if dirujuk - set(nomor):
            galat.append(f"{jenis} dirujuk tetapi tidak ada: {sorted(dirujuk - set(nomor))}")
    if len(re.findall(r"^\*Gambar \d+\.", teks, flags=re.M)) != len(tautan_gambar(teks)):
        galat.append("jumlah keterangan gambar tidak sama dengan jumlah gambar")
    for kata in TERLARANG:
        if re.search(rf"\b{re.escape(kata)}\b", teks, flags=re.I):
            galat.append(f"istilah internal: {kata}")
    if "`" in teks:
        galat.append("ada kode (tanda `) di dokumen")
    if galat:
        raise BuildGagal(f"{nama}:\n  " + "\n  ".join(galat))


def ke_html(teks):
    try:
        import markdown
    except ModuleNotFoundError as exc:
        raise BuildGagal("paket `markdown` belum terpasang (pip install markdown)") from exc
    md = markdown.Markdown(extensions=["tables", "toc", "attr_list", "sane_lists"],
                           extension_configs={"toc": {"toc_depth": "2-2"}})
    isi = md.convert(teks)
    isi = re.sub(r"<p>(<img [^>]*>)\s*<em>(.*?)</em></p>",
                 r"<figure>\1<figcaption>\2</figcaption></figure>", isi, flags=re.S)
    isi = re.sub(r"<p>(<strong>Tabel \d+\.</strong>.*?)</p>", r'<p class="judul-tabel">\1</p>',
                 isi, flags=re.S)

    def tandai(m):
        kolom = m.group(0).split("</tr>")[0].count("<th")
        return m.group(0).replace("<table>", '<table class="lebar">', 1) if kolom >= 9 else m.group(0)
    isi = re.sub(r"<table>.*?</table>", tandai, isi, flags=re.S)
    daftar = f'<nav class="daftar-isi"><p class="judul-daftar">Daftar isi</p>{md.toc}</nav>'
    isi = isi.replace("<!-- daftar-isi -->", daftar)
    judul = re.search(r"<h1[^>]*>(.*?)</h1>", isi, flags=re.S)
    judul = re.sub(r"<[^>]+>", "", judul.group(1)) if judul else "Dokumen"
    css = (ALAT / "gaya.css").read_text(encoding="utf-8")
    return (f'<!doctype html><html lang="id"><head><meta charset="utf-8"><title>{judul}</title>'
            f"<style>{css}</style></head><body>{isi}</body></html>")


def info_pdf(pdf):
    """(himpunan ukuran halaman dalam pt, jumlah halaman) dari isi PDF."""
    data = pdf.read_bytes()
    kotak = re.findall(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    ukuran = {(round(float(c) - float(a)), round(float(d) - float(b))) for a, b, c, d in kotak}
    return ukuran, len(re.findall(rb"/Type\s*/Page[^s]", data))


def cetak_pdf(nama, html, chrome):
    folder = MATERI / nama
    sementara = folder / ".bangun_sementara.html"
    pdf = folder / DOKUMEN[nama]["md"].replace(".md", ".pdf")
    sementara.write_text(html, encoding="utf-8")
    try:
        hasil = subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf}", sementara.as_uri()],
            capture_output=True, text=True, timeout=180)
    finally:
        sementara.unlink(missing_ok=True)
    if hasil.returncode != 0 or not pdf.is_file():
        raise BuildGagal(f"Chrome gagal mencetak {pdf.name}: {hasil.stderr.strip()[-400:]}")
    ukuran, halaman = info_pdf(pdf)
    if ukuran != {(612, 792)}:
        raise BuildGagal(f"{pdf.name}: ukuran halaman {ukuran}, seharusnya Letter 612 × 792 pt")
    return pdf, halaman


def bangun(nama, runs, chrome, tanpa_pdf=False):
    md = MATERI / nama / DOKUMEN[nama]["md"]
    if not md.is_file():
        raise BuildGagal(f"{md} belum ada")
    teks = md.read_text(encoding="utf-8")
    periksa_md(nama, teks)
    n_gambar = siapkan_gambar(nama, teks, runs)
    if tanpa_pdf:
        return f"{nama}: pemeriksaan lulus ({n_gambar} gambar)"
    pdf, halaman = cetak_pdf(nama, ke_html(teks), chrome)
    return (f"{nama}: {pdf.relative_to(REPO)} ({halaman} halaman, {n_gambar} gambar, "
            f"{pdf.stat().st_size // 1024} KB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dokumen", nargs="*", help=f"{' atau '.join(DOKUMEN)}; default: semua")
    ap.add_argument("--runs", default=str(REPO / "runs" / "tesis"), help="folder run sumber gambar")
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--tanpa-pdf", action="store_true")
    args = ap.parse_args(argv)
    asing = [d for d in args.dokumen if d not in DOKUMEN]
    if asing:
        ap.error(f"dokumen tidak dikenal: {', '.join(asing)}")
    try:
        for nama in args.dokumen or list(DOKUMEN):
            print(bangun(nama, Path(args.runs), args.chrome, args.tanpa_pdf))
    except BuildGagal as exc:
        print(f"GAGAL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
