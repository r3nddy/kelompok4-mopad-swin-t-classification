"""Audit konsistensi dataset MOPAD (FR-03).

Memeriksa ketidakkonsistenan antara file gambar, JSON anotasi COCO, dan aturan
bbox. Hasil ditampilkan ke terminal, lalu disimpan sebagai JSON dan Markdown di
``outputs/reports/`` agar bisa dikutip di laporan.

Jalankan dari root proyek:

    python -m src.audit
    python -m src.audit --tanpa-cek-gambar   # lewati verifikasi file korup
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src import config

# Jumlah contoh yang ditampilkan di laporan Markdown; hitungan tetap lengkap.
MAKS_CONTOH = 20


@dataclass
class HasilAudit:
    """Ringkasan satu split. Semua hitungan mengacu ke isi JSON/tanpa duplikasi."""

    split: str
    jumlah_gambar_disk: int = 0
    jumlah_gambar_json: int = 0
    jumlah_anotasi: int = 0
    gambar_tak_terdaftar: list[str] = field(default_factory=list)
    gambar_tanpa_anotasi: list[int] = field(default_factory=list)
    gambar_hilang: list[str] = field(default_factory=list)
    anotasi_yatim: list[int] = field(default_factory=list)
    bbox_invalid: list[dict] = field(default_factory=list)
    anotasi_duplikat: list[int] = field(default_factory=list)
    kategori_diluar: list[int] = field(default_factory=list)
    gambar_korup: list[str] = field(default_factory=list)


def folder_gambar(split: str) -> Path:
    """Mengembalikan folder gambar untuk split ``train`` atau ``val``."""
    return config.DATASET_RAW / f"{split}2017"


def path_anotasi(split: str) -> Path:
    """Mengembalikan path file anotasi COCO untuk satu split."""
    return config.ANNOTATIONS_DIR / config.SPLIT_FILES[split]


def muat_anotasi(path: Path) -> dict:
    """Membaca file anotasi COCO.

    Argumen:
        path: Path ke ``instances_*.json``.

    Mengembalikan:
        Isi JSON COCO (``images``, ``annotations``, ``categories``).
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Anotasi tidak ditemukan: {path}. Unduh MOPAD dulu ke dataset/raw/MOPAD/."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def audit_split(split: str, cek_gambar: bool = True) -> HasilAudit:
    """Menjalankan seluruh pemeriksaan FR-03 untuk satu split.

    Argumen:
        split: Nama split (``train`` atau ``val``).
        cek_gambar: Jika True, buka setiap file untuk mendeteksi gambar korup.

    Mengembalikan:
        ``HasilAudit`` berisi daftar temuan per jenis.
    """
    return audit_folder(folder_gambar(split), path_anotasi(split), split, cek_gambar)


def audit_folder(folder: Path, path_json: Path, split: str, cek_gambar: bool = True) -> HasilAudit:
    """Audit satu pasang folder gambar + JSON anotasi.

    Dipisah dari ``audit_split`` supaya bisa diuji dengan data sintetis.
    """
    coco = muat_anotasi(path_json)

    hasil = HasilAudit(
        split=split,
        jumlah_gambar_json=len(coco["images"]),
        jumlah_anotasi=len(coco["annotations"]),
    )

    gambar_json = {img["id"]: img for img in coco["images"]}
    nama_di_json = {Path(img["file_name"]).name: img for img in coco["images"]}
    file_disk = {p.name for p in folder.glob("*.jpg")}
    hasil.jumlah_gambar_disk = len(file_disk)

    # 1. Gambar di disk yang tidak terdaftar di JSON.
    hasil.gambar_tak_terdaftar = sorted(file_disk - set(nama_di_json))

    # 2. Entri JSON yang file-nya tidak ada di disk.
    hasil.gambar_hilang = sorted(nama for nama in nama_di_json if nama not in file_disk)

    # 3. Gambar terdaftar yang tidak punya satu pun anotasi.
    id_punya_anotasi = {ann["image_id"] for ann in coco["annotations"]}
    hasil.gambar_tanpa_anotasi = sorted(
        img_id for img_id in gambar_json if img_id not in id_punya_anotasi
    )

    ids_kategori_valid = {kat["id"] for kat in coco["categories"]}
    id_duplikat, id_yatim, bbox_buruk, id_kategori_salah = _periksa_anotasi(
        coco["annotations"], gambar_json, ids_kategori_valid
    )
    hasil.anotasi_duplikat = id_duplikat
    hasil.anotasi_yatim = id_yatim
    hasil.bbox_invalid = bbox_buruk
    hasil.kategori_diluar = id_kategori_salah

    # 4. Gambar korup — hanya file yang memang ada dan terdaftar.
    if cek_gambar:
        hasil.gambar_korup = _cari_gambar_korup(folder, set(nama_di_json) & file_disk)

    return hasil


def _periksa_anotasi(
    anotasi: list[dict], gambar_json: dict[int, dict], ids_kategori_valid: set[int]
) -> tuple[list[int], list[int], list[dict], list[int]]:
    """Memeriksa anotasi: duplikat, yatim, bbox tidak valid, kategori asing.

    Mengembalikan:
        Tuple ``(id_duplikat, id_yatim, bbox_invalid, id_kategori_salah)``.
    """
    id_duplikat: list[int] = []
    id_yatim: list[int] = []
    bbox_invalid: list[dict] = []
    id_kategori_salah: list[int] = []
    kunci_terlihat: dict[tuple, int] = {}

    for ann in anotasi:
        ann_id = ann["id"]
        image_id = ann["image_id"]

        if image_id not in gambar_json:
            id_yatim.append(ann_id)
            continue

        if ann["category_id"] not in ids_kategori_valid:
            id_kategori_salah.append(ann_id)

        x, y, w, h = ann["bbox"]
        lebar_gambar = gambar_json[image_id]["width"]
        tinggi_gambar = gambar_json[image_id]["height"]
        if not _bbox_valid(x, y, w, h, lebar_gambar, tinggi_gambar):
            bbox_invalid.append(
                {
                    "annotation_id": ann_id,
                    "image_id": image_id,
                    "bbox": ann["bbox"],
                    "ukuran_gambar": [lebar_gambar, tinggi_gambar],
                }
            )

        # Duplikat = bbox identik untuk gambar + kategori yang sama.
        kunci = (image_id, ann["category_id"], *(round(v, 2) for v in ann["bbox"]))
        if kunci in kunci_terlihat:
            id_duplikat.append(ann_id)
        else:
            kunci_terlihat[kunci] = ann_id

    return id_duplikat, id_yatim, bbox_invalid, id_kategori_salah


def _bbox_valid(x: float, y: float, w: float, h: float, lebar: int, tinggi: int) -> bool:
    """True bila bbox punya ukuran positif dan berada di dalam batas gambar."""
    if w <= 0 or h <= 0:
        return False
    # Toleransi 1 piksel untuk pembulatan koordinat COCO.
    return x >= -1 and y >= -1 and x + w <= lebar + 1 and y + h <= tinggi + 1


def _cari_gambar_korup(folder: Path, nama_diperiksa: set[str]) -> list[str]:
    """Membuka tiap file sekali; mengembalikan nama file yang gagal dibaca."""
    korup: list[str] = []
    for nama in sorted(nama_diperiksa):
        try:
            with Image.open(folder / nama) as img:
                img.verify()
        except (UnidentifiedImageError, OSError):
            korup.append(nama)
    return korup


def ringkas_ke_terminal(hasil: HasilAudit) -> None:
    """Mencetak ringkasan temuan satu split ke stdout."""
    print(f"\n=== Audit split '{hasil.split}' ===")
    print(f"Gambar di disk            : {hasil.jumlah_gambar_disk}")
    print(f"Gambar terdaftar di JSON  : {hasil.jumlah_gambar_json}")
    print(f"Anotasi                   : {hasil.jumlah_anotasi}")
    print(f"Gambar tak terdaftar      : {len(hasil.gambar_tak_terdaftar)}")
    print(f"Gambar terdaftar hilang   : {len(hasil.gambar_hilang)}")
    print(f"Gambar tanpa anotasi      : {len(hasil.gambar_tanpa_anotasi)}")
    print(f"Anotasi yatim             : {len(hasil.anotasi_yatim)}")
    print(f"Bbox tidak valid          : {len(hasil.bbox_invalid)}")
    print(f"Kategori di luar daftar   : {len(hasil.kategori_diluar)}")
    print(f"Anotasi duplikat          : {len(hasil.anotasi_duplikat)}")
    print(f"Gambar korup              : {len(hasil.gambar_korup)}")


def simpan_laporan(hasil: HasilAudit) -> tuple[Path, Path]:
    """Menyimpan hasil audit sebagai JSON dan Markdown.

    Mengembalikan:
        Tuple ``(path_json, path_markdown)``.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path_json = config.REPORTS_DIR / f"audit_{hasil.split}.json"
    path_json.write_text(
        json.dumps(asdict(hasil), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    baris = [
        f"# Laporan Audit Data — split `{hasil.split}`",
        "",
        "| Pemeriksaan | Jumlah |",
        "|---|---:|",
        f"| Gambar di disk | {hasil.jumlah_gambar_disk} |",
        f"| Gambar terdaftar di JSON | {hasil.jumlah_gambar_json} |",
        f"| Anotasi | {hasil.jumlah_anotasi} |",
        f"| Gambar tak terdaftar di JSON | {len(hasil.gambar_tak_terdaftar)} |",
        f"| Entri JSON dengan file hilang | {len(hasil.gambar_hilang)} |",
        f"| Gambar tanpa anotasi | {len(hasil.gambar_tanpa_anotasi)} |",
        f"| Anotasi yatim | {len(hasil.anotasi_yatim)} |",
        f"| Bbox tidak valid | {len(hasil.bbox_invalid)} |",
        f"| `category_id` di luar daftar | {len(hasil.kategori_diluar)} |",
        f"| Anotasi duplikat | {len(hasil.anotasi_duplikat)} |",
        f"| Gambar korup | {len(hasil.gambar_korup)} |",
        "",
        "## Contoh temuan",
        "",
    ]
    for judul, nilai in [
        ("Gambar tak terdaftar", hasil.gambar_tak_terdaftar),
        ("File hilang", hasil.gambar_hilang),
        ("Bbox tidak valid", hasil.bbox_invalid),
    ]:
        baris.append(f"### {judul} ({len(nilai)})")
        baris.extend(f"- `{item}`" for item in nilai[:MAKS_CONTOH])
        if len(nilai) > MAKS_CONTOH:
            baris.append(f"- ... dan {len(nilai) - MAKS_CONTOH} lainnya (lihat JSON)")
        baris.append("")

    path_md = config.REPORTS_DIR / f"audit_{hasil.split}.md"
    path_md.write_text("\n".join(baris), encoding="utf-8")
    return path_json, path_md


def jalankan(
    split_terpilih: list[str] | None = None, cek_gambar: bool = True
) -> list[HasilAudit]:
    """Menjalankan audit untuk split terpilih dan menyimpan laporannya."""
    semua_hasil = []
    for split in split_terpilih or list(config.SPLIT_FILES):
        hasil = audit_split(split, cek_gambar=cek_gambar)
        ringkas_ke_terminal(hasil)
        path_json, path_md = simpan_laporan(hasil)
        print(f"Laporan disimpan: {path_json.name}, {path_md.name}")
        semua_hasil.append(hasil)
    return semua_hasil


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit konsistensi data MOPAD (FR-03).")
    parser.add_argument("--split", nargs="+", choices=list(config.SPLIT_FILES))
    parser.add_argument(
        "--tanpa-cek-gambar",
        action="store_true",
        help="Lewati verifikasi gambar korup (lebih cepat).",
    )
    args = parser.parse_args()
    jalankan(args.split, cek_gambar=not args.tanpa_cek_gambar)


if __name__ == "__main__":
    main()
