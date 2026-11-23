"""Crop RoI per pohon dari manifest split, resize 224x224 (FR-05, FR-06).

Membaca manifest ``outputs/splits/split_*.csv`` (dibuat ``src/split.py``), lalu
untuk setiap pohon:

1. membuka tile sumbernya dari ``dataset/raw/MOPAD/{train,val}2017/``,
2. memotong bbox + padding konteks (kolom ``pad``),
3. me-resize ke 224x224 (Lanczos),
4. menyimpan ke ``dataset/processed/{split}/{kelas}/{pohon_id}.jpg``.

Normalisasi ImageNet **tidak** dilakukan di sini: JPEG hanya menyimpan 8-bit,
normalisasi float akan hilang. Normalisasi dikerjakan transformasi di
``src/dataset.py`` saat batch dibaca, sesuai FR-07.

File asli tidak diubah (NFR-03). Proses bisa diulang: crop yang sudah ada
dilewati, jadi menjalankan ulang hanya mengerjakan yang belum jadi.

Jalankan dari root proyek:

    python -m src.preprocess
    python -m src.preprocess --ulang    # timpa semua crop yang ada
    python -m src.preprocess --cek      # verifikasi hasil tanpa crop ulang
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from src import config

# Ukuran sisi crop. Sama dengan input Swin-T (config.UKURAN_INPUT).
SISI_CROP = config.UKURAN_INPUT

# Kualitas JPEG: 92 cukup untuk data latih dan tetap hemat ruang.
KUALITAS_JPEG = 92

FOLDER_SPLIT_RAW = {"train": "train2017", "val": "val2017"}


def path_crop(split: str, kelas: str, pohon_id: str) -> Path:
    """Mengembalikan path tujuan crop untuk satu pohon."""
    return config.PROCESSED_DIR / split / kelas / f"{pohon_id}.jpg"


def baca_manifest(split: str) -> list[dict]:
    """Membaca manifest satu split.

    Mengembalikan:
        Daftar baris manifest (dict) dengan kolom dari ``src.split.KOLOM_MANIFEST``.
    """
    path = config.SPLITS_DIR / f"split_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest tidak ditemukan: {path}. Jalankan dulu: python -m src.split"
        )
    with path.open(encoding="utf-8") as berkas:
        return list(csv.DictReader(berkas))


def potong_dan_simpan(gambar: Image.Image, baris: dict, tujuan: Path) -> None:
    """Memotong bbox + padding dari tile, resize 224x224, simpan sebagai JPEG."""
    x, y, w, h, pad = (int(baris[k]) for k in ("x", "y", "w", "h", "pad"))
    kotak = (x - pad, y - pad, x + w + pad, y + h + pad)
    crop = gambar.crop(kotak).resize((SISI_CROP, SISI_CROP), Image.Resampling.LANCZOS)
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    crop.save(tujuan, format="JPEG", quality=KUALITAS_JPEG)


def proses_split(split: str, ulang: bool = False) -> Counter:
    """Membuat crop untuk satu split.

    Tile dibuka sekali lalu dipakai untuk semua pohon di tile itu, karena satu
    tile MOPAD memuat puluhan pohon.

    Mengembalikan:
        Counter berisi jumlah crop baru, crop yang dilewati, dan tile yang gagal.
    """
    baris_split = baca_manifest(split)
    # Kelompokkan per tile agar setiap file tile cukup dibuka sekali.
    per_tile: dict[str, list[dict]] = {}
    for baris in baris_split:
        per_tile.setdefault(baris["tile"], []).append(baris)

    hasil = Counter()
    for nomor, (nama_tile, daftar) in enumerate(sorted(per_tile.items()), start=1):
        belum = [b for b in daftar if ulang or not path_crop(split, b["kelas"], b["pohon_id"]).exists()]
        hasil["dilewati"] += len(daftar) - len(belum)
        if not belum:
            continue

        sumber = _cari_tile(nama_tile)
        if sumber is None:
            hasil["tile_hilang"] += len(belum)
            continue

        with Image.open(sumber) as gambar:
            gambar = gambar.convert("RGB")
            for baris in belum:
                potong_dan_simpan(gambar, baris, path_crop(split, baris["kelas"], baris["pohon_id"]))
                hasil["crop_baru"] += 1

        if nomor % 100 == 0 or nomor == len(per_tile):
            print(f"  {split}: {nomor}/{len(per_tile)} tile, {hasil['crop_baru']} crop", flush=True)

    return hasil


def _cari_tile(nama_tile: str) -> Path | None:
    """Mencari file tile di folder train2017 atau val2017."""
    for folder in FOLDER_SPLIT_RAW.values():
        path = config.DATASET_RAW / folder / nama_tile
        if path.exists():
            return path
    return None


def cek_hasil() -> None:
    """Memverifikasi setiap pohon di manifest punya crop 224x224 yang bisa dibaca.

    Melempar ``AssertionError`` bila ada crop hilang atau ukurannya salah.
    """
    total = 0
    for split in config.PROPORSI_SPLIT:
        for baris in baca_manifest(split):
            tujuan = path_crop(split, baris["kelas"], baris["pohon_id"])
            assert tujuan.exists(), f"Crop belum ada: {tujuan}"
            with Image.open(tujuan) as gambar:
                assert gambar.size == (SISI_CROP, SISI_CROP), f"Ukuran salah: {tujuan} {gambar.size}"
            total += 1
    print(f"OK: {total} crop, semua {SISI_CROP}x{SISI_CROP} dan bisa dibaca.")


def jalankan(ulang: bool = False) -> Counter:
    """Menjalankan crop untuk semua split dan mencetak ringkasannya."""
    total = Counter()
    for split in config.PROPORSI_SPLIT:
        print(f"Crop split {split} ...", flush=True)
        hasil = proses_split(split, ulang=ulang)
        print(f"  {split}: {dict(hasil)}")
        total.update(hasil)

    print(
        f"\nTotal: {total['crop_baru']} crop baru, {total['dilewati']} dilewati, "
        f"{total['tile_hilang']} gagal karena tile hilang."
    )
    print(f"Lokasi: {config.PROCESSED_DIR}")
    if total["tile_hilang"]:
        print("PERINGATAN: ada tile hilang; jalankan python -m src.split --cek untuk detail.")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop RoI + resize 224 (FR-05, FR-06).")
    parser.add_argument("--ulang", action="store_true", help="Timpa crop yang sudah ada.")
    parser.add_argument("--cek", action="store_true", help="Hanya verifikasi hasil crop.")
    args = parser.parse_args()

    if args.cek:
        cek_hasil()
    else:
        jalankan(args.ulang)


if __name__ == "__main__":
    sys.exit(main())
