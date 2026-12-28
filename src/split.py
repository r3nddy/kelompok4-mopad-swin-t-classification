"""Split train/val/test per pohon (FR-08, NFR-02).

MOPAD bukan kumpulan gambar independen. Setiap ortomosaik dipotong menjadi tile
1024x1024 yang saling bergeser 1-4 piksel, jadi satu pohon muncul di puluhan
tile. Bukti pada data ini: 99,4% pohon di val resmi MOPAD juga muncul di train,
sehingga val resmi tidak bisa dipakai sebagai test.

Modul ini karena itu membentuk split ulang dari **pohon unik**:

1. Anotasi train + val MOPAD digabung, satu pohon = satu kunci
   (ortomosaik + pusat bbox dibulatkan 8 piksel).
2. Setiap pohon diberi satu tile sumber: tile yang bbox-nya paling jauh dari
   tepi, supaya crop mendapat konteks maksimum.
3. Pohon dibagi ke train/val/test, stratifikasi per kelas, seed tetap.

Batas jujur: jarak antar-pohon ~110 px sedangkan crop 224 px, jadi crop dua
pohon **berbeda** selalu berbagi sebagian piksel. Itu sifat dataset, bukan
kebocoran split. Yang dijamin modul ini: satu pohon tidak pernah masuk dua
split, sehingga tidak ada citra (atau nyaris identik) yang dipakai dua kali.

Jalankan dari root proyek:

    python -m src.split
    python -m src.split --cek      # verifikasi manifest yang sudah ditulis
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src import config

# Nama tile: {mosaik_x}_{mosaik_y}_{offset_x}_{offset_y}.jpg
POLA_NAMA_TILE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)\.jpg$")

# Ukuran tile MOPAD, dipakai untuk menghitung margin bbox ke tepi.
SISI_TILE = 1024

# Pusat bbox dibulatkan ke kelipatan ini sebelum dipakai sebagai identitas
# pohon. Anotasi dari tile berbeda memberi koordinat yang sama persis;
# pembulatan hanya jaring pengaman terhadap selisih float.
GRID_IDENTITAS_PX = 8

# Kelas dengan pohon kurang dari ini tidak mungkin muncul di val dan test.
MIN_POHON_PER_KELAS = 3

KOLOM_MANIFEST = [
    "pohon_id",
    "kelas",
    "split",
    "mosaik",
    "tile",
    "x",
    "y",
    "w",
    "h",
    "pad",
    "margin",
]


@dataclass(frozen=True)
class Pohon:
    """Satu pohon unik beserta tile sumber dan kotak bbox lokalnya."""

    pohon_id: str
    kelas: str
    mosaik: str  # "44000_4000" dan sejenisnya
    tile: str  # nama file tile sumber
    x: int  # bbox lokal di dalam tile
    y: int
    w: int
    h: int
    pad: int  # konteks di luar bbox yang masih muat di tile
    margin: int  # jarak bbox ke tepi tile terdekat


def _baca_coco(path_json: Path) -> dict:
    """Membaca anotasi COCO dengan pesan galat yang jelas bila file tidak ada."""
    if not path_json.exists():
        raise FileNotFoundError(
            f"Anotasi tidak ditemukan: {path_json}. Unduh MOPAD ke dataset/raw/MOPAD/."
        )
    return json.loads(path_json.read_text(encoding="utf-8"))


def muat_pohon() -> list[Pohon]:
    """Menggabungkan anotasi train + val menjadi daftar pohon unik.

    Anotasi pada tile yang filenya tidak ada di disk dilewati (2196 tile train
    tidak ikut terunduh). Pemetaan kategori (termasuk ``Grass`` -> ``Mismanaged``)
    mengikuti ``config.KATEGORI_DIPAKAI`` dan ``config.KATEGORI_DIBUANG``.

    Mengembalikan:
        Daftar ``Pohon`` unik, urut menurut ``pohon_id``.
    """
    terbaik: dict[tuple, Pohon] = {}
    kelas_terlihat: dict[tuple, str] = {}

    for split in config.SPLIT_FILES:
        coco = _baca_coco(config.ANNOTATIONS_DIR / config.SPLIT_FILES[split])
        nama_kategori = {kat["id"]: kat["name"] for kat in coco["categories"]}
        nama_file = {img["id"]: Path(img["file_name"]).name for img in coco["images"]}
        ada_di_disk = {p.name for p in (config.DATASET_RAW / f"{split}2017").glob("*.jpg")}

        for anotasi in coco["annotations"]:
            nama_asli = nama_kategori[anotasi["category_id"]]
            if nama_asli in config.KATEGORI_DIBUANG:
                continue
            kelas = config.KATEGORI_DIPAKAI[nama_asli]

            nama_tile = nama_file[anotasi["image_id"]]
            if nama_tile not in ada_di_disk:
                continue

            mosaik_x, mosaik_y, offset_x, offset_y = map(
                int, POLA_NAMA_TILE.match(nama_tile).groups()
            )
            bx, by, bw, bh = anotasi["bbox"]
            x, y, w, h = round(bx), round(by), round(bw), round(bh)
            margin = min(x, y, SISI_TILE - (x + w), SISI_TILE - (y + h))

            kunci = (
                mosaik_x,
                mosaik_y,
                round((x + offset_x + w / 2) / GRID_IDENTITAS_PX),
                round((y + offset_y + h / 2) / GRID_IDENTITAS_PX),
            )
            sebelumnya = kelas_terlihat.get(kunci)
            if sebelumnya is not None and sebelumnya != kelas:
                raise ValueError(
                    f"Label bentrok untuk pohon {kunci}: {sebelumnya} vs {kelas}. "
                    "Periksa anotasi sebelum melanjutkan."
                )
            kelas_terlihat[kunci] = kelas

            lama = terbaik.get(kunci)
            if lama is not None and margin <= lama.margin:
                continue  # tile ini memberi konteks lebih sedikit

            terbaik[kunci] = Pohon(
                pohon_id=f"m{mosaik_x}_{mosaik_y}_x{kunci[2]}_y{kunci[3]}",
                kelas=kelas,
                mosaik=f"{mosaik_x}_{mosaik_y}",
                tile=nama_tile,
                x=x,
                y=y,
                w=w,
                h=h,
                pad=min(config.PADDING_KONTEKS_PX, max(0, margin)),
                margin=margin,
            )

    return sorted(terbaik.values(), key=lambda p: p.pohon_id)


def bagi_per_kelas(pohon: list[Pohon], seed: int) -> dict[str, str]:
    """Membagi pohon ke split secara stratifikasi kelas.

    Kelas langka diproses lebih dulu dan dijamin mendapat pohon di val dan test
    bila jumlahnya cukup, karena F1 makro per kelas butuh contoh di tiap split.

    Mengembalikan:
        Peta ``pohon_id`` -> nama split.
    """
    rng = random.Random(seed)
    per_kelas: dict[str, list[Pohon]] = defaultdict(list)
    for p in pohon:
        per_kelas[p.kelas].append(p)

    nama_split = list(config.PROPORSI_SPLIT)
    hasil: dict[str, str] = {}

    for kelas in sorted(per_kelas, key=lambda k: len(per_kelas[k])):
        anggota = per_kelas[kelas][:]
        rng.shuffle(anggota)
        jumlah = len(anggota)

        jatah = {split: 0 for split in nama_split}
        if jumlah >= MIN_POHON_PER_KELAS:
            jatah["val"] = max(1, round(jumlah * config.PROPORSI_SPLIT["val"]))
            jatah["test"] = max(1, round(jumlah * config.PROPORSI_SPLIT["test"]))
        jatah["train"] = jumlah - jatah["val"] - jatah["test"]

        mulai = 0
        for split in nama_split:
            for p in anggota[mulai : mulai + jatah[split]]:
                hasil[p.pohon_id] = split
            mulai += jatah[split]

    return hasil


def tulis_manifest(pohon: list[Pohon], pembagian: dict[str, str]) -> list[Path]:
    """Menulis satu CSV per split ke ``outputs/splits/``."""
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in config.PROPORSI_SPLIT:
        anggota = [p for p in pohon if pembagian[p.pohon_id] == split]
        path = config.SPLITS_DIR / f"split_{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as berkas:
            penulis = csv.DictWriter(berkas, fieldnames=KOLOM_MANIFEST)
            penulis.writeheader()
            for p in anggota:
                penulis.writerow(
                    {
                        "pohon_id": p.pohon_id,
                        "kelas": p.kelas,
                        "split": split,
                        "mosaik": p.mosaik,
                        "tile": p.tile,
                        "x": p.x,
                        "y": p.y,
                        "w": p.w,
                        "h": p.h,
                        "pad": p.pad,
                        "margin": p.margin,
                    }
                )
        paths.append(path)
    return paths


def ringkasan(pohon: list[Pohon], pembagian: dict[str, str], seed: int) -> dict:
    """Menghitung distribusi kelas per split dan rasio imbalance."""
    hitung = {split: Counter() for split in config.PROPORSI_SPLIT}
    for p in pohon:
        hitung[pembagian[p.pohon_id]][p.kelas] += 1

    rasio = {}
    for split, jumlah in hitung.items():
        nilai = [n for n in jumlah.values() if n > 0]
        rasio[split] = round(max(nilai) / min(nilai), 1) if nilai else 0.0

    return {
        "jumlah_pohon": len(pohon),
        "per_split": {split: dict(sorted(c.items())) for split, c in hitung.items()},
        "total_per_split": {split: sum(c.values()) for split, c in hitung.items()},
        "rasio_imbalance": rasio,
        "kelas": sorted({p.kelas for p in pohon}),
        "seed": seed,
    }


def simpan_ringkasan(data: dict) -> tuple[Path, Path]:
    """Menyimpan ringkasan split sebagai JSON dan Markdown."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path_json = config.REPORTS_DIR / "split_ringkasan.json"
    path_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    kelas = data["kelas"]
    baris = [
        "# Ringkasan Split per Pohon",
        "",
        f"Total pohon unik: **{data['jumlah_pohon']}**, seed `{data['seed']}`.",
        "",
        "| Split | " + " | ".join(kelas) + " | Total | Rasio imbalance |",
        "|---|" + "---:|" * (len(kelas) + 2),
    ]
    for split in config.PROPORSI_SPLIT:
        isi = data["per_split"][split]
        sel = " | ".join(str(isi.get(k, 0)) for k in kelas)
        baris.append(
            f"| {split} | {sel} | {data['total_per_split'][split]} | {data['rasio_imbalance'][split]} |"
        )

    baris += [
        "",
        "## Catatan metodologi",
        "",
        "- Unit split adalah **pohon unik**, bukan tile. Val resmi MOPAD tidak",
        "  dipakai apa adanya: 99,4% pohonnya juga muncul di train, jadi val dan",
        "  test dibentuk ulang dari gabungan anotasi train + val.",
        "- Satu pohon tidak pernah masuk dua split, sehingga tidak ada citra yang",
        "  sama (atau nyaris sama) di train dan test.",
        "- Pohon tetangga berjarak ~110 px sedangkan crop 224 px, jadi crop dua",
        "  pohon berbeda selalu berbagi sebagian piksel (median ~21% luas crop).",
        "  Ini sifat dataset; menghapusnya berarti membuang sebagian besar data.",
        "- Kelas `Dead` hanya belasan pohon; F1 per kelasnya harus dibaca bersama",
        "  jumlah sampel dan dilaporkan sebagai keterbatasan.",
    ]
    path_md = config.REPORTS_DIR / "split_ringkasan.md"
    path_md.write_text("\n".join(baris), encoding="utf-8")
    return path_json, path_md


def cek_manifest() -> None:
    """Memverifikasi manifest yang sudah ditulis.

    Memeriksa: tidak ada pohon di dua split, semua tile ada di disk, dan crop
    (bbox + padding) berada di dalam tile. Melempar ``AssertionError`` bila ada
    pelanggaran.
    """
    pohon_per_split: dict[str, set[str]] = {}
    total = 0

    for split in config.PROPORSI_SPLIT:
        path = config.SPLITS_DIR / f"split_{split}.csv"
        assert path.exists(), f"Manifest belum ada: {path}. Jalankan python -m src.split."
        with path.open(encoding="utf-8") as berkas:
            baris = list(csv.DictReader(berkas))
        pohon_per_split[split] = {r["pohon_id"] for r in baris}
        total += len(baris)

        for r in baris:
            x, y, w, h, pad = (int(r[k]) for k in ("x", "y", "w", "h", "pad"))
            assert w > 0 and h > 0, f"Bbox tidak valid: {r['pohon_id']}"
            assert x - pad >= 0 and y - pad >= 0, f"Crop keluar tile: {r['pohon_id']}"
            assert (
                x + w + pad <= SISI_TILE and y + h + pad <= SISI_TILE
            ), f"Crop keluar tile: {r['pohon_id']}"
            assert any(
                (config.DATASET_RAW / f"{s}2017" / r["tile"]).exists()
                for s in config.SPLIT_FILES
            ), f"Tile hilang: {r['tile']}"

    for split_a in pohon_per_split:
        for split_b in pohon_per_split:
            if split_a < split_b:
                irisan = pohon_per_split[split_a] & pohon_per_split[split_b]
                assert not irisan, f"{len(irisan)} pohon bocor antara {split_a} dan {split_b}"

    print(f"OK: {total} pohon, tidak ada pohon lintas split, semua tile ada.")


def jalankan(seed: int | None = None) -> dict:
    """Menjalankan seluruh proses split lalu menyimpan manifest dan ringkasan."""
    seed = config.SEED if seed is None else seed

    pohon = muat_pohon()
    pembagian = bagi_per_kelas(pohon, seed)
    paths = tulis_manifest(pohon, pembagian)
    data = ringkasan(pohon, pembagian, seed)
    path_json, path_md = simpan_ringkasan(data)

    print(f"Pohon unik: {data['jumlah_pohon']}")
    for split in config.PROPORSI_SPLIT:
        print(f"  {split:<5} {data['total_per_split'][split]:>5}  {data['per_split'][split]}")
    print(f"Manifest : {', '.join(p.name for p in paths)}")
    print(f"Ringkasan: {path_json.name}, {path_md.name}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Split per pohon anti-leakage (FR-08).")
    parser.add_argument("--seed", type=int, default=None, help="Ganti seed (default dari config).")
    parser.add_argument("--cek", action="store_true", help="Hanya verifikasi manifest yang ada.")
    args = parser.parse_args()

    if args.cek:
        cek_manifest()
    else:
        jalankan(args.seed)


if __name__ == "__main__":
    main()
