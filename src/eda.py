"""Analisis data eksploratif (FR-09 s/d FR-13).

Membaca manifest split (``outputs/splits/split_*.csv``) dan menulis:

- ``outputs/figures/eda_distribusi_kelas.png`` — jumlah pohon per kelas per split,
- ``outputs/figures/eda_ukuran_bbox.png`` — sebaran lebar/tinggi bbox per kelas,
- ``outputs/figures/eda_contoh_citra.png`` — contoh crop tiap kelas,
- ``outputs/reports/eda_distribusi.csv`` dan ``eda_ringkasan.md`` — tabel angka.

Tabel ikut ditulis karena dua warna kategorikal di grafik berada di bawah rasio
kontras 3:1; angka harus tetap terbaca tanpa bergantung pada warna.

Jalankan dari root proyek:

    python -m src.eda
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # server/terminal: tanpa jendela interaktif

import matplotlib.pyplot as plt

from src import config

# --- Palet -------------------------------------------------------------
# Urutan slot kategorikal tetap (bukan diambil dari nama kelas), sudah lolos
# validasi CVD dan kontras untuk mode terang.
WARNA_SPLIT = {
    "train": "#2a78d6",
    "val": "#eb6834",
    "test": "#1baf7a",
}
WARNA_KELAS = {
    "Healthy": "#2a78d6",
    "Smallish": "#eb6834",
    "Yellowish": "#eda100",
    "Dead": "#e34948",
    "Mismanaged": "#7b52ab",
}
SURFACE = "#fcfcfb"
TEKS_UTAMA = "#0b0b0b"
TEKS_SEKUNDER = "#52514e"
GARIS = "#d8d7d2"

# Jumlah contoh crop per kelas pada gambar contoh.
CONTOH_PER_KELAS = 6


def baca_manifest() -> dict[str, list[dict]]:
    """Membaca ketiga manifest split sebagai ``{split: [baris, ...]}``."""
    hasil = {}
    for split in config.PROPORSI_SPLIT:
        path = config.SPLITS_DIR / f"split_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Manifest belum ada: {path}. Jalankan python -m src.split.")
        with path.open(encoding="utf-8") as berkas:
            hasil[split] = list(csv.DictReader(berkas))
    return hasil


def hitung_distribusi(manifest: dict[str, list[dict]]) -> dict[str, Counter]:
    """Menghitung jumlah pohon per kelas untuk tiap split."""
    return {
        split: Counter(baris["kelas"] for baris in daftar)
        for split, daftar in manifest.items()
    }


def hitung_imbalance(distribusi: dict[str, Counter]) -> dict[str, dict]:
    """Menghitung rasio kelas terbanyak : tersedikit per split (FR-10)."""
    hasil = {}
    for split, jumlah in distribusi.items():
        nilai = [n for n in jumlah.values() if n > 0]
        terbesar = max(nilai) if nilai else 0
        terkecil = min(nilai) if nilai else 0
        hasil[split] = {
            "kelas_terbanyak": max(jumlah, key=jumlah.get) if jumlah else "-",
            "kelas_tersedikit": min(jumlah, key=jumlah.get) if jumlah else "-",
            "rasio": round(terbesar / terkecil, 1) if terkecil else 0.0,
        }
    return hasil


def siapkan_kanvas(lebar: float, tinggi: float):
    """Membuat figure dengan gaya dasar yang konsisten (aksis redup, tanpa bingkai atas/kanan)."""
    fig, ax = plt.subplots(figsize=(lebar, tinggi), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    for sisi in ("left", "bottom"):
        ax.spines[sisi].set_color(GARIS)
    ax.tick_params(colors=TEKS_SEKUNDER, labelsize=9)
    ax.grid(axis="y", color=GARIS, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def gambar_distribusi_kelas(distribusi: dict[str, Counter], kelas: list[str]) -> Path:
    """Bar chart jumlah pohon per kelas per split, skala log karena imbalance ekstrem.

    Skala log dipakai karena rentangnya 6..2925; pada skala linear kelas kecil
    tidak terlihat sama sekali. Karena panjang batang pada skala log tidak bisa
    dibaca sebagai nilai, setiap batang diberi label angka langsung.
    """
    split_list = list(distribusi)
    lebar_bar = 0.8 / len(split_list)
    posisi = list(range(len(kelas)))

    fig, ax = siapkan_kanvas(8.6, 4.4)
    for i, split in enumerate(split_list):
        nilai = [distribusi[split].get(k, 0) for k in kelas]
        geser = [p - 0.4 + lebar_bar * (i + 0.5) for p in posisi]
        # Batang nol tidak digambar: sliver di dasar sumbu akan terbaca
        # sebagai "ada sedikit data", padahal tidak ada sama sekali.
        tinggi = [v if v > 0 else 0 for v in nilai]
        batang = ax.bar(
            geser,
            tinggi,
            width=lebar_bar * 0.92,
            color=WARNA_SPLIT[split],
            label=split,
            linewidth=0,
        )
        for rect, v in zip(batang, nilai):
            if v <= 0:
                continue
            ax.annotate(
                f"{v}",
                (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7,
                color=TEKS_SEKUNDER,
            )

    kelas_kosong = [k for k in kelas if sum(distribusi[s].get(k, 0) for s in split_list) == 0]
    for k in kelas_kosong:
        ax.annotate(
            "tidak ada\ndi data",
            (posisi[kelas.index(k)], 1.1),
            ha="center",
            va="bottom",
            fontsize=7,
            color=TEKS_SEKUNDER,
            style="italic",
        )

    ax.set_yscale("log")
    ax.set_ylim(1, 6000)
    # Tick ditulis sebagai angka biasa (bukan 10^n) agar mudah dibaca di laporan.
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.set_xticks(posisi)
    ax.set_xticklabels(kelas, color=TEKS_UTAMA, fontsize=10)
    ax.set_ylabel("Jumlah pohon (skala log)", color=TEKS_SEKUNDER, fontsize=9)
    ax.set_title(
        "Distribusi pohon per kelas per split",
        color=TEKS_UTAMA,
        fontsize=12,
        loc="left",
        pad=12,
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=TEKS_SEKUNDER, ncol=3, loc="upper right")
    if kelas_kosong:
        fig.text(
            0.01,
            0.01,
            f"Catatan: {', '.join(kelas_kosong)} tidak punya anotasi di rilis MOPAD yang dipakai.",
            fontsize=7.5,
            color=TEKS_SEKUNDER,
            ha="left",
        )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    path = config.FIGURES_DIR / "eda_distribusi_kelas.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def gambar_ukuran_bbox(manifest: dict[str, list[dict]], kelas: list[str]) -> Path:
    """Boxplot lebar dan tinggi bbox per kelas (data train, FR-12)."""
    per_kelas_lebar: dict[str, list[int]] = defaultdict(list)
    per_kelas_tinggi: dict[str, list[int]] = defaultdict(list)
    for baris in manifest["train"]:
        per_kelas_lebar[baris["kelas"]].append(int(baris["w"]))
        per_kelas_tinggi[baris["kelas"]].append(int(baris["h"]))

    kelas_ada = [k for k in kelas if per_kelas_lebar.get(k)]

    fig, (ax_kiri, ax_kanan) = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, data, judul in (
        (ax_kiri, per_kelas_lebar, "Lebar bbox"),
        (ax_kanan, per_kelas_tinggi, "Tinggi bbox"),
    ):
        ax.set_facecolor(SURFACE)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
        for sisi in ("left", "bottom"):
            ax.spines[sisi].set_color(GARIS)
        ax.tick_params(colors=TEKS_SEKUNDER, labelsize=9)
        ax.grid(axis="y", color=GARIS, linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)

        kotak = ax.boxplot(
            [data[k] for k in kelas_ada],
            tick_labels=[f"{k}\n(n={len(data[k])})" for k in kelas_ada],
            widths=0.55,
            patch_artist=True,
            showfliers=True,
            medianprops={"color": TEKS_UTAMA, "linewidth": 1.4},
            flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": GARIS, "markeredgewidth": 0},
            whiskerprops={"color": TEKS_SEKUNDER, "linewidth": 0.9},
            capprops={"color": TEKS_SEKUNDER, "linewidth": 0.9},
        )
        for patch, k in zip(kotak["boxes"], kelas_ada):
            patch.set_facecolor(WARNA_KELAS[k])
            patch.set_alpha(0.85)
            patch.set_edgecolor(SURFACE)
            patch.set_linewidth(1.2)
        ax.set_title(judul, color=TEKS_UTAMA, fontsize=11, loc="left")
        ax.set_ylabel("Piksel", color=TEKS_SEKUNDER, fontsize=9)
        ax.tick_params(axis="x", labelcolor=TEKS_UTAMA, labelsize=9)
        ax.margins(y=0.08)

    fig.suptitle(
        "Sebaran ukuran bbox per kelas (data train)",
        color=TEKS_UTAMA,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(pad=1.5)

    path = config.FIGURES_DIR / "eda_ukuran_bbox.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def gambar_contoh_citra(manifest: dict[str, list[dict]], kelas: list[str]) -> Path:
    """Grid contoh crop per kelas (FR-11)."""
    from PIL import Image

    kelas_ada = [k for k in kelas if any(b["kelas"] == k for b in manifest["train"])]
    baris, kolom = len(kelas_ada), CONTOH_PER_KELAS
    fig, axes = plt.subplots(baris, kolom, figsize=(kolom * 1.5, baris * 1.65), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    for i, k in enumerate(kelas_ada):
        contoh = [b for b in manifest["train"] if b["kelas"] == k][:kolom]
        for j in range(kolom):
            ax = axes[i][j]
            ax.set_facecolor(SURFACE)
            ax.set_xticks([])
            ax.set_yticks([])
            for sisi in ax.spines.values():
                sisi.set_visible(False)
            if j < len(contoh):
                path_crop = config.PROCESSED_DIR / "train" / k / f"{contoh[j]['pohon_id']}.jpg"
                if path_crop.exists():
                    with Image.open(path_crop) as gambar:
                        ax.imshow(gambar)
        # Nama kelas di kiri baris, bukan sebagai tick, supaya tidak bertabrakan
        # dengan label sumbu gambar.
        axes[i][0].set_ylabel(k, color=TEKS_UTAMA, fontsize=10, labelpad=8)

    fig.suptitle(
        "Contoh crop RoI per kelas (data train)",
        color=TEKS_UTAMA,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()

    path = config.FIGURES_DIR / "eda_contoh_citra.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def simpan_tabel(
    distribusi: dict[str, Counter], imbalance: dict[str, dict], kelas: list[str], manifest: dict[str, list[dict]]
) -> tuple[Path, Path]:
    """Menyimpan tabel distribusi sebagai CSV dan ringkasan Markdown."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    path_csv = config.REPORTS_DIR / "eda_distribusi.csv"
    with path_csv.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.writer(berkas)
        penulis.writerow(["split", *kelas, "total"])
        for split, jumlah in distribusi.items():
            penulis.writerow([split, *(jumlah.get(k, 0) for k in kelas), sum(jumlah.values())])

    statistik = []
    for k in kelas:
        lebar = [int(b["w"]) for b in manifest["train"] if b["kelas"] == k]
        tinggi = [int(b["h"]) for b in manifest["train"] if b["kelas"] == k]
        if not lebar:
            continue
        statistik.append(
            (
                k,
                len(lebar),
                min(lebar),
                round(sum(lebar) / len(lebar), 1),
                max(lebar),
                min(tinggi),
                round(sum(tinggi) / len(tinggi), 1),
                max(tinggi),
            )
        )

    baris = [
        "# Ringkasan EDA",
        "",
        "## Distribusi kelas per split (FR-09)",
        "",
        "| Split | " + " | ".join(kelas) + " | Total |",
        "|---|" + "---:|" * (len(kelas) + 1),
    ]
    for split, jumlah in distribusi.items():
        sel = " | ".join(str(jumlah.get(k, 0)) for k in kelas)
        baris.append(f"| {split} | {sel} | {sum(jumlah.values())} |")

    baris += ["", "## Rasio imbalance (FR-10)", ""]
    baris += ["| Split | Terbanyak | Tersedikit | Rasio |", "|---|---|---|---:|"]
    for split, info in imbalance.items():
        baris.append(
            f"| {split} | {info['kelas_terbanyak']} | {info['kelas_tersedikit']} | {info['rasio']}:1 |"
        )

    baris += [
        "",
        "## Ukuran bbox per kelas, data train (FR-12)",
        "",
        "| Kelas | n | Lebar min | Lebar rata-rata | Lebar maks | Tinggi min | Tinggi rata-rata | Tinggi maks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in statistik:
        baris.append("| " + " | ".join(str(v) for v in r) + " |")

    baris += [
        "",
        "## Dampak ketidakseimbangan (FR-13)",
        "",
        "- Akurasi mentah akan didominasi kelas `Healthy` (~82% data latih);",
        "  akurasi tinggi tidak berarti model mengenali kelas lain.",
        "- Metrik utama: **F1 makro** dan F1 per kelas, bukan akurasi.",
        "- `Dead` hanya belasan pohon; hasil per kelasnya dilaporkan dengan",
        "  jumlah sampel dan diperlakukan sebagai keterbatasan, bukan klaim kuat.",
        "- Augmentasi (flip, rotasi, color jitter) dan class weight / weighted",
        "  sampler diuji sebagai pembanding (FR-17, FR-18).",
        "- Ukuran bbox sempit (median ~100 px) berarti crop di-upscale ke 224 px;",
        "  detail tajuk bisa hilang. Ukuran bbox dilaporkan bersama hasil evaluasi.",
    ]

    path_md = config.REPORTS_DIR / "eda_ringkasan.md"
    path_md.write_text("\n".join(baris), encoding="utf-8")
    return path_csv, path_md


def jalankan() -> None:
    """Menjalankan EDA lengkap dan mencetak ringkasannya."""
    manifest = baca_manifest()
    distribusi = hitung_distribusi(manifest)
    imbalance = hitung_imbalance(distribusi)
    kelas = list(config.NAMA_KELAS)

    path_distribusi = gambar_distribusi_kelas(distribusi, kelas)
    path_bbox = gambar_ukuran_bbox(manifest, kelas)
    path_contoh = gambar_contoh_citra(manifest, kelas)
    path_csv, path_md = simpan_tabel(distribusi, imbalance, kelas, manifest)

    print("Distribusi kelas per split:")
    for split, jumlah in distribusi.items():
        print(f"  {split:<5} {sum(jumlah.values()):>5}  {dict(sorted(jumlah.items()))}")
    print("\nRasio imbalance (terbanyak : tersedikit):")
    for split, info in imbalance.items():
        print(f"  {split:<5} {info['rasio']}:1  ({info['kelas_terbanyak']} vs {info['kelas_tersedikit']})")
    print("\nFile:")
    for path in (path_distribusi, path_bbox, path_contoh, path_csv, path_md):
        print(f"  {path.relative_to(config.ROOT)}")

    # Pemeriksaan ringan: angka tabel harus sama dengan isi manifest.
    total_manifest = sum(len(daftar) for daftar in manifest.values())
    total_tabel = sum(sum(jumlah.values()) for jumlah in distribusi.values())
    assert total_manifest == total_tabel, "Jumlah di tabel tidak cocok dengan manifest."
    for path in (path_distribusi, path_bbox, path_contoh):
        assert path.exists() and path.stat().st_size > 0, f"Gambar gagal dibuat: {path}"


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA distribusi kelas dan ukuran bbox (FR-09..FR-13).")
    parser.parse_args()
    jalankan()


if __name__ == "__main__":
    main()
