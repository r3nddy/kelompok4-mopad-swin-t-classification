"""Evaluasi model pada test set: metrik, confusion matrix, laporan per kelas (FR-22 s/d FR-25).

Modul ini tidak melakukan tuning apa pun: konfigurasi dipilih lewat validation
set (FR-19). Catatan protokol yang harus dibaca bersama hasil: test set dipakai
untuk angka final satu kali, tetapi commit 4 run pembanding (`eval_test_r1..r4`)
dan R5 tanpa TTA juga dijalankan di test atas permintaan tim. Akibatnya test
tidak sepenuhnya netral; keputusan model tetap diambil dari validation set.

Luaran per checkpoint:

- ``outputs/reports/eval_{nama}.json`` — semua metrik, bisa dibaca mesin,
- ``outputs/reports/eval_{nama}.md`` — tabel untuk laporan,
- ``outputs/figures/eval_cm_{nama}.png`` — confusion matrix (jumlah dan persen),
- ``outputs/figures/eval_curve_{nama}.png`` — kurva loss dan akurasi dari hist CSV.

Contoh:

    python -m src.evaluate --ckpt outputs/models/all_lr0.0001.pt
    python -m src.evaluate --ckpt outputs/models/all_lr0.0001.pt --nama final
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn

from src import config
from src.dataset import buat_dataloader
from src.inference import prediksi_tta
from src.model import buat_model

SURFACE = "#fcfcfb"
TEKS_UTAMA = "#0b0b0b"
TEKS_SEKUNDER = "#52514e"
GARIS = "#d8d7d2"
# Warna sekuensial satu hue untuk confusion matrix: terang -> gelap.
RAMP_SEKUENSIAL = "Blues"


def muat_checkpoint(path: Path) -> dict:
    """Membaca checkpoint hasil ``src/train.py``."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}. Jalankan python -m src.train dulu.")
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.inference_mode()
def prediksi(model: nn.Module, loader, device: torch.device, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Menjalankan model pada loader dan mengembalikan (label_asli, label_prediksi).

    ``tta=True`` memakai rata-rata flip horizontal seperti API; praprosesnya
    sama, lihat ``src.inference``.
    """
    model.eval()
    semua_label: list[int] = []
    semua_pred: list[int] = []

    for gambar, label in loader:
        gambar = gambar.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            peluang = prediksi_tta(model, gambar, tta=tta)
        semua_pred.extend(peluang.argmax(dim=1).cpu().tolist())
        semua_label.extend(label.tolist())

    return np.array(semua_label), np.array(semua_pred)


def hitung_metrik(y_asli: np.ndarray, y_pred: np.ndarray) -> dict:
    """Menghitung seluruh metrik laporan (FR-23).

    Macro dan weighted dihitung dengan ``labels=range(JUMLAH_KELAS)`` supaya kelas
    yang tidak muncul di prediksi tetap dihitung 0, bukan dilewati.
    """
    label_semua = list(range(config.JUMLAH_KELAS))
    return {
        "jumlah_sampel": int(len(y_asli)),
        "akurasi": round(float(accuracy_score(y_asli, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_asli, y_pred, average="macro", labels=label_semua, zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_asli, y_pred, average="macro", labels=label_semua, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_asli, y_pred, average="macro", labels=label_semua, zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_asli, y_pred, average="weighted", labels=label_semua, zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_asli, y_pred, average="weighted", labels=label_semua, zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_asli, y_pred, average="weighted", labels=label_semua, zero_division=0)), 4),
    }


def laporan_per_kelas(y_asli: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """Laporan precision/recall/F1/support per kelas, termasuk jumlah sampel asli."""
    laporan = classification_report(
        y_asli,
        y_pred,
        labels=list(range(config.JUMLAH_KELAS)),
        target_names=config.NAMA_KELAS,
        output_dict=True,
        zero_division=0,
    )
    support = Counter(y_asli.tolist())
    baris = []
    for indeks, nama in enumerate(config.NAMA_KELAS):
        d = laporan[nama]
        baris.append(
            {
                "kelas": nama,
                "precision": round(float(d["precision"]), 4),
                "recall": round(float(d["recall"]), 4),
                "f1": round(float(d["f1-score"]), 4),
                "n_test": int(support.get(indeks, 0)),
            }
        )
    return baris


def gambar_confusion(
    y_asli: np.ndarray, y_pred: np.ndarray, nama: str, split: str = "test"
) -> Path:
    """Menyimpan confusion matrix dalam dua panel: jumlah dan persen per baris."""
    cm = confusion_matrix(y_asli, y_pred, labels=list(range(config.JUMLAH_KELAS)))
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_persen = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True)) * 100

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    for ax, data, judul, fmt in (
        (axes[0], cm, "Jumlah sampel", "{d}"),
        (axes[1], cm_persen, "Persen per baris (recall)", "{:.1f}"),
    ):
        ax.set_facecolor(SURFACE)
        # annot=True menaruh angka di setiap sel: ini pengecualian aturan
        # "jangan labeli semua titik", karena matriks kecil dan angka adalah
        # isi utamanya.
        ax.imshow(data, cmap=RAMP_SEKUENSIAL, vmin=0, vmax=data.max() if data.max() else 1)
        ax.set_xticks(range(config.JUMLAH_KELAS))
        ax.set_yticks(range(config.JUMLAH_KELAS))
        ax.set_xticklabels(config.NAMA_KELAS, rotation=20, ha="right", color=TEKS_UTAMA, fontsize=9)
        ax.set_yticklabels(config.NAMA_KELAS, color=TEKS_UTAMA, fontsize=9)
        ax.set_xlabel("Prediksi", color=TEKS_SEKUNDER, fontsize=9)
        ax.set_ylabel("Aktual", color=TEKS_SEKUNDER, fontsize=9)
        ax.set_title(judul, color=TEKS_UTAMA, fontsize=10, loc="left")
        for sisi in ax.spines.values():
            sisi.set_color(GARIS)

        ambang = data.max() / 2 if data.max() else 0
        for i in range(config.JUMLAH_KELAS):
            for j in range(config.JUMLAH_KELAS):
                nilai = data[i, j]
                teks = fmt.format(d=nilai) if fmt != "{:.1f}" else fmt.format(nilai)
                ax.text(
                    j,
                    i,
                    teks,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if nilai > ambang else TEKS_UTAMA,
                )

    fig.suptitle(
        f"Confusion matrix — {split} set ({nama})", color=TEKS_UTAMA, fontsize=12, x=0.01, ha="left"
    )
    fig.tight_layout()
    path = config.FIGURES_DIR / f"eval_cm_{nama}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def gambar_kurva(nama: str) -> Path | None:
    """Menggambar kurva loss dan akurasi/F1 validasi dari ``hist_{nama}.csv``."""
    path_csv = config.REPORTS_DIR / f"hist_{nama}.csv"
    if not path_csv.exists():
        return None

    with path_csv.open(encoding="utf-8") as berkas:
        baris = list(csv.DictReader(berkas))
    epoch = [int(r["epoch"]) for r in baris]
    loss_train = [float(r["loss_train"]) for r in baris]
    loss_val = [float(r["loss_val"]) for r in baris]
    acc_val = [float(r["acc_val"]) for r in baris]
    f1_val = [float(r["f1_macro_val"]) for r in baris]

    fig, (ax_kiri, ax_kanan) = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    for ax in (ax_kiri, ax_kanan):
        ax.set_facecolor(SURFACE)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
        for sisi in ("left", "bottom"):
            ax.spines[sisi].set_color(GARIS)
        ax.tick_params(colors=TEKS_SEKUNDER, labelsize=9)
        ax.grid(color=GARIS, linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch", color=TEKS_SEKUNDER, fontsize=9)
        # Batasi sumbu x ke rentang epoch nyata. Tanpa ini matplotlib memilih
        # batas pecahan (0,8–2,2) dan tick terakhir terpotong tepi kanvas.
        ax.set_xlim(max(0.5, min(epoch) - 0.5), max(epoch) + 0.5)
        ax.set_xticks(epoch)

    # Dua panel, bukan satu panel dua sumbu y: loss dan metrik berbeda skala.
    ax_kiri.plot(epoch, loss_train, color="#2a78d6", linewidth=2, label="train")
    ax_kiri.plot(epoch, loss_val, color="#eb6834", linewidth=2, label="val")
    ax_kiri.set_title("Loss", color=TEKS_UTAMA, fontsize=11, loc="left")
    ax_kiri.legend(frameon=False, fontsize=9, labelcolor=TEKS_SEKUNDER)

    ax_kanan.plot(epoch, acc_val, color="#2a78d6", linewidth=2, label="akurasi val")
    ax_kanan.plot(epoch, f1_val, color="#1baf7a", linewidth=2, label="F1 macro val")
    ax_kanan.set_title("Metrik validasi", color=TEKS_UTAMA, fontsize=11, loc="left")
    ax_kanan.set_ylim(0, 1.02)
    ax_kanan.legend(frameon=False, fontsize=9, labelcolor=TEKS_SEKUNDER)

    fig.suptitle(f"Riwayat pelatihan — {nama}", color=TEKS_UTAMA, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    path = config.FIGURES_DIR / f"eval_curve_{nama}.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def simpan_laporan(nama: str, metrik: dict, per_kelas: list[dict], ckpt_info: dict) -> tuple[Path, Path]:
    """Menyimpan hasil evaluasi sebagai JSON dan Markdown."""
    data = {"nama": nama, "checkpoint": ckpt_info, "metrik": metrik, "per_kelas": per_kelas}
    path_json = config.REPORTS_DIR / f"eval_{nama}.json"
    path_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    split = ckpt_info.get("split", "test")
    judul_split = "Test" if split == "test" else "Validasi"
    baris = [
        f"# Evaluasi {judul_split} Set — {nama}",
        "",
        f"Checkpoint: `{ckpt_info['path']}`  ",
        f"Skema unfreeze: `{ckpt_info['skema']}` · epoch terbaik: {ckpt_info['epoch']} "
        f"(val F1 macro {ckpt_info['f1_macro_val']:.4f})  ",
        f"Split: `{split}`  ",
        f"TTA: {'flip horizontal (rata-rata 2 pandangan)' if ckpt_info.get('tta') else 'tidak dipakai'}",
        "",
        "## Metrik keseluruhan (FR-23)",
        "",
        "| Metrik | Nilai |",
        "|---|---:|",
        f"| Akurasi | {metrik['akurasi']:.4f} |",
        f"| Precision macro | {metrik['precision_macro']:.4f} |",
        f"| Recall macro | {metrik['recall_macro']:.4f} |",
        f"| **F1 macro** | **{metrik['f1_macro']:.4f}** |",
        f"| Precision weighted | {metrik['precision_weighted']:.4f} |",
        f"| Recall weighted | {metrik['recall_weighted']:.4f} |",
        f"| F1 weighted | {metrik['f1_weighted']:.4f} |",
        f"| Jumlah sampel {split} | {metrik['jumlah_sampel']} |",
        "",
        "## Per kelas (FR-24)",
        "",
        f"| Kelas | n {split} | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in per_kelas:
        baris.append(
            f"| {r['kelas']} | {r['n_test']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |"
        )

    baris += [
        "",
        "![Confusion matrix](../figures/eval_cm_" + nama + ".png)",
        "",
        "## Catatan pembacaan",
        "",
        "- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,",
        "  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.",
        "- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan",
        "  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.",
        "- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan",
        "  menggeser F1 secara besar.",
    ]

    if split == "test":
        baris += [
            "- Hasil test dibaca sebagai laporan final. Model dipilih dari validation,",
            "  tetapi test juga pernah dipakai untuk membandingkan run pembanding, jadi",
            "  test tidak sepenuhnya netral.",
        ]
    else:
        baris += [
            "- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi",
            "  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.",
        ]

    path_md = config.REPORTS_DIR / f"eval_{nama}.md"
    path_md.write_text("\n".join(baris), encoding="utf-8")
    return path_json, path_md


def evaluasi(
    path_ckpt: Path,
    nama: str | None = None,
    batch_size: int = config.BATCH_SIZE,
    tta: bool = False,
    split: str = "test",
) -> dict:
    """Mengevaluasi satu checkpoint pada satu split dan menyimpan semua luaran.

    ``tta=True`` memakai flip horizontal, sama persis dengan API, supaya angka
    laporan mencerminkan apa yang dilihat pengguna aplikasi.

    ``split="test"`` adalah pemakaian normal. ``split="val"`` disediakan untuk
    studi sensitivitas TTA; hasilnya **tidak** boleh dipakai memilih model, hanya
    untuk melaporkan seberapa rapuh pilihan TTA.

    Mengembalikan:
        Dict berisi metrik keseluruhan dan per kelas.
    """
    if split not in ("val", "test"):
        raise ValueError(f'split harus "val" atau "test", bukan {split!r}')

    ckpt = muat_checkpoint(path_ckpt)
    nama = nama or path_ckpt.stem
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = buat_model(skema=ckpt.get("skema", "all"), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    loader_test = buat_dataloader(split, batch_size=batch_size)
    y_asli, y_pred = prediksi(model, loader_test, device, tta=tta)

    metrik = hitung_metrik(y_asli, y_pred)
    per_kelas = laporan_per_kelas(y_asli, y_pred)
    # Nama luaran val diberi awalan supaya tidak menimpa laporan test.
    if split == "test" or nama.startswith("val_"):
        nama_luaran = nama
    else:
        nama_luaran = f"val_{nama}"
    path_cm = gambar_confusion(y_asli, y_pred, nama_luaran, split=split)
    path_kurva = gambar_kurva(nama)

    info_ckpt = {
        "path": str(path_ckpt.relative_to(config.ROOT)) if path_ckpt.is_relative_to(config.ROOT) else str(path_ckpt),
        "skema": ckpt.get("skema", "?"),
        "epoch": ckpt.get("config", {}).get("epoch", -1),
        "f1_macro_val": ckpt.get("metrik_val", {}).get("f1_macro", float("nan")),
        "tta": tta,
        "split": split,
    }
    path_json, path_md = simpan_laporan(nama_luaran, metrik, per_kelas, info_ckpt)

    print(f"\nEvaluasi {split} set — {nama_luaran}{' (TTA flip horizontal)' if tta else ''}")
    print(f"  akurasi     {metrik['akurasi']:.4f}")
    print(f"  F1 macro    {metrik['f1_macro']:.4f}")
    print(f"  F1 weighted {metrik['f1_weighted']:.4f}")
    print(f"  {'kelas':<10}{'n':>5}{'P':>9}{'R':>9}{'F1':>9}")
    for r in per_kelas:
        print(f"  {r['kelas']:<10}{r['n_test']:>5}{r['precision']:>9.4f}{r['recall']:>9.4f}{r['f1']:>9.4f}")

    for path in filter(None, (path_json, path_md, path_cm, path_kurva)):
        print(f"  {path.relative_to(config.ROOT)}")

    # Pemeriksaan ringan: jumlah prediksi harus sama dengan jumlah sampel split.
    assert len(y_pred) == len(loader_test.dataset), "jumlah prediksi tidak cocok dengan isi split"
    return {"metrik": metrik, "per_kelas": per_kelas}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi test set: metrik, confusion matrix, per kelas.")
    parser.add_argument("--ckpt", required=True, type=Path, help="Path checkpoint .pt hasil src/train.py.")
    parser.add_argument("--nama", default=None, help="Nama luaran (default: nama file checkpoint).")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--tta", action="store_true", help="Rata-ratakan flip horizontal (sama dengan API).")
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
        help="Split evaluasi. Test untuk angka final; val untuk studi sensitivitas TTA.",
    )
    args = parser.parse_args()
    evaluasi(args.ckpt, args.nama, args.batch_size, tta=args.tta, split=args.split)


if __name__ == "__main__":
    main()
