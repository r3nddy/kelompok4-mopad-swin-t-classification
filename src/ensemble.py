"""Ensemble beberapa checkpoint dengan rata-rata softmax (#3).

Satu checkpoint dipilih dari validation set yang hanya memuat 8 Yellowish dan
2 Dead, sehingga epoch "terbaik" sebagian besar mengikuti noise (selisih
0,0009 antar-epoch = satu sampel). Merata-ratakan probabilitas beberapa seed
menekan noise itu tanpa melatih model baru.

Aturan tetap: keputusan memakai ensemble diambil dari **validation**, lalu test
dilaporkan sekali.

    python -m src.train --skema all --sampler --seed 43 --nama r6_seed43
    python -m src.ensemble --ckpt outputs/models/r5_sampler.pt outputs/models/r6_seed43.pt
    python -m src.ensemble --ckpt ... --split test --nama ensemble
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import config
from src.dataset import buat_dataloader
from src.evaluate import gambar_confusion, hitung_metrik, laporan_per_kelas, muat_checkpoint, simpan_laporan
from src.inference import prediksi_tta
from src.model import buat_model

def muat_model(path: Path, device: torch.device) -> tuple[nn.Module, list[str]]:
    """Memuat satu checkpoint dan mengembalikan (model eval, nama kelas)."""
    ckpt = muat_checkpoint(path)
    kelas = list(ckpt.get("nama_kelas") or config.NAMA_KELAS)
    model = buat_model(jumlah_kelas=len(kelas), skema=ckpt.get("skema", "all"), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), kelas

@torch.inference_mode()
def peluang_ensemble(
    paths: list[Path],
    loader,
    device: torch.device,
    tta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Rata-rata softmax semua checkpoint pada loader.

    Mengembalikan:
        ``(label_asli, peluang)`` dengan peluang berbentuk ``(N, jumlah_kelas)``.
    """
    total: torch.Tensor | None = None

    for path in paths:
        model, _ = muat_model(path, device)
        potongan: list[torch.Tensor] = []
        for gambar, _ in loader:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                potongan.append(prediksi_tta(model, gambar.to(device), tta=tta).float().cpu())
        batch = torch.cat(potongan)
        total = batch if total is None else total + batch

    assert total is not None, "ensemble butuh minimal satu checkpoint"
    return np.array(loader.dataset.label_list()), (total / len(paths)).numpy()

def jalankan(
    paths: list[Path],
    split: str = "val",
    nama: str | None = None,
    tta: bool = True,
    batch_size: int = config.BATCH_SIZE,
    rinci: bool = False,
) -> dict:
    """Menghitung metrik ensemble pada satu split; split test menulis laporan.

    ``rinci=True`` juga mencetak metrik tiap anggota, supaya terlihat apakah
    ensemble benar-benar mengalahkan anggota terbaik (bukan sekadar rata-rata).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = buat_dataloader(split, batch_size=batch_size, augmentasi=False)
    y_asli, peluang = peluang_ensemble(paths, loader, device, tta=tta)
    y_pred = peluang.argmax(axis=1)

    metrik = hitung_metrik(y_asli, y_pred)
    per_kelas = laporan_per_kelas(y_asli, y_pred)

    print(f"Ensemble {len(paths)} checkpoint pada {split}{' (TTA)' if tta else ''}")
    for path in paths:
        print(f"  - {path.name}")
    print(f"  akurasi   {metrik['akurasi']:.4f}")
    print(f"  F1 macro  {metrik['f1_macro']:.4f}")
    print(f"  F1 weight {metrik['f1_weighted']:.4f}")
    for r in per_kelas:
        print(f"  {r['kelas']:<10}{r['n_test']:>5}{r['f1']:>9.4f}")

    if rinci:
        print("  per anggota (TTA sama):")
        for path in paths:
            model, _ = muat_model(path, device)
            pred: list[int] = []
            for gambar, _ in loader:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    pred.extend(prediksi_tta(model, gambar.to(device), tta=tta).argmax(1).cpu().tolist())
            m = hitung_metrik(y_asli, np.array(pred))
            print(f"    {path.name:<16} acc={m['akurasi']:.4f} f1m={m['f1_macro']:.4f}")

    if split == "test":
        nama = nama or "ensemble"
        info = {
            "path": " + ".join(p.name for p in paths),
            "skema": "ensemble",
            "epoch": -1,
            "f1_macro_val": float("nan"),
            "tta": tta,
        }
        gambar_confusion(y_asli, y_pred, nama)
        simpan_laporan(nama, metrik, per_kelas, info)
        print(f"  laporan: outputs/reports/eval_{nama}.md")

    return {"metrik": metrik, "per_kelas": per_kelas}

def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble checkpoint: rata-rata softmax.")
    parser.add_argument("--ckpt", nargs="+", type=Path, required=True, help="Dua atau lebih checkpoint .pt.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--nama", default=None, help="Nama laporan untuk split test (default: ensemble).")
    parser.add_argument("--tanpa-tta", action="store_true", help="Matikan TTA flip horizontal.")
    parser.add_argument("--rinci", action="store_true", help="Cetak juga metrik tiap anggota.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    if len(args.ckpt) < 2:
        parser.error("ensemble butuh minimal dua checkpoint")
    jalankan(
        args.ckpt,
        args.split,
        args.nama,
        tta=not args.tanpa_tta,
        batch_size=args.batch_size,
        rinci=args.rinci,
    )

if __name__ == "__main__":
    main()
