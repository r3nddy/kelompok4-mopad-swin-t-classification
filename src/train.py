"""Loop pelatihan fine-tuning Swin-T (FR-16 s/d FR-21).

Satu run = satu kombinasi konfigurasi (skema unfreeze, LR, penanganan
imbalance, preset augmentasi). Setiap run menulis:

- ``outputs/models/{nama_run}.pt`` — checkpoint terbaik (bobot, kelas, config),
- ``outputs/reports/hist_{nama_run}.csv`` — loss dan metrik per epoch,
- ``outputs/reports/run_{nama_run}.json`` — konfigurasi dan ringkasan hasil.

Preset augmentasi (``--aug``) dan intensitas jitter (``--jitter``) disimpan di
``run_*.json`` dan di checkpoint, supaya setiap angka bisa dilacak ke transform
yang dipakainya. Nilai bawaan ``--aug sedang`` sama persis dengan transformasi
tujuh run awal (r1..r7).

Metrik pemilihan model adalah **macro-F1 pada validation set**, bukan akurasi:
kelas Healthy menguasai ~82% data sehingga akurasi menyesatkan.

Validation dipakai untuk early stopping dan pemilihan checkpoint. Test set
tidak disentuh di sini sama sekali (FR-19, FR-20).

Contoh:

    python -m src.train                       # skema all, LR 1e-4 (PRD)
    python -m src.train --skema head --nama r1_head
    python -m src.train --skema stage4 --lr 5e-5 --nama r3_stage4
    python -m src.train --skema all --weighted-loss --nama r4_wloss
    python -m src.train --skema all --sampler --nama r5_sampler
    python -m src.train --skema all --sampler --aug kuat --nama r_aug_kuat
    python -m src.train --skema all --sampler --aug sedang --jitter tanpa --nama r_jit_tanpa
    python -m src.train --decoupled-dari outputs/models/r5_sampler.pt --nama r_decoupled
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from src import config
from src.dataset import (
    PILIHAN_JITTER,
    PRESET_AUG,
    DatasetSawit,
    buat_dataloader,
    hitung_bobot_kelas,
    jitter_efektif,
    preset_augmentasi,
)
from src.model import buat_model, parameter_latih, ringkas_parameter


def set_seed(seed: int) -> None:
    """Menyetel seed Python, NumPy, dan PyTorch agar run bisa diulang (FR-21)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Mode deterministik penuh bisa lambat; cukup matikan benchmark autotuner.
    torch.backends.cudnn.benchmark = False


def latih_satu_epoch(model, loader, criterion, optimizer, scaler, device) -> float:
    """Satu epoch pelatihan; mengembalikan rata-rata loss per sampel."""
    model.train()
    total_loss = 0.0
    jumlah = 0

    for gambar, label in loader:
        gambar = gambar.to(device, non_blocking=True)  # (B, 3, 224, 224)
        label = label.to(device, non_blocking=True)  # (B,)

        optimizer.zero_grad(set_to_none=True)  # buang gradien epoch sebelumnya
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(gambar)  # (B, jumlah_kelas)
            loss = criterion(logits, label)

        scaler.scale(loss).backward()  # skala gradien agar aman fp16
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * label.size(0)
        jumlah += label.size(0)

    return total_loss / max(jumlah, 1)


@torch.inference_mode()
def evaluasi_epoch(model, loader, criterion, device) -> tuple[float, float, float]:
    """Menghitung loss, akurasi, dan macro-F1 pada loader (val atau test).

    Mengembalikan:
        Tuple ``(loss, akurasi, macro_f1)``.
    """
    model.eval()
    total_loss = 0.0
    jumlah = 0
    semua_pred: list[int] = []
    semua_label: list[int] = []

    for gambar, label in loader:
        gambar = gambar.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(gambar)
            loss = criterion(logits, label)

        total_loss += loss.item() * label.size(0)
        jumlah += label.size(0)
        semua_pred.extend(logits.argmax(dim=1).cpu().tolist())
        semua_label.extend(label.cpu().tolist())

    akurasi = float(np.mean(np.array(semua_pred) == np.array(semua_label)))
    # labels=range(JUMLAH_KELAS) supaya kelas yang tidak terprediksi tetap
    # dihitung sebagai 0, bukan hilang dari rata-rata.
    makro_f1 = float(
        f1_score(
            semua_label,
            semua_pred,
            average="macro",
            labels=list(range(config.JUMLAH_KELAS)),
            zero_division=0,
        )
    )
    return total_loss / max(jumlah, 1), akurasi, makro_f1


def latih(
    nama_run: str,
    skema: str = "all",
    learning_rate: float = config.LEARNING_RATE,
    epoch_maks: int = config.EPOCH_MAKS,
    batch_size: int = config.BATCH_SIZE,
    weight_decay: float = config.WEIGHT_DECAY,
    weighted_loss: bool = False,
    sampler: bool = False,
    seed: int = config.SEED,
    patience: int = config.PATIENCE_EARLY_STOP,
    aug: str = "sedang",
    jitter: str | None = None,
) -> dict:
    """Melatih satu konfigurasi dan menyimpan checkpoint terbaik.

    Argumen:
        aug: Preset augmentasi data latih (``"tanpa"``, ``"sedang"``, ``"kuat"``).
        jitter: Intensitas color jitter (``None`` ikut preset, ``"tanpa"``,
            ``"ringan"``, ``"penuh"``).

    Mengembalikan:
        Dict ringkasan run (metrik terbaik, epoch, jumlah parameter, waktu).
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Nilai efektif dicatat, bukan None, supaya run_*.json bisa dibandingkan langsung.
    jitter_dipakai = jitter_efektif(aug, jitter)

    loader_latih = buat_dataloader(
        "train", batch_size=batch_size, sampler_seimbang=sampler, preset=aug, jitter=jitter
    )
    loader_val = buat_dataloader("val", batch_size=batch_size)

    model = buat_model(skema=skema, pretrained=True).to(device)
    parameter = parameter_latih(model)
    if not parameter:
        raise RuntimeError(f"Skema {skema!r} tidak membuka satu parameter pun.")

    bobot_kelas = None
    if weighted_loss:
        bobot_kelas = hitung_bobot_kelas("train").to(device)
        print("  class weight:", dict(zip(config.NAMA_KELAS, [round(float(w), 3) for w in bobot_kelas])))
    criterion = nn.CrossEntropyLoss(weight=bobot_kelas)

    optimizer = torch.optim.AdamW(parameter, lr=learning_rate, weight_decay=weight_decay)
    # LR turun halus sepanjang epoch maks; LR akhir ~0 sehingga epoch terakhir
    # memberi bobot yang paling stabil.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch_maks)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    info = ringkas_parameter(model)
    print(
        f"Run {nama_run}: skema={skema} lr={learning_rate:g} batch={batch_size} "
        f"aug={aug} jitter={jitter_dipakai} epoch<= {epoch_maks} device={device.type} "
        f"params dilatih={info['dilatih']:,} ({info['persen_dilatih']}%)"
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path_hist = config.REPORTS_DIR / f"hist_{nama_run}.csv"
    path_ckpt = config.MODELS_DIR / f"{nama_run}.pt"

    riwayat: list[dict] = []
    f1_terbaik = -1.0
    epoch_terbaik = 0
    epoch_tanpa_maju = 0
    mulai = time.time()

    for epoch in range(1, epoch_maks + 1):
        lr_epoch = optimizer.param_groups[0]["lr"]
        loss_latih = latih_satu_epoch(model, loader_latih, criterion, optimizer, scaler, device)
        loss_val, acc_val, f1_val = evaluasi_epoch(model, loader_val, criterion, device)
        scheduler.step()

        riwayat.append(
            {
                "epoch": epoch,
                "lr": lr_epoch,
                "loss_train": round(loss_latih, 4),
                "loss_val": round(loss_val, 4),
                "acc_val": round(acc_val, 4),
                "f1_macro_val": round(f1_val, 4),
            }
        )
        penanda = ""
        if f1_val > f1_terbaik + config.MIN_DELTA:
            f1_terbaik, epoch_terbaik = f1_val, epoch
            epoch_tanpa_maju = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "nama_kelas": config.NAMA_KELAS,
                    "skema": skema,
                    "config": {
                        "learning_rate": learning_rate,
                        "batch_size": batch_size,
                        "weight_decay": weight_decay,
                        "weighted_loss": weighted_loss,
                        "sampler": sampler,
                        "seed": seed,
                        "epoch": epoch,
                        "aug": aug,
                        "jitter": jitter_dipakai,
                    },
                    "metrik_val": {"loss": loss_val, "acc": acc_val, "f1_macro": f1_val},
                },
                path_ckpt,
            )
            penanda = "  <- checkpoint disimpan"
        else:
            epoch_tanpa_maju += 1

        print(
            f"  epoch {epoch:>2}/{epoch_maks} lr={lr_epoch:.2e} "
            f"loss {loss_latih:.4f}/{loss_val:.4f} "
            f"acc_val={acc_val:.4f} f1_val={f1_val:.4f}{penanda}"
        )

        if epoch_tanpa_maju >= patience:
            print(f"  early stop: val macro-F1 tidak membaik {patience} epoch.")
            break

    with path_hist.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=list(riwayat[0]))
        penulis.writeheader()
        penulis.writerows(riwayat)

    ringkasan = {
        "nama_run": nama_run,
        "skema": skema,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "weighted_loss": weighted_loss,
        "sampler": sampler,
        "seed": seed,
        "aug": aug,
        "jitter": jitter_dipakai,
        "epoch_maks": epoch_maks,
        "epoch_dijalankan": len(riwayat),
        "epoch_terbaik": epoch_terbaik,
        "f1_macro_val_terbaik": round(f1_terbaik, 4),
        "acc_val_terbaik": max(r["acc_val"] for r in riwayat),
        "parameter_dilatih": info["dilatih"],
        "persen_parameter_dilatih": info["persen_dilatih"],
        "waktu_detik": round(time.time() - mulai, 1),
        "checkpoint": str(path_ckpt.relative_to(config.ROOT)),
    }
    (config.REPORTS_DIR / f"run_{nama_run}.json").write_text(
        json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"  selesai: f1_val terbaik={f1_terbaik:.4f} @epoch {epoch_terbaik}, "
        f"{ringkasan['waktu_detik']}s -> {path_ckpt.name}"
    )
    return ringkasan


def subset_seimbang(
    dataset: DatasetSawit,
    per_kelas: int | None = None,
    seed: int = config.SEED,
) -> tuple[list[int], int]:
    """Indeks subset train dengan jumlah sampel sama untuk tiap kelas.

    ``per_kelas=None`` memakai ukuran kelas tersedikit (Dead = 6 pohon latih),
    sehingga subset hanya 24 sampel. Itu batas data, bukan pilihan.

    Mengembalikan:
        ``(indeks, jumlah_per_kelas)``; indeks dipakai ``torch.utils.data.Subset``.
    """
    per_label: dict[int, list[int]] = {}
    for indeks, (_, label) in enumerate(dataset.sampel):
        per_label.setdefault(label, []).append(indeks)

    tersedikit = min(len(v) for v in per_label.values())
    jumlah = tersedikit if per_kelas is None else per_kelas
    if jumlah > tersedikit:
        raise ValueError(f"per_kelas={jumlah} melebihi kelas tersedikit ({tersedikit} sampel).")

    rng = random.Random(seed)
    indeks_subset: list[int] = []
    for label in sorted(per_label):
        indeks_subset += rng.sample(per_label[label], jumlah)
    return sorted(indeks_subset), jumlah


def latih_decoupled(
    nama_run: str,
    ckpt_awal: Path,
    epoch_maks: int = 20,
    learning_rate: float = 1e-3,
    batch_size: int = config.BATCH_SIZE,
    weight_decay: float = config.WEIGHT_DECAY,
    per_kelas: int | None = None,
    aug: str = "sedang",
    jitter: str | None = None,
    seed: int = config.SEED,
    patience: int = config.PATIENCE_EARLY_STOP,
) -> dict:
    """Tahap 2 *decoupled*: backbone beku, head dilatih ulang pada subset seimbang.

    Tahap 1 adalah run biasa dengan weighted sampler (mis. ``r5_sampler``).
    Tahap 2 membekukan seluruh backbone (skema ``head``) lalu melatih head saja
    pada subset train yang jumlahnya sama per kelas. Pada subset seimbang,
    CrossEntropy biasa sudah setara class-balanced loss, jadi tidak perlu bobot.

    Batas data yang harus ditulis di laporan: subset dibatasi kelas tersedikit
    (Dead = 6 pohon latih) sehingga head hanya melihat 24 sampel. Hasilnya
    kemungkinan underfit; angka apa pun dilaporkan sebagai keterbatasan.

    Mengembalikan:
        Dict ringkasan run, bentuknya sama dengan ``latih``.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jitter_dipakai = jitter_efektif(aug, jitter)

    ckpt = torch.load(ckpt_awal, map_location="cpu", weights_only=False)
    model = buat_model(
        jumlah_kelas=len(ckpt.get("nama_kelas", config.NAMA_KELAS)), skema="head", pretrained=False
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    dataset = DatasetSawit("train", preset_augmentasi(aug, jitter))
    indeks, per_kelas_dipakai = subset_seimbang(dataset, per_kelas=per_kelas, seed=seed)
    loader_latih = DataLoader(
        Subset(dataset, indeks),
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    loader_val = buat_dataloader("val", batch_size=batch_size)

    parameter = parameter_latih(model)
    if not parameter:
        raise RuntimeError("Tahap decoupled tidak membuka satu parameter pun.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(parameter, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch_maks)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    info = ringkas_parameter(model)
    print(
        f"Run {nama_run} (decoupled): dari={ckpt_awal.name} lr_head={learning_rate:g} "
        f"subset={len(indeks)} ({per_kelas_dipakai} per kelas) aug={aug} "
        f"params dilatih={info['dilatih']:,}"
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path_hist = config.REPORTS_DIR / f"hist_{nama_run}.csv"
    path_ckpt = config.MODELS_DIR / f"{nama_run}.pt"

    riwayat: list[dict] = []
    f1_terbaik = -1.0
    epoch_terbaik = 0
    epoch_tanpa_maju = 0
    mulai = time.time()

    for epoch in range(1, epoch_maks + 1):
        lr_epoch = optimizer.param_groups[0]["lr"]
        loss_latih = latih_satu_epoch(model, loader_latih, criterion, optimizer, scaler, device)
        loss_val, acc_val, f1_val = evaluasi_epoch(model, loader_val, criterion, device)
        scheduler.step()

        riwayat.append(
            {
                "epoch": epoch,
                "lr": lr_epoch,
                "loss_train": round(loss_latih, 4),
                "loss_val": round(loss_val, 4),
                "acc_val": round(acc_val, 4),
                "f1_macro_val": round(f1_val, 4),
            }
        )
        if f1_val > f1_terbaik + config.MIN_DELTA:
            f1_terbaik, epoch_terbaik = f1_val, epoch
            epoch_tanpa_maju = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "nama_kelas": config.NAMA_KELAS,
                    "skema": "head",
                    "config": {
                        "tahap": "decoupled",
                        "ckpt_awal": str(ckpt_awal),
                        "learning_rate": learning_rate,
                        "batch_size": batch_size,
                        "weight_decay": weight_decay,
                        "per_kelas": per_kelas_dipakai,
                        "seed": seed,
                        "epoch": epoch,
                        "aug": aug,
                        "jitter": jitter_dipakai,
                    },
                    "metrik_val": {"loss": loss_val, "acc": acc_val, "f1_macro": f1_val},
                },
                path_ckpt,
            )
        else:
            epoch_tanpa_maju += 1

        print(
            f"  epoch {epoch:>2}/{epoch_maks} lr={lr_epoch:.2e} "
            f"loss {loss_latih:.4f}/{loss_val:.4f} "
            f"acc_val={acc_val:.4f} f1_val={f1_val:.4f}"
        )
        if epoch_tanpa_maju >= patience:
            print(f"  early stop: val macro-F1 tidak membaik {patience} epoch.")
            break

    with path_hist.open("w", newline="", encoding="utf-8") as berkas:
        penulis = csv.DictWriter(berkas, fieldnames=list(riwayat[0]))
        penulis.writeheader()
        penulis.writerows(riwayat)

    ringkasan = {
        "nama_run": nama_run,
        "tahap": "decoupled",
        "ckpt_awal": str(ckpt_awal),
        "skema": "head",
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "weighted_loss": False,
        "sampler": False,
        "seed": seed,
        "aug": aug,
        "jitter": jitter_dipakai,
        "per_kelas": per_kelas_dipakai,
        "jumlah_subset": len(indeks),
        "epoch_maks": epoch_maks,
        "epoch_dijalankan": len(riwayat),
        "epoch_terbaik": epoch_terbaik,
        "f1_macro_val_terbaik": round(f1_terbaik, 4),
        "acc_val_terbaik": max(r["acc_val"] for r in riwayat),
        "parameter_dilatih": info["dilatih"],
        "persen_parameter_dilatih": info["persen_dilatih"],
        "waktu_detik": round(time.time() - mulai, 1),
        "checkpoint": str(path_ckpt.relative_to(config.ROOT)),
    }
    (config.REPORTS_DIR / f"run_{nama_run}.json").write_text(
        json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  selesai: f1_val terbaik={f1_terbaik:.4f} @epoch {epoch_terbaik}, "
        f"{ringkasan['waktu_detik']}s -> {path_ckpt.name}"
    )
    return ringkasan


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning Swin-T untuk klasifikasi sawit.")
    parser.add_argument("--nama", default=None, help="Nama run (default: skema_lr).")
    parser.add_argument("--skema", choices=("head", "stage4", "all"), default="all")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--epoch", type=int, default=config.EPOCH_MAKS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--weighted-loss", action="store_true", help="CrossEntropy dengan class weight (FR-18).")
    parser.add_argument("--sampler", action="store_true", help="WeightedRandomSampler untuk data latih (FR-18).")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--aug",
        choices=PRESET_AUG,
        default="sedang",
        help="Preset augmentasi data latih (default: sedang = transform run lama).",
    )
    parser.add_argument(
        "--jitter",
        choices=PILIHAN_JITTER,
        default=None,
        help="Intensitas color jitter (default: ikut preset; sedang=penuh, kuat=ringan).",
    )
    parser.add_argument(
        "--decoupled-dari",
        type=Path,
        default=None,
        help="Path checkpoint tahap 1; bila diisi, jalankan tahap decoupled, bukan latih biasa.",
    )
    parser.add_argument(
        "--per-kelas",
        type=int,
        default=None,
        help="Ukuran subset seimbang per kelas untuk decoupled (default: kelas tersedikit).",
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=1e-3,
        help="LR head untuk tahap decoupled (default 1e-3).",
    )
    args = parser.parse_args()

    nama = args.nama or f"{args.skema}_lr{args.lr:g}"
    if args.decoupled_dari is not None:
        # Tahap 2: backbone beku, head dilatih pada subset seimbang.
        latih_decoupled(
            nama_run=nama,
            ckpt_awal=args.decoupled_dari,
            epoch_maks=args.epoch,
            learning_rate=args.lr_head,
            batch_size=args.batch_size,
            weight_decay=args.weight_decay,
            per_kelas=args.per_kelas,
            aug=args.aug,
            seed=args.seed,
        )
        return

    latih(
        nama_run=nama,
        skema=args.skema,
        learning_rate=args.lr,
        epoch_maks=args.epoch,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        weighted_loss=args.weighted_loss,
        sampler=args.sampler,
        seed=args.seed,
        aug=args.aug,
        jitter=args.jitter,
    )


if __name__ == "__main__":
    main()
