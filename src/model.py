"""Model Swin Transformer Tiny + head klasifikasi sawit (FR-14, FR-15, FR-16).

Backbone memakai bobot pra-latih ImageNet dari torchvision
(``Swin_T_Weights.IMAGENET1K_V1``); arsitektur tidak dibangun dari nol.

Tiga skema fine-tuning disediakan karena jumlah data kecil (3553 crop latih)
dan kelas sangat tidak seimbang:

- ``head``   : hanya head baru dilatih, backbone beku. Cepat, aman, dipakai
               sebagai baseline.
- ``stage4`` : stage terakhir (``features[6]``) + norm + head dilatih.
- ``all``    : seluruh model dilatih dengan LR kecil (skema PRD, FR-16).

Verifikasi cepat tanpa GPU berjalan berat:

    python -m src.model
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import Swin_T_Weights, swin_t

from src import config

# Skema unfreeze yang didukung, urut dari paling konservatif.
SKEMA_UNFREEZE = ("head", "stage4", "all")

# Indeks stage terakhir di ``model.features`` (Swin-T punya 4 stage, masing-
# masing 2 blok, jadi stage terakhir ada di indeks 6).
INDEKS_STAGE_TERAKHIR = 6


def buat_model(
    jumlah_kelas: int = config.JUMLAH_KELAS,
    skema: str = "all",
    pretrained: bool = True,
) -> nn.Module:
    """Membangun Swin-T dengan head baru dan skema pembekuan yang dipilih.

    Argumen:
        jumlah_kelas: Jumlah kelas output (mengikuti ``config.JUMLAH_KELAS``).
        skema: Salah satu ``head``, ``stage4``, atau ``all``.
        pretrained: Jika False, bobot acak. Dipakai untuk tes tanpa unduh.

    Mengembalikan:
        Model siap dilatih dengan ``requires_grad`` sudah diatur sesuai skema.
    """
    if skema not in SKEMA_UNFREEZE:
        raise ValueError(f"skema harus salah satu dari {SKEMA_UNFREEZE}, bukan {skema!r}")

    bobot = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
    model = swin_t(weights=bobot)

    # Ganti head 1000 kelas ImageNet. ``in_features`` = 768 untuk Swin-T.
    model.head = nn.Linear(model.head.in_features, jumlah_kelas)

    _atur_pembekuan(model, skema)
    return model


def _atur_pembekuan(model: nn.Module, skema: str) -> None:
    """Mengatur ``requires_grad`` seluruh parameter sesuai skema unfreeze."""
    for parameter in model.parameters():
        parameter.requires_grad = skema == "all"

    if skema == "head":
        # Head selalu dilatih: ia baru dibuat dan tidak punya bobot pra-latih.
        for parameter in model.head.parameters():
            parameter.requires_grad = True

    elif skema == "stage4":
        for indeks, blok in enumerate(model.features):
            if indeks >= INDEKS_STAGE_TERAKHIR:
                for parameter in blok.parameters():
                    parameter.requires_grad = True
        for parameter in model.norm.parameters():
            parameter.requires_grad = True
        for parameter in model.head.parameters():
            parameter.requires_grad = True


def parameter_latih(model: nn.Module) -> list[nn.Parameter]:
    """Daftar parameter yang ``requires_grad``-nya True; dipakai optimizer."""
    return [p for p in model.parameters() if p.requires_grad]


def ringkas_parameter(model: nn.Module) -> dict[str, int | float]:
    """Ringkasan jumlah parameter total vs yang dilatih."""
    total = sum(p.numel() for p in model.parameters())
    latih = sum(p.numel() for p in parameter_latih(model))
    return {
        "total": total,
        "dilatih": latih,
        "persen_dilatih": round(100 * latih / total, 2),
    }


def main() -> None:
    """Cek cepat: tiap skema menghasilkan jumlah parameter terlatih berbeda.

    Forward pass dijalankan pada input acak di CPU untuk memastikan bentuk
    keluaran benar tanpa perlu bobot ImageNet terunduh.
    """
    for skema in SKEMA_UNFREEZE:
        model = buat_model(skema=skema, pretrained=False)
        info = ringkas_parameter(model)
        model.eval()
        with torch.inference_mode():
            keluaran = model(torch.randn(2, 3, config.UKURAN_INPUT, config.UKURAN_INPUT))
        print(
            f"{skema:<7} total={info['total']:>10,} dilatih={info['dilatih']:>10,} "
            f"({info['persen_dilatih']:>5.1f}%) keluaran={tuple(keluaran.shape)}"
        )
        assert keluaran.shape == (2, config.JUMLAH_KELAS), "bentuk keluaran salah"

    # Bobot tidak boleh berubah saat beku: pastikan head saja yang bergerak.
    model = buat_model(skema="head", pretrained=False)
    nama_terlatih = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(n.startswith("head.") for n in nama_terlatih), f"bocor: {nama_terlatih}"
    print("OK: skema head hanya melatih parameter head.")


if __name__ == "__main__":
    main()
