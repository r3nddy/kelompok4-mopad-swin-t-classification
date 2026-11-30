"""Praproses dan prediksi TTA yang dipakai bersama evaluasi dan API.

Satu sumber kebenaran supaya angka laporan dan prediksi di aplikasi memakai
transformasi yang identik. Backend (`backend/main.py`) mengimpor modul ini,
jadi jangan menambah dependensi selain torch/torchvision.

TTA = rata-rata probabilitas citra asli dan citra flip horizontal. Dipilih
karena crop UAV tidak punya orientasi tetap. Di validasi (r5_sampler, seed 42)
flip horizontal menaikkan macro-F1 0.7793 -> 0.8329 (TTA sebagaimana di sini);
flip vertikal saja 0.7913 dan gabungan keduanya 0.8088. Keuntungannya tidak
seragam antar-seed (seed 43: 0.000, seed 44: -0.010), jadi jangan diklaim
sebagai perbaikan pasti.

Cek cepat tanpa GPU:

    python -m src.inference
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import transforms

UKURAN_INPUT = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Dibangun sekali: Compose tidak menyimpan state, aman dipakai ulang.
_TRANSFORMASI_EVAL = transforms.Compose(
    [
        transforms.Resize((UKURAN_INPUT, UKURAN_INPUT)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

def transformasi_eval() -> transforms.Compose:
    """Resize 224 + normalisasi ImageNet, tanpa augmentasi."""
    return _TRANSFORMASI_EVAL

def prediksi_tta(model: nn.Module, gambar: torch.Tensor, tta: bool = True) -> torch.Tensor:
    """Probabilitas per kelas, bentuk ``(B, jumlah_kelas)``.

    Argumen:
        model: model dalam mode ``eval``.
        gambar: batch ternormalisasi, bentuk ``(B, 3, 224, 224)``.
        tta: jika True, rata-ratakan softmax citra asli dan flip horizontal.
    """
    peluang = torch.softmax(model(gambar), dim=1)
    if tta:
        peluang = (peluang + torch.softmax(model(torch.flip(gambar, dims=[3])), dim=1)) / 2
    return peluang

def main() -> None:
    """Cek cepat: bentuk keluaran dan TTA benar-benar rata-rata dua pandangan."""
    from torchvision.models import swin_t

    model = swin_t(weights=None)
    model.head = nn.Linear(model.head.in_features, 4)
    model.eval()
    batch = torch.randn(2, 3, UKURAN_INPUT, UKURAN_INPUT)

    with torch.inference_mode():
        tanpa_tta = prediksi_tta(model, batch, tta=False)
        dengan_tta = prediksi_tta(model, batch, tta=True)
        manual = (tanpa_tta + torch.softmax(model(torch.flip(batch, dims=[3])), dim=1)) / 2

    assert tanpa_tta.shape == (2, 4), tanpa_tta.shape
    assert torch.allclose(tanpa_tta.sum(1), torch.ones(2), atol=1e-5), "probabilitas tidak berjumlah 1"
    assert torch.allclose(dengan_tta, manual), "TTA bukan rata-rata dua pandangan"
    print("OK: TTA = rata-rata softmax citra asli dan flip horizontal.")

if __name__ == "__main__":
    main()
