"""Dataset dan transformasi untuk klasifikasi sawit (FR-07, FR-17).

Membaca crop hasil ``src/preprocess.py`` (``dataset/processed/{split}/{kelas}/*.jpg``)
dan manifest split untuk mendapatkan label. Normalisasi ImageNet dikerjakan di
sini karena crop di disk masih JPEG 8-bit tanpa normalisasi.

Augmentasi hanya aktif untuk split ``train`` (FR-17). Ada tiga preset
(``preset_augmentasi``):

- ``"tanpa"`` : tanpa augmentasi, hanya normalisasi.
- ``"sedang"``: transformasi lama yang dipakai tujuh run awal (r1..r7). Sengaja
  tidak diubah satu nilai pun supaya run lama tetap sebanding.
- ``"kuat"``  : rotasi sudut kanan, translasi, skala, blur, dan color jitter p=0,3.

Intensitas color jitter bisa diatur terpisah (``jitter``) untuk ablasi: ``"tanpa"``,
``"ringan"`` (p=0,3), atau ``"penuh"`` (p=1,0). Val dan test selalu hanya
resize + normalisasi, tanpa augmentasi.

Jalankan dari root proyek untuk cek cepat:

    python -m src.dataset
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src import config

# Statistik ImageNet, harus sama dengan bobot pra-latih (FR-07).
MEAN_IMAGENET = [0.485, 0.456, 0.406]
STD_IMAGENET = [0.229, 0.224, 0.225]

# Rentang rotasi augmentasi. Tajuk pohon dilihat dari atas, jadi pohon bisa
# tampil di sudut mana pun; flip vertikal juga masuk akal untuk citra UAV.
DERAJAT_ROTASI = 15

# Preset augmentasi data latih. Urut dari paling ringan.
PRESET_AUG = ("tanpa", "sedang", "kuat")

# Pilihan intensitas color jitter dan probabilitas tiap operasinya.
# "penuh" (p=1,0) sama dengan ColorJitter bawaan di transform lama.
PILIHAN_JITTER = ("tanpa", "ringan", "penuh")
P_JITTER = {"tanpa": 0.0, "ringan": 0.3, "penuh": 1.0}

# Warna isi sudut setelah rotasi/translasi pada preset "kuat". Abu-abu netral
# dipilih supaya sudut kosong tidak tampak seperti objek gelap (hitam).
FILL_KUAT = (128, 128, 128)


def transform_train() -> transforms.Compose:
    """Transformasi data latih preset ``"sedang"``: augmentasi ringan + normalisasi.

    Ini juga transformasi yang dipakai tujuh run awal (r1..r7), jadi isinya
    **tidak boleh diubah**. ``RandomRotation`` sengaja tanpa ``fill``: sudut
    yang terpotong terisi hitam (0). Itu bagian dari definisi "sedang".
    """
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(DERAJAT_ROTASI),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN_IMAGENET, STD_IMAGENET),
        ]
    )


def transform_eval() -> transforms.Compose:
    """Transformasi val/test: tanpa augmentasi, hanya normalisasi."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MEAN_IMAGENET, STD_IMAGENET),
        ]
    )


def buat_color_jitter(p: float) -> transforms.Compose | None:
    """ColorJitter brightness/contrast/saturation 0,2 dengan probabilitas ``p``.

    ``ColorJitter`` torchvision tidak punya argumen ``p``, jadi probabilitas
    diterapkan lewat ``RandomApply``. ``p=0`` mengembalikan ``None`` supaya
    jitter benar-benar tidak terpasang (bukan transform yang tidak berefek).
    """
    if p <= 0:
        return None
    jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
    if p >= 1:
        return jitter
    return transforms.RandomApply([jitter], p=p)


def jitter_efektif(nama_preset: str, jitter: str | None) -> str:
    """Nilai jitter yang benar-benar dipakai bila argumen ``jitter`` None.

    Default mengikuti preset: ``"sedang"`` memakai jitter penuh (p=1,0) supaya
    identik dengan transform lama, ``"kuat"`` memakai p=0,3, ``"tanpa"`` tidak
    memakai jitter.
    """
    if jitter is not None:
        if jitter not in PILIHAN_JITTER:
            raise ValueError(f"jitter harus salah satu dari {PILIHAN_JITTER}, bukan {jitter!r}")
        return jitter
    if nama_preset == "sedang":
        return "penuh"
    if nama_preset == "kuat":
        return "ringan"
    return "tanpa"


def preset_augmentasi(nama: str = "sedang", jitter: str | None = None) -> transforms.Compose:
    """Transformasi data latih untuk satu preset augmentasi (A1, A2).

    Argumen:
        nama: ``"tanpa"``, ``"sedang"``, atau ``"kuat"``.
        jitter: ``None`` (ikut preset), ``"tanpa"``, ``"ringan"`` (p=0,3), atau
            ``"penuh"`` (p=1,0).

    Mengembalikan:
        ``transforms.Compose`` siap dipakai ``DatasetSawit``.
    """
    if nama not in PRESET_AUG:
        raise ValueError(f"preset harus salah satu dari {PRESET_AUG}, bukan {nama!r}")
    if nama == "tanpa" and jitter not in (None, "tanpa"):
        # "tanpa" berarti tanpa augmentasi; jitter bertentangan dengan itu.
        raise ValueError(f'preset "tanpa" tidak boleh dipasangkan jitter={jitter!r}.')
    jitter = jitter_efektif(nama, jitter)

    # Jalur identitas: "sedang" + jitter penuh = transform tujuh run lama.
    if nama == "sedang" and jitter == "penuh":
        return transform_train()

    operasi: list = []
    if nama == "sedang":
        operasi += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(DERAJAT_ROTASI),
        ]
    elif nama == "kuat":
        operasi += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            # Rotasi sudut kanan tepat: 90/180/270 dipilih acak. Rentang
            # (90, 90) berarti sudut tetap 90, bukan [-90, 90].
            transforms.RandomChoice(
                [
                    transforms.RandomRotation((sudut, sudut), fill=FILL_KUAT)
                    for sudut in (90, 180, 270)
                ]
            ),
            transforms.RandomAffine(
                degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=FILL_KUAT
            ),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.0)),
        ]

    jitter_transform = buat_color_jitter(P_JITTER[jitter])
    if jitter_transform is not None:
        operasi.append(jitter_transform)

    operasi += [transforms.ToTensor(), transforms.Normalize(MEAN_IMAGENET, STD_IMAGENET)]
    return transforms.Compose(operasi)


def baca_manifest(split: str) -> list[dict]:
    """Membaca manifest satu split dari ``outputs/splits/split_*.csv``."""
    path = config.SPLITS_DIR / f"split_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Manifest belum ada: {path}. Jalankan python -m src.split.")
    with path.open(encoding="utf-8") as berkas:
        return list(csv.DictReader(berkas))


def path_crop(split: str, kelas: str, pohon_id: str) -> Path:
    """Path file crop untuk satu pohon."""
    return config.PROCESSED_DIR / split / kelas / f"{pohon_id}.jpg"


class DatasetSawit(Dataset):
    """Satu sampel = satu pohon unik (crop 224x224) dengan label kelas."""

    def __init__(self, split: str, transform: transforms.Compose | None = None):
        self.split = split
        self.transform = transform or transform_eval()
        self.label_dari_kelas = {kelas: i for i, kelas in enumerate(config.NAMA_KELAS)}

        self.sampel: list[tuple[Path, int]] = []
        for baris in baca_manifest(split):
            path = path_crop(split, baris["kelas"], baris["pohon_id"])
            if not path.exists():
                raise FileNotFoundError(
                    f"Crop belum ada: {path}. Jalankan python -m src.preprocess."
                )
            self.sampel.append((path, self.label_dari_kelas[baris["kelas"]]))

    def __len__(self) -> int:
        return len(self.sampel)

    def __getitem__(self, indeks: int) -> tuple[torch.Tensor, int]:
        path, label = self.sampel[indeks]
        with Image.open(path) as gambar:
            gambar = gambar.convert("RGB")
        # tensor: (3, 224, 224), label: int 0..3
        return self.transform(gambar), label

    def label_list(self) -> list[int]:
        """Semua label, dipakai untuk menghitung class weight dan sampler."""
        return [label for _, label in self.sampel]


def buat_dataloader(
    split: str,
    batch_size: int = config.BATCH_SIZE,
    augmentasi: bool | None = None,
    sampler_seimbang: bool = False,
    preset: str = "sedang",
    jitter: str | None = None,
) -> DataLoader:
    """Membuat DataLoader untuk satu split.

    Argumen:
        split: ``train``, ``val``, atau ``test``.
        batch_size: Jumlah sampel per batch.
        augmentasi: Default True untuk train, False untuk lainnya.
        sampler_seimbang: Jika True, sampel train diambil dengan peluang
            berbanding terbalik dengan frekuensi kelasnya (FR-18).
        preset: Preset augmentasi untuk train (``"tanpa"``, ``"sedang"``,
            ``"kuat"``). Diabaikan untuk val/test yang selalu tanpa augmentasi.
        jitter: Intensitas color jitter (``None`` ikut preset, ``"tanpa"``,
            ``"ringan"``, ``"penuh"``). Diabaikan untuk val/test.

    Mengembalikan:
        ``DataLoader`` yang siap diiterasi.
    """
    if augmentasi is None:
        augmentasi = split == "train"
    if augmentasi:
        transform = preset_augmentasi(preset, jitter)
    else:
        # Val/test wajib bersih dari augmentasi, apa pun nilai preset/jitter.
        transform = transform_eval()
    dataset = DatasetSawit(split, transform)

    sampler = None
    if sampler_seimbang:
        if split != "train":
            raise ValueError("Sampler seimbang hanya untuk split train.")
        # Bobot per sampel = 1 / jumlah sampel kelas tersebut.
        jumlah_kelas = torch.bincount(torch.tensor(dataset.label_list()), minlength=config.JUMLAH_KELAS)
        bobot_kelas = 1.0 / jumlah_kelas.clamp(min=1).float()
        bobot_sampel = bobot_kelas[torch.tensor(dataset.label_list())]
        sampler = WeightedRandomSampler(bobot_sampel, num_samples=len(dataset), replacement=True)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None and split == "train",
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def hitung_bobot_kelas(split: str = "train") -> torch.Tensor:
    """Menghitung class weight inverse-frequency untuk weighted loss (FR-18).

    Kelas langka mendapat bobot besar. Nilai 0 untuk kelas tanpa sampel
    (tidak terjadi pada data ini, tapi dijaga agar tidak membagi nol).
    """
    dataset = DatasetSawit(split, transform_eval())
    jumlah = torch.bincount(torch.tensor(dataset.label_list()), minlength=config.JUMLAH_KELAS).float()
    bobot = torch.where(jumlah > 0, 1.0 / jumlah.clamp(min=1), torch.zeros_like(jumlah))
    return bobot / bobot.sum() * config.JUMLAH_KELAS  # rata-rata bobot = 1


def main() -> None:
    """Cek cepat: preset augmentasi, bentuk tensor, dan distribusi loader."""
    # Uji yang tidak butuh dataset: preset "sedang" harus identik transform lama.
    assert str(preset_augmentasi("sedang")) == str(transform_train()), (
        "preset 'sedang' harus identik dengan transform_train()"
    )
    # Val/test tidak boleh berisi transform augmentasi apa pun.
    for nama in PRESET_AUG:
        assert str(buat_dataloader("val", preset=nama).dataset.transform) == str(transform_eval()), (
            f"val tidak boleh diaugmentasi (preset {nama})"
        )
    print("OK: preset 'sedang' identik transform lama; val bersih untuk semua preset.")

    for split in config.PROPORSI_SPLIT:
        loader = buat_dataloader(split)
        gambar, label = next(iter(loader))
        print(f"{split:<5} sampel={len(loader.dataset):>5} batch={tuple(gambar.shape)} "
              f"label={tuple(label.shape)} rentang=({gambar.min():.2f}, {gambar.max():.2f})")

    for nama in PRESET_AUG:
        loader = buat_dataloader("train", preset=nama)
        gambar, _ = next(iter(loader))
        print(f"preset {nama:<6} batch={tuple(gambar.shape)} "
              f"rentang=({gambar.min():.2f}, {gambar.max():.2f})")

    bobot = hitung_bobot_kelas()
    print("bobot kelas:", {k: round(float(w), 3) for k, w in zip(config.NAMA_KELAS, bobot)})

    loader_seimbang = buat_dataloader("train", sampler_seimbang=True)
    hitung = torch.bincount(
        torch.cat([label for _, label in loader_seimbang]), minlength=config.JUMLAH_KELAS
    )
    print("sampler seimbang, 1 epoch (perkiraan):", dict(zip(config.NAMA_KELAS, hitung.tolist())))


if __name__ == "__main__":
    main()
