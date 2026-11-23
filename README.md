# Klasifikasi Kesehatan Pohon Sawit dengan Swin Transformer (Kelompok 4)

Proyek pengganti UTS mata kuliah Kecerdasan Buatan. Klasifikasi 5 kelas kondisi
pohon sawit dari crop RoI citra UAV dataset **MOPAD** memakai transfer learning
**Swin Transformer Tiny (Swin-T)** pra-latih ImageNet.

Spesifikasi lengkap ada di [`docs/PRD.md`](docs/PRD.md).

## Dataset

MOPAD (Multi-class Oil PAlm Detection) — https://github.com/rs-dl/MOPAD
Format COCO, citra UAV 1024×1024, anotasi bounding box per pohon.

| Kelas | Keterangan |
|---|---|
| Healthy | pohon sehat |
| Mismanaged | perawatan buruk |
| Smallish | tajuk kecil |
| Yellowish | daun menguning |
| Dead | pohon mati |

Lokasi lokal: `dataset/raw/MOPAD/` berisi `train2017/` (1803 gambar),
`val2017/` (500 gambar), dan `annotations/`. Catatan audit: JSON anotasi hanya
memuat kategori `Dead`, `Healthy`, `Grass`, `Small`, `Yellow`, sehingga setelah
`Grass` (vegetasi latar) dibuang hanya 4 kelas sawit yang ada dan
**Mismanaged** belum tersedia (temuan audit, belum tercatat di PRD; perlu
keputusan tim/dosen — lihat PRD §11).

## Model

- **Backbone:** `torchvision.models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)`.
  Arsitektur tidak dibangun dari nol.
- **Head:** diganti menjadi 5 kelas,
  `model.head = nn.Linear(model.head.in_features, 5)`.
- **Input:** crop RoI bbox + 16 px konteks, resize 224×224, normalisasi
  ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  Normalisasi (FR-07) dikerjakan di `src/dataset.py` saat batch dibaca, bukan
  saat crop: JPEG hanya 8-bit, nilai ternormalisasi akan hilang.
- **Fine-tuning:** learning rate awal **1e-4**; skema unfreeze (head saja, lalu
  sebagian/seluruh blok) didokumentasikan. Augmentasi flip, rotasi, dan color
  jitter hanya pada data latih.

## Alur Pipeline

1. Unduh MOPAD Site 2 (Google Drive; Site 1 hanya di Baidu).
2. Audit konsistensi COCO (FR-03): gambar tak terdaftar/tanpa anotasi, entri
   JSON dengan file hilang, anotasi yatim, bbox tidak valid, `category_id` di
   luar kelas, duplikat, dan gambar korup. Gambar tanpa anotasi tidak dipakai
   (file asli tidak dihapus).
3. Split train/val/test **per pohon unik** (`src/split.py`) → manifest di
   `outputs/splits/`. Val resmi MOPAD tidak dipakai: 99,4% pohonnya juga ada di
   train, jadi val dan test dibentuk ulang dari gabungan anotasi train + val.
4. Crop RoI per bbox → resize 224×224 → normalisasi.
5. EDA: distribusi kelas per split, rasio imbalance, contoh citra, ukuran bbox.
6. Fine-tune Swin-T, tuning pada validation set, latih model final.
7. Evaluasi test: Accuracy, Precision, Recall, F1 (macro & weighted),
   confusion matrix, analisis per kelas.

## Struktur

```text
├── dataset/
│   ├── raw/          # MOPAD asli, tidak diubah
│   └── processed/    # hasil crop RoI (dibuat pipeline)
├── src/              # logika utama (FR-03 s/d FR-25)
│   ├── config.py     # path, hyperparameter, seed
│   ├── audit.py      # audit konsistensi COCO
│   ├── preprocess.py # crop RoI per pohon + resize 224x224
│   ├── split.py      # split per pohon unik (anti-leakage)
│   ├── eda.py        # distribusi, contoh citra, ukuran bbox
│   ├── dataset.py    # Dataset + transformasi + DataLoader
│   ├── model.py      # swin_t + head 4 kelas
│   ├── train.py      # loop pelatihan
│   └── evaluate.py   # metrik, confusion matrix
├── notebooks/        # tipis: memanggil src/, semua sudah dieksekusi
│   ├── 01_audit_split_eda.ipynb  # audit -> split -> crop -> EDA
│   ├── 02_pelatihan.ipynb        # 5 eksperimen + kurva + justifikasi
│   └── 03_evaluasi.ipynb         # test set, confusion matrix, diskusi
├── outputs/
│   ├── models/       # checkpoint
│   ├── figures/      # grafik
│   └── reports/      # tabel metrik, laporan audit
├── docs/
│   └── PRD.md
├── pyproject.toml    # dependensi + index CUDA (kelola pakai uv)
├── uv.lock           # versi terkunci
└── README.md
```

Modul yang sudah jadi: seluruh `src/` (audit, split, preprocess, eda, dataset,
model, train, evaluate), plus tiga notebook yang sudah dieksekusi.

```bash
uv run python -m src.audit        # laporan audit -> outputs/reports/audit_*.md
uv run python -m src.split        # manifest split per pohon -> outputs/splits/
uv run python -m src.split --cek  # verifikasi: tidak ada pohon lintas split
uv run python -m src.preprocess   # crop RoI 224x224 -> dataset/processed/
uv run python -m src.preprocess --cek
uv run python -m src.eda          # grafik -> outputs/figures/, tabel -> outputs/reports/

# Pelatihan: satu run per konfigurasi, pilih lewat val macro-F1
uv run python -m src.train --skema head   --nama r1_head
uv run python -m src.train --skema all    --lr 1e-4 --nama r2_all
uv run python -m src.train --skema stage4 --lr 5e-5 --nama r3_stage4
uv run python -m src.train --skema all    --weighted-loss --nama r4_wloss
uv run python -m src.train --skema all    --sampler       --nama r5_sampler

# Evaluasi test set (sekali, setelah konfigurasi final dipilih)
uv run python -m src.evaluate --ckpt outputs/models/r2_all.pt --nama final
```

## Environment (uv)

Dependensi dikelola `pyproject.toml` + `uv.lock`; `requirements.txt` sudah dihapus.

```bash
uv sync                      # buat/segarkan .venv sesuai uv.lock (torch CUDA 12.8)
uv run python -m src.eda     # jalankan skrip di dalam .venv
uv add <paket>               # tambah dependensi (lock ikut diperbarui)
```

Index CUDA sudah dikunci di `pyproject.toml` (`[tool.uv.index]` + `[tool.uv.sources]`),
jadi `uv sync` langsung memasang build GPU. Cek dengan
`uv run python -c "import torch; print(torch.cuda.is_available())"`.

## Luaran

- Laporan (maks. 20 halaman isi, Cambria 12, spasi 1,5, A4).
- Kode program (Jupyter Notebook atau script Python).
- Slide presentasi.
