"""Konfigurasi global pipeline klasifikasi sawit MOPAD.

Semua path dan nilai yang dipakai lebih dari satu modul ditaruh di sini agar
tidak tersebar sebagai angka ajaib.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET_RAW = ROOT / "dataset" / "raw" / "MOPAD"
ANNOTATIONS_DIR = DATASET_RAW / "annotations"
PROCESSED_DIR = ROOT / "dataset" / "processed"

OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Nama split -> nama file anotasi COCO.
SPLIT_FILES = {
    "train": "instances_train2017.json",
    "val": "instances_val2017.json",
}

# Kategori asli MOPAD -> kelas proyek (PRD §3). Setelah verifikasi visual
# (outputs/figures/verifikasi_grass_vs_palm.jpg dan _konteks.jpg), kategori
# ``Grass`` (27 pohon unik) disepakati tim dipetakan ke ``Mismanaged`` karena
# mayoritas bbox memuat pohon sawit kecil yang dikelilingi gulma/rumput lebat.
KATEGORI_DIPAKAI = {
    "Dead": "Dead",
    "Grass": "Mismanaged",
    "Healthy": "Healthy",
    "Small": "Smallish",
    "Yellow": "Yellowish",
}

# Tidak ada kategori yang dibuang; semua 5 kategori MOPAD dipakai.
KATEGORI_DIBUANG: set[str] = set()

# Kelas proyek (5 kelas). ``Mismanaged`` ditambahkan di akhir agar indeks
# 0..3 tetap sama dengan eksperimen 4 kelas sebelumnya.
NAMA_KELAS = ["Healthy", "Smallish", "Yellowish", "Dead", "Mismanaged"]

UKURAN_INPUT = 224
SEED = 42
JUMLAH_KELAS = len(NAMA_KELAS)

# --- Split anti-leakage (src/split.py) ---
SPLITS_DIR = OUTPUTS_DIR / "splits"
PROPORSI_SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
# Konteks di luar bbox saat crop (dipakai src/split.py dan src/preprocess.py).
# Tajuk sawit melewati bbox anotasi, jadi tanpa padding crop memotong daun.
PADDING_KONTEKS_PX = 16

# --- Pelatihan (src/train.py) ---
BATCH_SIZE = 32
# LR awal sesuai PRD (FR-16). Skema unfreeze bisa memakai LR lebih kecil.
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05
EPOCH_MAKS = 20
# Pelatihan berhenti bila val macro-F1 tidak membaik selama N epoch.
PATIENCE_EARLY_STOP = 5
# Selisih minimum dianggap perbaikan, supaya tidak menyimpan checkpoint karena noise.
MIN_DELTA = 1e-4
# 0 = DataLoader memuat di proses utama. Diukur di Windows: 0 worker 89 ms/batch,
# 4 worker 690 ms/batch, 8 worker 1275 ms/batch. Spawn proses per batch lebih
# mahal daripada decode JPEG untuk 3553 gambar, jadi 0 yang tercepat di sini.
NUM_WORKERS = 0
