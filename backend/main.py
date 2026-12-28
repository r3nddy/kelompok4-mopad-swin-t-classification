"""API inferensi model Swin-T MOPAD.

Menyajikan checkpoint hasil ``src/train.py`` agar bisa dipakai frontend:

- ``GET  /api/health``   — status server, model yang termuat, perangkat
- ``GET  /api/models``   — daftar checkpoint di ``outputs/models/``
- ``POST /api/predict``  — unggah satu citra, dapat kelas + probabilitas
- ``POST /api/models/aktif`` — ganti checkpoint yang dipakai (nama file .pt)

Model dimuat sekali saat startup (lazy, saat pertama dibutuhkan) dan disimpan di
memori. Prediksi memakai transformasi dan TTA yang sama dengan evaluasi
(``src.inference``): resize 224, normalisasi ImageNet, rata-rata flip horizontal.

Citra yang diterima harus **crop satu pohon** dan hampir persegi. Model dilatih
hanya pada crop bbox (median ~100 px, semua persegi), jadi tile penuh berisi
puluhan pohon akan hampir selalu diprediksi Healthy.

Jalankan dari folder ``backend/``:

    uv run main.py

Setara dengan ``uv run uvicorn backend.main:app --reload --port 8000`` dari root.
Dokumentasi interaktif: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
# Supaya ``uv run main.py`` dari folder backend/ tetap bisa mengimpor src/.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import prediksi_tta, transformasi_eval  # noqa: E402

MODELS_DIR = ROOT / "outputs" / "models"
REPORTS_DIR = ROOT / "outputs" / "reports"
CHECKPOINT_DEFAULT = "r5_sampler.pt"

# Rasio sisi yang masih diterima. Crop bbox MOPAD semuanya hampir persegi
# (lebar/tinggi 0.98-1.03); batas longgar ini menolak tile penuh 1024x1024
# yang isinya puluhan pohon, tanpa mengganggu crop hasil potong manual.
RASIO_MIN, RASIO_MAKS = 0.75, 1.33
# Batas ukuran unggahan agar satu request tidak menghabiskan memori.
MAKS_BYTES = 10 * 1024 * 1024

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Skema respons ------------------------------------------------------


class Probabilitas(BaseModel):
    kelas: str = Field(description="Nama kelas")
    probabilitas: float = Field(description="Peluang 0..1")


class PrediksiResponse(BaseModel):
    kelas: str
    probabilitas: float
    semua_kelas: list[Probabilitas]
    checkpoint: str
    peringatan: str | None = Field(
        default=None,
        description="Catatan keterbatasan model, mis. jumlah sampel kelas langka.",
    )


class ModelInfo(BaseModel):
    nama: str
    aktif: bool
    ukuran_mb: float


class HealthResponse(BaseModel):
    status: str
    checkpoint_aktif: str | None
    perangkat: str
    jumlah_kelas: int
    kelas: list[str]


# --- Penyimpanan model di memori ----------------------------------------


class ModelAktif:
    """Menyimpan satu model yang sedang dipakai, dimuat dari checkpoint."""

    def __init__(self) -> None:
        self.model: nn.Module | None = None
        self.nama_kelas: list[str] = []
        self.nama_checkpoint: str | None = None
        self.metrik_val: dict = {}

    def muat(self, path: Path) -> None:
        """Memuat checkpoint ke memori dan menyiapkan model di perangkat aktif."""
        from torchvision.models import swin_t

        if not path.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        kelas = ckpt.get("nama_kelas") or ["Healthy", "Smallish", "Yellowish", "Dead"]

        model = swin_t(weights=None)
        model.head = nn.Linear(model.head.in_features, len(kelas))
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE).eval()

        self.model = model
        self.nama_kelas = list(kelas)
        self.nama_checkpoint = path.name
        self.metrik_val = ckpt.get("metrik_val", {})

    @property
    def siap(self) -> bool:
        return self.model is not None


aktif = ModelAktif()


def _catatan_keterbatasan(nama_checkpoint: str | None, sisi_gambar: int) -> str | None:
    """Catatan keterbatasan: ukuran gambar dan jumlah sampel kelas langka."""
    catatan: list[str] = []

    # Crop latih median ~100 px, tile MOPAD 1024 px. Gambar besar hampir pasti
    # tile berisi puluhan pohon, bukan satu pohon.
    if sisi_gambar > 512:
        catatan.append(
            f"Gambar {sisi_gambar} px: model dilatih pada crop satu pohon (median ~100 px). "
            "Potong satu pohon dulu agar hasil dapat dipercaya."
        )

    path = REPORTS_DIR / "eval_final.json"
    if nama_checkpoint == CHECKPOINT_DEFAULT and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        langka = [r for r in data.get("per_kelas", []) if r["n_test"] < 10]
        if langka:
            rincian = ", ".join(f"{r['kelas']} (n={r['n_test']})" for r in langka)
            catatan.append(
                f"Hasil untuk kelas dengan sampel uji sangat sedikit tidak stabil: {rincian}. "
                "Gunakan sebagai indikasi, bukan diagnosis."
            )

    return " ".join(catatan) or None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Memuat checkpoint default saat server mulai, bila tersedia."""
    path = MODELS_DIR / CHECKPOINT_DEFAULT
    if path.exists():
        aktif.muat(path)
    yield


app = FastAPI(
    title="API Klasifikasi Kesehatan Pohon Sawit",
    description=(
        "Swin-T Tiny (ImageNet) untuk klasifikasi kondisi pohon sawit dari citra UAV "
        "(mendukung checkpoint 4 kelas lama maupun 5 kelas dengan Mismanaged)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Frontend Next.js berjalan di port lain saat development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# --- Endpoint ------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Status server dan model yang sedang termuat."""
    return HealthResponse(
        status="ok",
        checkpoint_aktif=aktif.nama_checkpoint,
        perangkat=str(DEVICE),
        jumlah_kelas=len(aktif.nama_kelas),
        kelas=aktif.nama_kelas,
    )


@app.get("/api/models", response_model=list[ModelInfo])
def daftar_model() -> list[ModelInfo]:
    """Daftar checkpoint .pt yang tersedia di outputs/models/."""
    if not MODELS_DIR.exists():
        return []
    return [
        ModelInfo(
            nama=p.name,
            aktif=p.name == aktif.nama_checkpoint,
            ukuran_mb=round(p.stat().st_size / 1024**2, 1),
        )
        for p in sorted(MODELS_DIR.glob("*.pt"))
    ]


class GantiModelRequest(BaseModel):
    nama: str = Field(description="Nama file checkpoint, mis. r5_sampler.pt")


@app.post("/api/models/aktif", response_model=HealthResponse)
def ganti_model(payload: GantiModelRequest) -> HealthResponse:
    """Mengganti checkpoint yang dipakai untuk prediksi."""
    # Cegah path traversal: hanya nama file di MODELS_DIR yang diterima.
    nama = Path(payload.nama).name
    if not nama.endswith(".pt"):
        raise HTTPException(status_code=400, detail="Nama checkpoint harus berakhiran .pt")

    path = MODELS_DIR / nama
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint tidak ada: {nama}")

    try:
        aktif.muat(path)
    except Exception as exc:  # checkpoint rusak / arsitektur tidak cocok
        raise HTTPException(status_code=422, detail=f"Gagal memuat checkpoint: {exc}") from exc

    return health()


@app.post("/api/predict", response_model=PrediksiResponse)
def prediksi(gambar: Annotated[UploadFile, File(description="Crop JPG/PNG satu pohon")]) -> PrediksiResponse:
    """Mengklasifikasikan satu crop pohon.

    Citra di-resize ke 224x224, dinormalisasi ImageNet, lalu diprediksi dengan
    TTA flip horizontal (rata-rata dua pandangan), sama seperti laporan.
    """
    if not aktif.siap:
        raise HTTPException(
            status_code=503,
            detail="Model belum termuat. Latih dulu dengan python -m src.train, "
            "lalu panggil POST /api/models/aktif.",
        )

    isi = gambar.file.read(MAKS_BYTES + 1)
    if len(isi) > MAKS_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar melebihi 10 MB.")
    if not isi:
        raise HTTPException(status_code=400, detail="File kosong.")

    try:
        with Image.open(io.BytesIO(isi)) as mentah:
            citra = mentah.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="File bukan gambar yang bisa dibaca.") from exc

    lebar, tinggi = citra.size
    if not RASIO_MIN <= lebar / tinggi <= RASIO_MAKS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Rasio gambar {lebar}x{tinggi} terlalu memanjang. Model hanya dilatih "
                "pada crop satu pohon yang hampir persegi; potong dulu satu pohon."
            ),
        )
    tensor = transformasi_eval()(citra).unsqueeze(0).to(DEVICE)  # (1, 3, 224, 224)
    peluang = prediksi_tta(aktif.model, tensor)[0].cpu()

    indeks = int(peluang.argmax())
    semua = sorted(
        (
            Probabilitas(kelas=nama, probabilitas=round(float(p), 4))
            for nama, p in zip(aktif.nama_kelas, peluang)
        ),
        key=lambda x: x.probabilitas,
        reverse=True,
    )

    return PrediksiResponse(
        kelas=aktif.nama_kelas[indeks],
        probabilitas=round(float(peluang[indeks]), 4),
        semua_kelas=semua,
        checkpoint=aktif.nama_checkpoint or "",
        peringatan=_catatan_keterbatasan(aktif.nama_checkpoint, max(lebar, tinggi)),
    )


if __name__ == "__main__":
    # Jalankan dari folder backend/: `uv run main.py` (mode dev, auto-reload).
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
