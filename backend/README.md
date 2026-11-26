# Backend — API Model Swin-T MOPAD

API inferensi untuk frontend. Model dimuat dari checkpoint hasil `src/train.py`.

## Jalankan

Dari folder **`backend/`**:

```bash
uv run main.py
```

`uv` otomatis menyinkronkan `.venv` root (satu environment untuk seluruh repo).

Alternatif dari root proyek:

```bash
uv run uvicorn backend.main:app --reload --port 8000
```

Dokumentasi interaktif: <http://127.0.0.1:8000/docs>

## Struktur environment

Backend **tidak** punya `pyproject.toml` sendiri. Ia bagian dari satu proyek
root yang sama karena memakai model dan transformasi dari `src/`. Satu
`pyproject.toml`, satu `uv.lock`, satu `.venv` — tidak ada environment kedua
yang bisa lupa disinkronkan.

Dependensi backend (`fastapi`, `uvicorn`, `python-multipart`) terdaftar di
`pyproject.toml` root, jadi `uv sync` dari mana pun di repo ini memberi
environment yang sama lengkap.

## Endpoint

| Method | Path | Fungsi |
|---|---|---|
| GET | `/api/health` | status, checkpoint aktif, perangkat, daftar kelas |
| GET | `/api/models` | daftar checkpoint `.pt` di `outputs/models/` |
| POST | `/api/models/aktif` | ganti checkpoint, body `{"nama": "r5_sampler.pt"}` |
| POST | `/api/predict` | unggah gambar, field multipart `gambar` |

Contoh:

```bash
curl -X POST -F "gambar=@dataset/processed/test/Yellowish/xxx.jpg" \
     http://127.0.0.1:8000/api/predict
```

Respons:

```json
{
  "kelas": "Yellowish",
  "probabilitas": 0.6087,
  "semua_kelas": [{"kelas": "Yellowish", "probabilitas": 0.6087}, "..."],
  "checkpoint": "r5_sampler.pt",
  "peringatan": "Hasil untuk kelas dengan sampel uji sangat sedikit tidak stabil: ..."
}
```

## Catatan

- Checkpoint default `r5_sampler.pt` dimuat saat startup. Kalau belum ada
  checkpoint, `/api/predict` mengembalikan 503 dengan pesan cara melatih.
- Transformasi dan prediksi inferensi dipakai bersama lewat `src/inference.py`:
  resize 224, normalisasi ImageNet, lalu TTA flip horizontal (rata-rata softmax
  citra asli dan cerminnya). Sudah diuji paritas: jalur API dan jalur
  `src.evaluate --tta` memberi 762/762 prediksi identik pada test set.
- API menolak gambar dengan rasio sisi di luar 0,75–1,33 (model dilatih pada
  crop satu pohon yang hampir persegi), dan menambahkan peringatan bila sisi
  gambar > 512 px — tanda gambar itu tile penuh, bukan crop satu pohon.
- CORS hanya mengizinkan `localhost:3000` dan `127.0.0.1:3000`.
- Batas unggahan 10 MB; nama checkpoint divalidasi untuk mencegah path traversal.
- Perangkat dipilih otomatis: CUDA bila tersedia, jika tidak CPU.
