# Frontend — Klasifikasi Kesehatan Pohon Sawit

Next.js 16 (App Router, Tailwind 4). Memanggil API backend FastAPI.

## Jalankan

Backend harus hidup dulu:

```bash
# dari root proyek
uv run uvicorn backend.main:app --reload --port 8000
```

Lalu frontend:

```bash
cd frontend
bun install
bun dev          # http://localhost:3000
```

Alamat API diatur lewat `NEXT_PUBLIC_API_URL` (default `http://127.0.0.1:8000`).

## Struktur

| File | Isi |
|---|---|
| `app/page.tsx` | unggah citra, hasil prediksi, pemilihan checkpoint |
| `app/layout.tsx` | metadata dan font |
| `lib/api.ts` | tipe dan pemanggilan API |

## Perilaku

- Validasi sisi klien: hanya gambar, maks. 10 MB.
- Bila API mati, halaman menampilkan instruksi perintah uvicorn, bukan layar kosong.
- Setiap hasil menyertakan peringatan keterbatasan dari backend (kelas dengan
  sampel uji sangat sedikit).
