# 🌴 Klasifikasi Kesehatan Pohon Sawit — MOPAD + Swin Transformer

<p align="center">
  <b>Tugas Pengganti UTS · Mata Kuliah Kecerdasan Buatan · Kelompok 4</b><br>
  Mendeteksi kondisi tiap pohon kelapa sawit dari foto drone (UAV) menggunakan
  <i>transfer learning</i> <b>Swin Transformer Tiny</b> yang sudah dilatih di ImageNet.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/r3nddy/kelompok4-mopad-swin-t-classification/blob/main/notebooks/00_alur_lengkap_colab.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" width="468" height="80" title="Jalankan seluruh pipeline di Google Colab">
  </a>
</p>

<h3 align="center">
  ▶ <a href="https://colab.research.google.com/github/r3nddy/kelompok4-mopad-swin-t-classification/blob/main/notebooks/00_alur_lengkap_colab.ipynb">Klik tombol <b>Open in Colab</b> di atas</a> untuk menjalankan seluruh pipeline dari nol
</h3>

<p align="center">
  Tanpa install · GPU gratis · dataset diunduh otomatis · ±50–65 menit (tanpa ablasi)
</p>

<p align="center">
  Notebook yang dibuka: <code>notebooks/00_alur_lengkap_colab.ipynb</code> · runtime <b>T4 GPU</b>
  (kernel Python 3, accelerator GPU tertanam di metadata) · branch <code>main</code>
</p>

> 🔁 **Tombol di atas selalu mengambil versi terbaru dari `main`.** Jika notebook gagal
> mengimpor `preset_augmentasi`, `latih_decoupled`, atau argumen `split=` pada
> `src/evaluate.py`, berarti perubahan terbaru belum di-`push` ke `main` — cek
> `git status --short --branch` (harus menampilkan `main...origin/main` tanpa `ahead`).

| Hasil akhir (test set, 762 pohon) | Nilai |
|---|---:|
| Akurasi | **0,9685** |
| F1 macro | **0,8844** |
| F1 weighted | 0,9692 |
| Tanpa TTA | akurasi 0,9659 · F1 macro 0,8750 |

> Angka final memakai TTA flip horizontal. TTA hanya mengubah **2 dari 762** prediksi;
> keuntungannya tidak stabil antar-seed (lihat [Hasil](#-hasil)).

---

## 👋 Buat anggota kelompok yang baru belajar machine learning

README ini ditulis agar bisa diikuti tanpa latar belakang deep learning. Mulai dari sini:

1. Baca [Kamus singkat](#-kamus-singkat-istilah) (2 menit).
2. Lihat [Apa yang sebenarnya dilakukan](#-apa-yang-sebenarnya-dilakukan) — cukup satu gambar pohon masuk, satu kelas keluar.
3. Pilih cara menjalankan:
   - **Paling mudah (tanpa install apa pun):** klik tombol **Open in Colab** di paling atas halaman → `Runtime > Change runtime type > T4 GPU` → `Runtime > Run all`. Selesai dalam ±50–65 menit (90–105 menit bila ablasi Bagian 10b dijalankan).
   - **Di laptop sendiri:** lihat bagian [Cara menjalankan](#-cara-menjalankan), sub-bagian B.
4. Kalau bingung dengan istilah di kode, cek [Struktur repo](#-struktur-repo) dan [peta modul](#-peta-modul-src).

> 💡 **Aturan emas kelompok ini:** semua logika ada di `src/`, notebook hanya memanggil.
> Jadi kalau ingin mengubah sesuatu, ubah `src/`, bukan notebook-nya.

---

## 🎯 Masalah yang dipecahkan

Menghitung kesehatan pohon sawit secara manual di kebun ribuan hektar tidak praktis.
Foto drone bisa merekam setiap pohon, tetapi jumlahnya puluhan ribu — perlu otomatis.

Proyek ini mengambil bagian **klasifikasi**: diberikan satu *crop* (potongan gambar)
berisi satu pohon, model menentukan kondisinya.

```
Foto drone 1024x1024  ──potong per pohon──▶  Crop 224x224  ──Swin-T──▶  "Yellowish"
   (puluhan pohon)                                (1 pohon)                    (kelas)
```

Deteksi pohon (mencari kotak pembatas tiap pohon) **tidak** termasuk ruang lingkup;
yang dipakai adalah anotasi bounding box yang sudah tersedia di dataset MOPAD.

---

## 🔍 Apa yang sebenarnya dilakukan

| Tahap | Input | Proses | Output |
|---|---|---|---|
| **1. Dataset** | Repo MOPAD | Unduh tile UAV 1024×1024 + anotasi COCO | `dataset/raw/MOPAD/` |
| **2. Audit** | Anotasi + file gambar | Cari file hilang, bbox rusak, duplikat, label asing | `outputs/reports/audit_*.md` |
| **3. Split** | Semua pohon unik | Bagi 70/15/15 **per pohon**, bukan per tile (anti-*leakage*) | `outputs/splits/split_*.csv` |
| **4. Crop** | Tile + bbox | Potong bbox + 16 px konteks → resize 224×224 | `dataset/processed/` (5.077 crop) |
| **5. EDA** | Manifest split | Hitung distribusi kelas, ukuran bbox, contoh citra | `outputs/figures/eda_*.png` |
| **6. Latih** | Crop 224×224 | Fine-tune Swin-T, pilih model dari *validation* | `outputs/models/*.pt` |
| **7. Evaluasi** | Checkpoint | Hitung metrik test set (model dipilih dari validation) | `outputs/reports/eval_final.md` |
| **8. Pakai** | Foto crop baru | Muat checkpoint → prediksi | API `POST /api/predict` |

---

## 📚 Kamus singkat istilah

| Istilah | Arti sederhana | Kenapa penting di proyek ini |
|---|---|---|
| **Transfer learning** | Memakai model yang sudah dilatih di 1,2 juta foto ImageNet, lalu disesuaikan untuk tugas kita. Ibarat siswa yang sudah bisa membaca, tinggal diajari topik baru. | Data sawit kita hanya ±5 ribu, terlalu sedikit untuk melatih dari nol |
| **Fine-tuning** | Mengubah bobot model hasil transfer learning dengan data kita | Tahap "latih" di proyek ini |
| **Freeze / unfreeze** | Freeze = bobot dibekukan (tidak dilatih); unfreeze = dibuka agar ikut dilatih | Diuji 3 skema: head saja, stage4, semua layer |
| **Classification head** | Lapisan output terakhir yang menghasilkan keputusan kelas | Diubah dari 1000 kelas ImageNet → **4 kelas** sawit |
| **Bounding box (bbox)** | Kotak yang mengapit satu objek | Sumber crop tiap pohon |
| **RoI / crop** | Potongan gambar di sekitar satu objek | Satu pohon = satu crop 224×224 |
| **Augmentasi** | Variasi buatan pada data latih (dibalik, diputar, warna diubah) | Membuat model tidak hafal data; **hanya untuk train** |
| **Class imbalance** | Jumlah sampel antar kelas sangat tidak seimbang | Healthy 2.925 vs Dead 6 di data latih |
| **Weighted loss / sampler** | Dua cara memberi kelas langka porsi lebih besar saat latihan | Diuji sebagai eksperimen |
| **Validation set** | Data untuk memilih model dan mengatur parameter | **Dipakai** untuk memilih |
| **Test set** | Data "ujian" akhir. Tidak dipakai untuk memilih model | **Angka final dilaporkan di sini**; pernah juga dipakai membandingkan run pembanding (lihat `outputs/reports/eksperimen_test.md`) |
| **Data leakage** | Informasi data uji ikut masuk ke data latih → skor bagus palsu | Dihindari dengan split per pohon |
| **Early stopping** | Berhenti lebih awal kalau performa validation tidak naik lagi | Patience 5 epoch |
| **Checkpoint** | File `.pt` berisi bobot model + konfigurasi pada epoch terbaik | `outputs/models/r5_sampler.pt` |
| **macro-F1** | F1 dihitung per kelas lalu dirata-ratakan dengan bobot sama | Metrik utama, karena akurasi menipu pada data timpang |
| **Confusion matrix** | Tabel prediksi vs kenyataan | Memperlihatkan kelas mana yang sering tertukar |
| **TTA** | Tes beberapa versi gambar (mis. dicerminkan) lalu hasilnya dirata-ratakan | Menaikkan F1 macro validation, tetapi keuntungannya kecil dan tidak stabil antar-seed |
| **Ablasi** | Mengubah satu komponen saja (mis. preset augmentasi) sambil menahan sisanya | Cara membuktikan komponen mana yang benar-benar berpengaruh |
| **Decoupled** | Latih model penuh, lalu bekukan backbone dan latih ulang head pada subset seimbang | Diuji, hasilnya negatif karena subset hanya 24 sampel |

---

## 📦 Dataset

**MOPAD** (Multi-class Oil PAlm Detection) — <https://github.com/rs-dl/MOPAD>
Citra UAV 1024×1024, anotasi bounding box per pohon, format **COCO** (satu file JSON berisi `images`, `annotations`, `categories`).

| Kelas | Keterangan | Jumlah (train / val / test) |
|---|---|---:|
| 🟢 Healthy | pohon sehat | 2925 / 627 / 627 |
| 🟠 Smallish | tajuk kecil | 582 / 125 / 125 |
| 🟡 Yellowish | daun menguning | 40 / 8 / 8 |
| 🔴 Dead | pohon mati | 6 / 2 / 2 |
| ⚫ Mismanaged | perawatan buruk | **0 — tidak ada di rilis data** |

> ⚠️ **Penting: 4 kelas, bukan 5.** Tugas meminta 5 kelas, tetapi rilis MOPAD yang dipakai
> tidak memuat satu pun anotasi `Mismanaged`. Kategori di JSON hanya
> `Dead`, `Healthy`, `Grass`, `Small`, `Yellow`. `Grass` adalah vegetasi latar (bukan pohon
> sawit) sehingga dibuang. Keputusan memakai 4 kelas dijelaskan di
> [`laporan/LAPORAN.md`](laporan/LAPORAN.md) §2.2 dan masih perlu dikonfirmasi ke dosen.

**Ketimpangan data.** Kelas Healthy dominan; rasio kelas terbanyak : tersedikit = **487,5 : 1**.
Akibatnya akurasi menyesatkan (menebak "Healthy" untuk semua input sudah memberi ~82%),
sehingga metrik utama adalah **macro-F1**.

![Distribusi kelas per split](outputs/figures/eda_distribusi_kelas.png)

![Contoh crop tiap kelas](outputs/figures/eda_contoh_citra.png)

---

## 🏗️ Model

- **Backbone:** `torchvision.models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)`
  (Swin Transformer *Tiny*, 27,5 juta parameter). Arsitektur tidak dibangun dari nol.
  Swin dipilih karena memakai **shifted windows** (biaya komputasi linear) dan
  **hierarchical feature map** (seperti CNN, fitur mengecil bertahap) — cocok untuk pola tajuk.
- **Head:** `model.head = nn.Linear(768, 4)` — 4 kelas proyek.
- **Input:** crop bbox + 16 px konteks → resize 224×224 → normalisasi ImageNet
  (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  Normalisasi dikerjakan di `src/dataset.py` saat batch dibaca, bukan saat crop (JPEG hanya 8-bit).
- **Fine-tuning:** AdamW, LR awal **1e-4** (5e-5 untuk `stage4`), cosine schedule,
  weight decay 0,05, batch 32, maks 20 epoch, early stopping patience 5.
- **Augmentasi (hanya train):** tiga preset lewat `--aug`:
  `tanpa` (hanya normalisasi), `sedang` (bawaan; flip H/V, rotasi ±15°, color jitter
  penuh — transformasi yang dipakai `r1`–`r7`), dan `kuat` (flip H/V, rotasi
  90/180/270, translate 0,05, skala 0,9–1,1, blur, jitter p=0,3, sudut abu-abu).
  Intensitas jitter bisa dipisah lewat `--jitter {tanpa,ringan,penuh}`.
  Val/test selalu hanya resize + normalisasi.

---

## 📊 Hasil

### Lima konfigurasi, dipilih dari **validation set**

| Run | Skema | LR | Penanganan imbalance | F1 macro val |
|---|---|---:|---|---:|
| `r1_head` | head saja | 1e-4 | — | 0,4591 |
| `r2_all` | semua layer | 1e-4 | — | 0,7530 |
| `r3_stage4` | stage 4 + head | 5e-5 | — | 0,5278 |
| `r4_wloss` | semua layer | 1e-4 | weighted loss | 0,7537 |
| **`r5_sampler`** | **semua layer** | **1e-4** | **weighted sampler** | **0,7793** ← dipilih |

### Model final pada test set (`r5_sampler` + TTA flip horizontal)

| Kelas | n | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0,9840 | 0,9809 | 0,9824 |
| Smallish | 125 | 0,9274 | 0,9200 | 0,9237 |
| Yellowish | 8 | 0,5455 | 0,7500 | 0,6316 |
| Dead | 2 | 1,0000 | 1,0000 | 1,0000 |

![Confusion matrix test set](outputs/figures/eval_cm_final.png)

> 🧠 **Cara membaca:** angka 1,0000 pada Dead terlihat sempurna, tetapi hanya dari **2 sampel**.
> Satu kesalahan saja akan menjatuhkannya. F1 Yellowish 0,63 lebih realistis menggambarkan
> sulitnya kelas langka. Healthy ↔ Smallish adalah kesalahan paling sering — masuk akal,
> karena keduanya dibedakan terutama oleh ukuran tajuk.

### Ablasi augmentasi (validation, 3 seed)

| Preset | F1 macro val (rata-rata ± sd) | Catatan |
|---|---:|---|
| `tanpa` | 0,7355 (1 seed) | jelas lebih buruk di Healthy, Smallish, dan Yellowish |
| `sedang` (R1–R7) | 0,7862 ± 0,0074 | baseline |
| `kuat` | **0,8350 ± 0,0305** | ≥ baseline di ketiga seed |
| `sedang` + jitter p=0,3 | 0,8050 ± 0,0230 | seed 44 hanya +0,0148 (di ambang noise) |

`kuat` lebih baik dari baseline di **ketiga seed** (0,8155 / 0,8701 / 0,8193 vs
0,7793 / 0,7940 / 0,7853), tetapi kenaikan per kelas bergerak acak karena Yellowish
hanya 8 dan Dead 2 sampel. **Model final tetap R5 (`sedang`)**; `kuat` direkomendasikan
untuk eksperimen berikutnya. Rincian: [`outputs/reports/eksperimen_aug.md`](outputs/reports/eksperimen_aug.md).

### Tahap decoupled (hasil negatif)

Backbone dibekukan, head dilatih ulang pada subset seimbang 6 pohon/kelas (24 sampel):

| Run | F1 macro val | Healthy | Smallish | Yellowish | Dead |
|---|---:|---:|---:|---:|---:|
| `r5_sampler` | 0,7793 | 0,9816 | 0,9134 | 0,5556 | 0,6667 |
| `r_decoupled` | 0,7793 | 0,9816 | 0,9134 | 0,5556 | 0,6667 |

Identik sampai empat desimal. Loss latih turun tetapi loss validasi datar: head hanya
menghafal 24 sampel. Penyebabnya batas data (Dead hanya 6 pohon latih), bukan implementasi.
Rincian: [`outputs/reports/eksperimen_decoupled.md`](outputs/reports/eksperimen_decoupled.md).

### Sensitivitas TTA

| Set | Tanpa TTA | Dengan TTA | Selisih |
|---|---:|---:|---:|
| Val seed 42 | 0,7793 | 0,8329 | +0,0536 |
| Val seed 43 | 0,7940 | 0,7940 | 0,0000 |
| Val seed 44 | 0,7853 | 0,7749 | −0,0104 |
| Test | 0,8750 | 0,8844 | +0,0094 |

Pada seed 42, **96% kenaikan berasal dari kelas Yellowish** (recall 5/8 → 8/8). Rincian:
[`outputs/reports/eksperimen_tta.md`](outputs/reports/eksperimen_tta.md).

Laporan lengkap: [`outputs/reports/eval_final.md`](outputs/reports/eval_final.md) ·
[`outputs/reports/eksperimen_perbandingan.md`](outputs/reports/eksperimen_perbandingan.md) ·
[`laporan/LAPORAN.md`](laporan/LAPORAN.md)

---

## 🚀 Cara menjalankan

### A. Google Colab (paling mudah, tanpa install)

1. Klik badge **Open In Colab** di bagian atas halaman ini.
2. `Runtime > Change runtime type > T4 GPU` → **Save**.
3. `Runtime > Run all`. Tidak ada nilai yang perlu diisi:
   repo di-clone otomatis, dataset ±900 MB diunduh otomatis dari folder Drive resmi MOPAD.
4. Di akhir muncul dialog izin Google Drive (untuk menyimpan hasil). **Boleh ditolak** —
   hasil tetap ada sebagai zip di `/content`.

⏱ Perkiraan: unduh ±10 menit + audit/crop/EDA ±5 menit + latih 5 run ±39 menit ≈ **50–65 menit**.
Bagian 10b (ablasi augmentasi) menambah 5 run ≈ **38 menit**; set `JALANKAN_ABLASI = False`
untuk melewatinya. Sesi Colab gratis bisa terputus; jika terjadi, buka ulang dan Run all —
run yang sudah selesai dilewati (dataset harus diunduh lagi karena `/content` hilang).

### B. Di laptop sendiri

Prasyarat: [uv](https://docs.astral.sh/uv/) dan Git. GPU NVIDIA tidak wajib, tetapi 10× lebih lambat di CPU.

```bash
git clone https://github.com/r3nddy/kelompok4-mopad-swin-t-classification.git
cd kelompok4-mopad-swin-t-classification
uv sync                       # pasang .venv (torch CUDA 12.8) sesuai uv.lock
uv run python -c "import torch; print(torch.cuda.is_available())"   # cek GPU

uv run python -m src.audit        # laporan audit -> outputs/reports/audit_*.md
uv run python -m src.split        # manifest split per pohon -> outputs/splits/
uv run python -m src.split --cek  # verifikasi: tidak ada pohon lintas split
uv run python -m src.preprocess   # crop RoI 224x224 -> dataset/processed/
uv run python -m src.preprocess --cek
uv run python -m src.eda          # grafik -> outputs/figures/, tabel -> outputs/reports/

# latih lima konfigurasi (lihat outputs/reports/eksperimen_perbandingan.md)
uv run python -m src.train --skema head   --nama r1_head
uv run python -m src.train --skema all    --nama r2_all
uv run python -m src.train --skema stage4 --lr 5e-5 --nama r3_stage4
uv run python -m src.train --skema all    --weighted-loss --nama r4_wloss
uv run python -m src.train --skema all    --sampler       --nama r5_sampler

# evaluasi test set untuk angka final (TTA flip horizontal)
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama final --tta

# eksperimen lanjutan (lihat outputs/reports/eksperimen_*.md)
uv run python -m src.train --skema all --sampler --seed 43 --nama r6_seed43
uv run python -m src.ensemble --ckpt outputs/models/r5_sampler.pt outputs/models/r6_seed43.pt --rinci

# ablasi augmentasi (lihat notebooks/00 Bagian 10b)
uv run python -m src.train --skema all --sampler --aug tanpa  --nama r_aug_tanpa
uv run python -m src.train --skema all --sampler --aug sedang --nama r_aug_sedang
uv run python -m src.train --skema all --sampler --aug kuat   --nama r_aug_kuat
uv run python -m src.train --skema all --sampler --aug sedang --jitter tanpa  --nama r_jit_tanpa
uv run python -m src.train --skema all --sampler --aug sedang --jitter ringan --nama r_jit_ringan

# ulang dua kandidat teratas dengan seed lain
uv run python -m src.train --skema all --sampler --aug kuat --seed 43 --nama r_aug_kuat_s43

# tahap decoupled: backbone beku, head dilatih ulang pada subset seimbang
uv run python -m src.train --decoupled-dari outputs/models/r5_sampler.pt --nama r_decoupled

# evaluasi di validation (untuk studi sensitivitas TTA / ablasi)
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama val_tanpa_tta --split val
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama val_tta_h --split val --tta
```

Dataset harus ada di `dataset/raw/MOPAD/` (`train2017/`, `val2017/`, `annotations/`).
Unduhan otomatisnya dilakukan notebook Colab; di laptop, ambil folder yang sama dari
[Drive MOPAD Site 2](https://drive.google.com/drive/folders/17I8HVrGo812vpMdD2EKrkdw_61NVrUfb).

> ℹ️ Checkpoint pembanding (`r1`–`r4`, `r6`, `r7`) tidak disimpan di repo (masing-masing ±106 MB).
> `*.pt` di-ignore Git; hanya model final yang dipakai API dan Colab.
> Checkpoint ablasi (`r_aug_*`, `r_jit_*`, `r_decoupled*`) juga hanya ada di mesin lokal.

---

## 🌐 Aplikasi (backend + frontend)

| Bagian | Teknologi | Perintah |
|---|---|---|
| Backend (API) | FastAPI + PyTorch | `uv run uvicorn backend.main:app --reload --port 8000` |
| Frontend (UI) | Next.js 16 + Tailwind, Bun | `cd frontend && bun install && bun dev` |

Dokumentasi interaktif API: <http://127.0.0.1:8000/docs>

| Method | Path | Fungsi |
|---|---|---|
| GET | `/api/health` | Status server, checkpoint aktif, perangkat, daftar kelas |
| GET | `/api/models` | Daftar checkpoint `.pt` di `outputs/models/` |
| POST | `/api/models/aktif` | Ganti checkpoint, body `{"nama": "r5_sampler.pt"}` |
| POST | `/api/predict` | Unggah satu crop pohon, dapat kelas + probabilitas |

> ⚠️ API menerima **crop satu pohon**. Tile penuh 1024×1024 berisi puluhan pohon akan
> hampir selalu diprediksi Healthy. Frontend menyediakan alat potong (`crop-box.tsx`).

---

## 📁 Struktur repo

```
├── src/                 # semua logika (dipanggil notebook & CLI)
│   ├── audit.py         # audit konsistensi COCO
│   ├── split.py         # split per pohon unik (anti-leakage)
│   ├── preprocess.py    # crop RoI + resize 224
│   ├── eda.py           # grafik & tabel EDA
│   ├── dataset.py       # Dataset, transformasi, 3 preset augmentasi, DataLoader, sampler
│   ├── model.py         # Swin-T pretrained + head 4 kelas + skema freeze
│   ├── train.py         # loop latih, early stop, checkpoint, tahap decoupled
│   ├── evaluate.py      # metrik, confusion matrix, laporan per kelas, --split val/test
│   ├── inference.py     # prediksi TTA (dipakai evaluasi & API)
│   └── ensemble.py      # rata-rata softmax antar-seed (eksperimen, tidak dipakai)
├── notebooks/           # tipis: memanggil src/, semua sudah dieksekusi
│   ├── 00_alur_lengkap_colab.ipynb  # pipeline penuh dari nol (Colab/T4), termasuk Bagian 10b
│   ├── 01_audit_split_eda.ipynb     # audit -> split -> crop -> EDA
│   ├── 02_pelatihan.ipynb           # 5 eksperimen + kurva + justifikasi
│   └── 03_evaluasi.ipynb            # test set, confusion matrix, diskusi
├── backend/             # API FastAPI (POST /api/predict)
├── frontend/            # UI Next.js (unggah + potong crop + hasil)
├── docs/PRD.md          # spesifikasi kebutuhan
├── laporan/
│   ├── LAPORAN.md       # laporan proyek
│   └── SLIDE.md         # slide presentasi 15 menit + tanya jawab
├── outputs/
│   ├── models/          # checkpoint (.pt, tidak di-commit)
│   ├── reports/         # metrik, JSON, CSV riwayat per run
│   ├── figures/         # grafik EDA, kurva latih, confusion matrix
│   └── splits/          # manifest split_train/val/test.csv
└── dataset/             # dataset/raw (Citra MOPAD) & dataset/processed (crop), tidak di-commit
```

### Peta modul `src/`

| Ingin tahu… | Buka |
|---|---|
| Kenapa split per pohon, bukan per gambar | `src/split.py` (docstring) |
| Bagaimana crop + padding dihitung | `src/preprocess.py` |
| Operasi augmentasi yang dipakai | `src/dataset.py` (`preset_augmentasi`, `transform_train`, `transform_eval`) |
| Skema freeze/unfreeze | `src/model.py` (`_atur_pembekuan`) |
| Urutan langkah latih & kapan checkpoint disimpan | `src/train.py` (`latih_satu_epoch`, `latih`) |
| Tahap decoupled | `src/train.py` (`subset_seimbang`, `latih_decoupled`) |
| Arti macro/weighted F1 | `src/evaluate.py` (`hitung_metrik`) |
| Evaluasi validation vs test | `src/evaluate.py` (`evaluasi(..., split=)`) |
| TTA & mapping indeks → kelas | `src/inference.py` (`prediksi_tta`) |

---

## 🧠 Hal penting yang sering ditanyakan

<details>
<summary><b>Kenapa split per pohon, bukan per gambar?</b></summary>

Tile MOPAD dipotong dari ortomosaik yang sama dan saling bergeser hanya 1–4 piksel.
Kalau dibagi per tile secara acak, tile "train" dan "test" bisa berisi hampir gambar yang sama →
model hafal, skor palsu tinggi. Buktinya: 99,4% pohon di val resmi MOPAD juga muncul di train.
Lihat `src/split.py`.
</details>

<details>
<summary><b>Kenapa pakai F1 macro, bukan akurasi?</b></summary>

Data timpang 487,5 : 1. Menebak "Healthy" untuk semua input sudah memberi akurasi ~82%.
F1 macro memberi bobot sama untuk tiap kelas, sehingga kelas langka (Yellowish, Dead) ikut dinilai.
</details>

<details>
<summary><b>Kenapa checkpoint dipilih dari validation, bukan test?</b></summary>

Test set adalah "uji akhir". Pemilihan model (skema, LR, penanganan imbalance, checkpoint)
selalu memakai validation. Catatan jujur: empat run pembanding dan R5 tanpa TTA juga pernah
dievaluasi di test atas permintaan tim (`outputs/reports/eksperimen_test.md`), sehingga test
tidak sepenuhnya netral. Kalau test dipakai memilih, angka test tidak lagi menggambarkan
kemampuan model pada data baru. Lihat `src/train.py` (`latih`).
</details>

<details>
<summary><b>Apakah bobot ImageNet benar-benar terpakai?</b></summary>

Ya. Verifikasi: 183 dari 185 layer identik byte-per-byte dengan
`Swin_T_Weights.IMAGENET1K_V1`; hanya `head.weight` dan `head.bias` berbeda (karena head baru
berukuran 4×768). Lihat `src/model.py` dan `notebooks/02_pelatihan.ipynb`.
</details>

<details>
<summary><b>Apa bedanya weighted loss dan weighted sampler?</b></summary>

- **Weighted loss** mengubah besarnya hukuman: salah menebak kelas langka dihukum lebih berat.
- **Weighted sampler** mengubah data yang diambil tiap batch: kelas langka muncul sesering kelas mayoritas.

Keduanya diuji (`r4_wloss` vs `r5_sampler`); hasilnya sampler dipilih karena F1 val lebih tinggi
tanpa kehilangan akurasi.
</details>

<details>
<summary><b>Kenapa angka saya berbeda sedikit dari laporan?</b></summary>

GPU berbeda (Colab T4 vs RTX 4050) dan sebagian operasi GPU tidak deterministik penuh
(`cudnn.deterministic` tidak diset). Selisih orde 0,005–0,01 itu normal. Yang harus tetap sama:
pola confusion matrix (Healthy ↔ Smallish terbanyak) dan urutan peringkat run.
</details>

---

## 🔁 Reproducibility

- **Seed:** 42 untuk split dan pelatihan (Python, NumPy, PyTorch, CUDA).
  Ablasi `kuat` dan `jit_ringan` diulang dengan seed 43 dan 44.
- **Versi:** dikunci `pyproject.toml` + `uv.lock` (torch 2.11.0+cu128 saat pengujian).
- **Split:** manifest disimpan di `outputs/splits/` sehingga bisa diperiksa (`python -m src.split --cek`).
  Terverifikasi: 5.077 pohon, 0 `pohon_id` lintas split, 0 crop MD5 identik lintas split.
- **Riwayat latih:** `outputs/reports/hist_*.csv` dan `run_*.json` per run.
  `run_*.json` mencatat `aug`, `jitter`, `seed`, dan `epoch_terbaik`.

---

## ⚠️ Keterbatasan yang perlu diketahui

1. **4 kelas, bukan 5** — Mismanaged tidak ada di rilis data (lihat bagian Dataset).
   Butir rubrik "head 5 kelas" karenanya tidak terpenuhi; perlu keputusan dosen.
2. **Kelas langka tidak akurat diukur** — Yellowish hanya 8 dan Dead 2 sampel di test set.
   Satu sampel Dead menggeser F1 macro sekitar 0,25.
3. **Hanya tiga ortomosaik** — generalisasi ke kebun/kamera lain belum diuji.
4. **Tumpang tindih piksel antar split** — split per pohon mencegah satu pohon masuk dua split,
   tetapi crop pohon berbeda berbagi sebagian piksel. Terukur: **77% crop test berasal dari
   tile yang juga dipakai train**; overlap dengan crop train terdekat median 20,4%, maks 47,1%.
   Ini sifat dataset, tetapi membuat angka test optimistis.
5. **Test set dipakai lebih dari sekali** — 4 run pembanding + R5 tanpa TTA + final TTA
   (6 evaluasi). Pemilihan model tetap di validation, tetapi test tidak sepenuhnya netral.
6. **Hanya crop satu pohon** — model tidak dirancang menerima tile penuh.
7. **Belum bit-reproducible** — `cudnn.deterministic` tidak diset; GPU berbeda bisa
   menggeser angka orde 0,005–0,01.

---

## 📄 Menulis kode di proyek ini

- Semua kode Python ditulis dengan docstring dan komentar berbahasa Indonesia.
- Path relatif selalu dihitung dari `src/config.py` (`ROOT`), jangan menulis path absolut laptop.
- Modul baru diawali docstring: apa yang dilakukan, cara menjalankan (`python -m src.nama_modul`).
- Notebook harus tipis: panggil fungsi dari `src/`, tampilkan hasil, jangan menyalin logika.

---

## 📚 Luaran & dokumen lain

| Dokumen | Isi |
|---|---|
| [`laporan/LAPORAN.md`](laporan/LAPORAN.md) | Laporan proyek lengkap (termasuk §8.4 ablasi, §8.5 decoupled, §10.4 TTA) |
| [`laporan/SLIDE.md`](laporan/SLIDE.md) | Slide presentasi 15 menit + bahan tanya jawab |
| [`docs/PRD.md`](docs/PRD.md) | Spesifikasi kebutuhan (FR/NFR) |
| [`outputs/reports/`](outputs/reports) | Semua metrik, riwayat latih, tabel eksperimen |
| [`outputs/reports/eksperimen_aug.md`](outputs/reports/eksperimen_aug.md) | Ablasi augmentasi + jitter (3 seed) |
| [`outputs/reports/eksperimen_decoupled.md`](outputs/reports/eksperimen_decoupled.md) | Tahap decoupled (hasil negatif) |
| [`outputs/reports/eksperimen_tta.md`](outputs/reports/eksperimen_tta.md) | Sensitivitas TTA + dekomposisi per kelas |
| [`backend/README.md`](backend/README.md) | Detail API |

Luaran tugas: laporan (maks. 20 halaman isi, Cambria 12, spasi 1,5, A4), kode program
(notebook/script), dan slide presentasi.

> Status luaran: laporan masih `.md` (belum `.docx`/`.pdf` berformat resmi); slide
> masih `.md` (belum `.pptx`). Konversi format belum dikerjakan.
