# Perbandingan Eksperimen (FR-18, FR-19)

Semua run memakai seed 42, batch 32, weight decay 0.05, AdamW + cosine
schedule, dan pemilihan checkpoint berdasarkan **macro-F1 validation**.
Test set tidak dipakai di tahap ini.

| Run | Konfigurasi | Skema | LR | Imbalance | Epoch terbaik | F1 macro val | Akurasi val | Loss train/val | Waktu |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `r1_head` | Head saja | head | 0.0001 | - | 8/13 | 0.4591 | 0.9462 | 0.1968/0.1988 | 287 s |
| `r2_all` | Semua layer | all | 0.0001 | - | 9/14 | 0.7530 | 0.9711 | 0.0592/0.1041 | 549 s |
| `r3_stage4` | Stage 4 + head | stage4 | 5e-05 | - | 6/11 | 0.5278 | 0.9619 | 0.1071/0.1231 | 292 s |
| `r4_wloss` | Semua layer + weighted loss | all | 0.0001 | weighted loss | 15/20 | 0.7537 | 0.9659 | 0.1006/0.6030 | 765 s |
| `r5_sampler` | Semua layer + weighted sampler | all | 0.0001 | sampler | 6/11 | 0.7793 | 0.9646 | 0.0508/0.1090 | 430 s |

Konfigurasi terbaik: **`r5_sampler`** (Semua layer + weighted sampler), F1 macro val **0.7793**.

## Pembacaan

- **Head saja** (F1 0.459) sudah mencapai akurasi 0.946 tetapi F1 macro
  rendah: model menebak Healthy hampir selalu. Fitur ImageNet memang sudah
  memisahkan tajuk, tetapi head linear tidak cukup untuk kelas minoritas.
- **Semua layer** (0.753) jauh lebih baik dari head saja. Fine-tuning penuh
  mengalahkan skema parsial di data ini.
- **Stage 4 + head** (0.528) di antara keduanya. Melatih 55,9% parameter
  ternyata tidak cukup; blok awal tetap membawa fitur generik yang perlu
  disesuaikan.
- **Weighted loss** (0.754) setara dengan tanpa penanganan imbalance, tapi
  loss validasi naik ke 0.60: bobot besar untuk Dead membuat model ragu.
  Metrik F1 tidak ikut naik, jadi teknik ini tidak memberi keuntungan jelas.
- **Weighted sampler** (0.779) terbaik: setiap batch melihat kelas langka
  sesering kelas mayoritas, sehingga head belajar batas kelas yang lebih
  seimbang tanpa mengubah skala loss.

## Catatan

- **Augmentasi ketujuh run lama.** `run_r1..r7.json` dibuat sebelum ada pilihan
  `--aug`, jadi tidak memuat kunci `aug`/`jitter`. Ketujuhnya memakai
  `transform_train()` (`src/train.py:139` saat itu), yang sekarang setara
  `aug="sedang", jitter="penuh"` (`preset_augmentasi("sedang", "penuh")`
  mengembalikan `transform_train()` apa adanya; dicek oleh `python -m src.dataset`).
  Run baru mencatat kedua kunci itu di JSON. Artefak run lama sengaja tidak diubah.

- Selisih r2 dan r5 (0.753 vs 0.779) kecil dan bisa jadi noise validasi
  (762 sampel, Dead hanya 2). Keduanya dilaporkan; r5 dipilih karena
  metrik pemilihan yang sama (macro-F1) dan tidak ada kerugian akurasi.
- Rentang waktu 287–765 s per run di RTX 4050, batch 32, tanpa AMP-off.
- **Augmentasi ketujuh run ini.** Ketujuhnya dibuat sebelum ada pilihan `--aug`,
  jadi `run_r1..r7.json` tidak memuat kunci `aug`/`jitter`. Semuanya memakai
  `transform_train()` lama, yang sekarang setara `aug="sedang", jitter="penuh"`
  (dijaga oleh `preset_augmentasi("sedang", "penuh")` dan di-assert di
  `python -m src.dataset`). Artefak run lama sengaja tidak diubah.