# Perbandingan Eksperimen — 5 Kelas (FR-18, FR-19)

Semua run memakai seed 42, batch 32, weight decay 0.05, AdamW + cosine
schedule, `aug="sedang"`, `jitter="penuh"`, dan pemilihan checkpoint
berdasarkan **macro-F1 validation**. Test set tidak dipakai di tahap ini.

| Run | Konfigurasi | Skema | LR | Imbalance | Epoch terbaik | F1 macro val | Akurasi val (terbaik / di epoch) | Loss train/val | Waktu |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `r1_head` | Head saja | head | 0.0001 | - | 12/17 | 0.3737 | 0.9530 / 0.9530 | 0.2115/0.2022 | 457.0 s |
| `r2_all` | Semua layer | all | 0.0001 | - | 8/13 | 0.7238 | 0.9661 / 0.9608 | 0.0921/0.1160 | 521.5 s |
| `r3_stage4` | Stage 4 + head | stage4 | 5e-05 | - | 4/9 | 0.5007 | 0.9621 / 0.9582 | 0.1487/0.1533 | 246.1 s |
| `r4_wloss` | Semua layer + weighted loss | all | 0.0001 | weighted loss | 16/20 | 0.7219 | 0.9595 / 0.9595 | 0.1411/0.4015 | 865.2 s |
| `r5_sampler` | Semua layer + weighted sampler | all | 0.0001 | sampler | 18/20 | **0.7947** | 0.9700 / 0.9700 | 0.0122/0.1235 | 829.3 s |

Konfigurasi terbaik: **`r5_sampler`** (Semua layer + weighted sampler), F1 macro val **0.7947** (tanpa TTA; **0.8065** dengan TTA flip horizontal pada validation).

## Pembanding dengan run 4 kelas sebelumnya (tanpa `Mismanaged`)

| Run | F1 macro val (4 kelas) | F1 macro val (5 kelas) | Selisih |
|---|---:|---:|---:|
| `r1_head` | 0.4591 | 0.3737 | -0.0854 |
| `r2_all` | 0.7530 | 0.7238 | -0.0292 |
| `r3_stage4` | 0.5278 | 0.5007 | -0.0271 |
| `r4_wloss` | 0.7537 | 0.7219 | -0.0318 |
| `r5_sampler` | 0.7793 | **0.7947** | +0.0154 |

*(Test set 5 kelas dievaluasi sekali pada `r5_sampler` + TTA flip-H: akurasi **0.9648**, F1 macro **0.7247**, F1 weighted **0.9642**; pembanding 4 kelas sebelumnya: akurasi 0.9685, F1 macro 0.8844, F1 weighted 0.9692.)*

## Pembacaan

- **Head saja** (`r1_head`, F1 val 0.3737) mencapai akurasi 0.9530 tetapi gagal pada kelas minoritas. Fitur ImageNet beku tidak cukup memisahkan 5 kondisi sawit.
- **Stage 4 + head** (`r3_stage4`, F1 val 0.5007) berada di antara `head` dan `all`.
- **Semua layer tanpa penanganan imbalance** (`r2_all`, F1 val 0.7238) dan **weighted loss** (`r4_wloss`, F1 val 0.7219) hampir setara, dengan loss val `r4_wloss` lebih tinggi (0.4015) karena bobot besar `Dead` (3.383) dan `Mismanaged` (1.068).
- **Weighted sampler** (`r5_sampler`, F1 val **0.7947**) jelas terbaik: +0.0709 di atas `r2_all` sekaligus mencapai akurasi val tertinggi (0.9700).
- **Catatan `Mismanaged` (dipetakan dari `Grass`):** hanya ada 27 pohon unik (19 train / 4 val / 4 test). Pada test set, hanya 1 dari 4 `Mismanaged` terprediksi benar (F1 0.3333; sisanya tersebar ke Healthy, Smallish, dan Yellowish). Ini menurunkan F1 macro test secara tajam dibanding run 4 kelas, sementara `Healthy` (0.9825) dan `Smallish` (0.9194) hampir tidak berubah.
