# Ablasi Augmentasi dan Jitter — 5 Kelas

Konfigurasi tetap sama dengan `r5_sampler` (skema `all`, weighted sampler,
LR 1e-4, batch 32, weight decay 0,05, seed 42). Seluruh penilaian memakai
**validation set (766 pohon)**; test set tidak disentuh.

## Hasil Seed 42

| Run | `--aug` | `--jitter` | Epoch terbaik | F1-macro val | Akurasi val | Loss train/val | Waktu | Δ vs baseline |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `r_aug_tanpa` | tanpa | tanpa | 7/12 | 0,7677 | 0,9621 | 0,0250/0,1508 | 442,4 s | −0,0270 |
| `r_jit_tanpa` | sedang | tanpa | 13/18 | 0,7612 | 0,9595 | 0,0177/0,1764 | 597,6 s | −0,0335 |
| **`r_jit_ringan`** | **sedang** | **ringan (p=0,3)** | **16/20** | **0,8146** | **0,9687** | 0,0097/0,1332 | 769,9 s | **+0,0199** |
| `r5_sampler` (baseline) | sedang | penuh (p=1,0) | 18/20 | 0,7947 | 0,9700 | 0,0122/0,1235 | 829,3 s | 0,0000 |
| `r_aug_kuat` | kuat | ringan (p=0,3) | 16/20 | 0,7880 | 0,9661 | 0,0231/0,1366 | 911,6 s | −0,0067 |

## Dekomposisi F1 per Kelas (validation)

| Run | Healthy (627) | Smallish (125) | Yellowish (8) | Dead (2) | Mismanaged (4) |
|---|---:|---:|---:|---:|---:|
| `r_aug_tanpa` | 0,9803 | 0,9000 | 0,6250 | 0,6667 | 0,6667 |
| `r_jit_tanpa` | 0,9790 | 0,9057 | 0,5882 | 0,6667 | 0,6667 |
| `r_jit_ringan` | 0,9825 | 0,9237 | **0,7500** | 0,6667 | 0,7500 |
| `r5_sampler` | **0,9848** | **0,9255** | 0,7059 | 0,5000 | **0,8571** |
| `r_aug_kuat` | 0,9817 | 0,9194 | 0,7059 | 0,6667 | 0,6667 |

## Pembacaan

- **Menghilangkan augmentasi atau jitter merugikan.** `r_aug_tanpa` (0,7677) dan
  `r_jit_tanpa` (0,7612) sama-sama lebih rendah pada Healthy, Smallish, dan Yellowish.
- **`r_aug_kuat` tidak melampaui baseline pada 5 kelas** (0,7880 vs 0,7947, Δ −0,0067).
- **`r_jit_ringan` meraih skor tertinggi pada seed 42** (0,8146, Δ +0,0199),
  terutama karena F1 Yellowish naik ke 0,7500. Namun selisihnya hampir sama dengan
  simpangan baku 3 seed baseline (**σ = 0,0200**), sehingga belum dapat diklaim
  sebagai keunggulan pasti tanpa pengulangan multi-seed pada `r_jit_ringan`.
- **Model final tetap `r5_sampler`** (`sedang`, jitter penuh) karena evaluasi test
  dilakukan sekali pada konfigurasi awal sebelum ablasi ini dijalankan.

Sumber: `outputs/reports/run_r_aug_*.json`, `run_r_jit_*.json`, `eval_val_r_*.json`.
