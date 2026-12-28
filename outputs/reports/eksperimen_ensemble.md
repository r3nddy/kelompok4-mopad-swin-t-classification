# Eksperimen Multi-Seed dan Ensemble — 5 Kelas

Konfigurasi `r5_sampler` (`skema=all`, `lr=1e-4`, `sampler=True`, `aug=sedang`,
`jitter=penuh`) diulang dengan seed 42, 43, dan 44, lalu digabung dengan rata-rata
softmax (dengan TTA flip horizontal) pada **validation set (766 pohon)**.

## Hasil per Seed dan Ensemble (validation, TTA flip-H)

| Model | Epoch terbaik | Akurasi val | F1-macro val | F1-weighted val |
|---|---:|---:|---:|---:|
| `r5_sampler` (seed 42) | 18/20 | 0,9700 | **0,8065** | 0,9701 |
| `r6_seed43` (seed 43) | 12/17 | 0,9661 | 0,7680 | 0,9667 |
| `r7_seed44` (seed 44) | 11/16 | 0,9700 | 0,7754 | 0,9702 |
| **Ensemble 3 seed** | — | **0,9713** | 0,7845 | **0,9718** |

## F1 per Kelas — Ensemble 3 Seed (validation, TTA flip-H)

| Kelas | n val | F1 |
|---|---:|---:|
| Healthy | 627 | 0,9856 |
| Smallish | 125 | 0,9370 |
| Yellowish | 8 | 0,6667 |
| Dead | 2 | 0,6667 |
| Mismanaged | 4 | 0,6667 |

## Pembacaan

Ensemble 3 seed meraih **akurasi validasi tertinggi (0,9713)** dan **F1-weighted tertinggi
(0,9718)**, serta sedikit mengalahkan rata-rata F1-macro tunggal dengan TTA (0,7845 vs
0,7833), tetapi tetap di bawah seed 42 tunggal (0,8065) karena variasi kelas langka.
Simpangan baku antar-seed baseline adalah **σ = 0,0200** (tanpa TTA) dan **σ = 0,0204**
(dengan TTA), sehingga selisih antar-konfigurasi di bawah ~0,02 sulit dibedakan dari noise.

Sumber: `outputs/reports/run_{r5_sampler,r6_seed43,r7_seed44}.json`, `python -m src.ensemble`.
