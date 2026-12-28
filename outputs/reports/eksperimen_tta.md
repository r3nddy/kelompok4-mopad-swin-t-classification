# Sensitivitas TTA Flip Horizontal — 5 Kelas (3 Seed)

Pengukuran dilakukan pada **validation set (766 pohon)** untuk konfigurasi baseline
`r5_sampler` (`skema=all`, `lr=1e-4`, `sampler=True`, `aug=sedang`, `jitter=penuh`)
yang dilatih dengan seed 42, 43, dan 44.

## Ringkasan 3 Seed (validation)

| Seed | Run | Tanpa TTA (F1-macro) | Dengan TTA flip-H | Selisih | Akurasi (tanpa / TTA) |
|---|---|---:|---:|---:|---:|
| 42 | `r5_sampler` | 0,7947 | 0,8065 | +0,0118 | 0,9700 / 0,9700 |
| 43 | `r6_seed43` | 0,8045 | 0,7680 | −0,0365 | 0,9674 / 0,9661 |
| 44 | `r7_seed44` | 0,7660 | 0,7754 | +0,0094 | 0,9661 / 0,9700 |
| **Rata-rata ± sd** | — | **0,7884 ± 0,0200** | **0,7833 ± 0,0204** | **−0,0051 ± 0,0272** | — |

## Dekomposisi per Kelas — Seed 42 (`r5_sampler`, validation)

| Kelas | n | F1 tanpa TTA | F1 dengan TTA | Selisih | Andil ke macro-F1 |
|---|---:|---:|---:|---:|---:|
| Healthy | 627 | 0,9848 | 0,9848 | 0,0000 | 0,0000 |
| Smallish | 125 | 0,9255 | 0,9249 | −0,0006 | −0,0001 |
| Yellowish | 8 | 0,7059 | 0,7059 | 0,0000 | 0,0000 |
| Dead | 2 | 0,5000 | 0,6667 | +0,1667 | +0,0333 |
| Mismanaged | 4 | 0,8571 | 0,7500 | −0,1071 | −0,0214 |

Pada seed 42, recall `Dead` (1/2), `Mismanaged` (3/4), dan `Yellowish` (6/8) tidak
berubah; selisih +0,0118 berasal dari pergeseran false positive (1 `Mismanaged→Dead`
menjadi `Mismanaged→Yellowish`, dan 1 `Healthy→Yellowish` menjadi `Healthy→Mismanaged`).

Pada seed 43, TTA flip-H justru menurunkan F1-macro sebesar **−0,0365** karena F1
`Mismanaged` turun dari 0,7500 menjadi 0,5714 (n = 4). Secara rata-rata antar-seed,
TTA flip-H **tidak memberikan keuntungan bersih** (−0,0051 ± 0,0272).

Sumber: `outputs/reports/eval_val_{tanpa_tta,tta_h,r6_tanpa_tta,r6_tta_h,r7_tanpa_tta,r7_tta_h}.json`.
