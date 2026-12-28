# Eksperimen Tahap Decoupled — 5 Kelas

Tahap 2 mengikuti pola *decoupled*: bobot dimuat dari `outputs/models/r5_sampler.pt`,
seluruh backbone dibekukan, lalu hanya head (**3.845 parameter**: 768 × 5 + 5) dilatih
ulang dengan `lr_head = 1e-3` pada **subset train seimbang** yang dibatasi kelas
tersedikit (`Dead` = 6 pohon latih → **6 × 5 = 30 sampel**).

## Hasil (validation set, 766 pohon)

| Run | Aug | Epoch terbaik | Loss train (ep1→akhir) | Loss val (ep1→akhir) | F1-macro val | Akurasi val | Waktu |
|---|---|---:|---:|---:|---:|---:|---:|
| `r5_sampler` (tahap 1) | sedang | 18/20 | 0,0122 | 0,1235 | 0,7947 | 0,9700 | 829,3 s |
| `r_decoupled` | sedang | 1/6 | 0,0356 → 0,0030 | 0,1314 → 0,1806 | 0,7939 | 0,9687 | 24,3 s |
| `r_decoupled_tanpa` | tanpa | 5/10 | 0,0138 → 0,0012 | 0,1306 → 0,2039 | 0,7957 | 0,9634 | 29,6 s |

## F1 per Kelas (validation)

| Run | Healthy (627) | Smallish (125) | Yellowish (8) | Dead (2) | Mismanaged (4) |
|---|---:|---:|---:|---:|---:|
| `r5_sampler` | 0,9848 | 0,9255 | 0,7059 | 0,5000 | 0,8571 |
| `r_decoupled` | 0,9839 | 0,9225 | 0,7059 | 0,5000 | 0,8571 |
| `r_decoupled_tanpa` | 0,9806 | 0,9145 | 0,6667 | 0,6667 | 0,7500 |

## Pembacaan

**Hasilnya negatif.** Pada `r_decoupled`, loss latih anjlok menuju nol (0,0356 → 0,0030)
sementara loss validasi justru naik (0,1314 → 0,1806); checkpoint terbaik berhenti di
epoch 1 (0,7939, sedikit di bawah tahap 1). Pada `r_decoupled_tanpa`, kenaikan tipis
+0,0010 (0,7957) disertai penurunan akurasi (0,9700 → 0,9634) dan kenaikan tajam loss
validasi (0,1306 → 0,2039). Penyebabnya adalah **batas data** (`Dead` hanya 6 pohon
latih sehingga subset seimbang maksimal 30 sampel), sehingga head cepat menghafal.

Sumber: `outputs/reports/run_r_decoupled*.json`, `hist_r_decoupled*.csv`, `eval_val_r_decoupled*.json`.
