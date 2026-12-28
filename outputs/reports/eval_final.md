# Evaluasi Test Set — final

Checkpoint: `outputs\models\r5_sampler.pt`  
Skema unfreeze: `all` · epoch terbaik: 18 (val F1 macro 0.7947)  
Split: `test`  
TTA: flip horizontal (rata-rata 2 pandangan)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9648 |
| Precision macro | 0.7260 |
| Recall macro | 0.7542 |
| **F1 macro** | **0.7247** |
| Precision weighted | 0.9643 |
| Recall weighted | 0.9648 |
| F1 weighted | 0.9642 |
| Jumlah sampel test | 766 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9809 | 0.9841 | 0.9825 |
| Smallish | 125 | 0.9268 | 0.9120 | 0.9194 |
| Yellowish | 8 | 0.5556 | 0.6250 | 0.5882 |
| Dead | 2 | 0.6667 | 1.0000 | 0.8000 |
| Mismanaged | 4 | 0.5000 | 0.2500 | 0.3333 |

![Confusion matrix](../figures/eval_cm_final.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Hasil test dibaca sebagai laporan final. Model dipilih dari validation,
  tetapi test juga pernah dipakai untuk membandingkan run pembanding, jadi
  test tidak sepenuhnya netral.