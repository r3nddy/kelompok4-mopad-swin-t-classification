# Evaluasi Test Set — final

Checkpoint: `outputs\models\r5_sampler.pt`  
Skema unfreeze: `all` · epoch terbaik: 6 (val F1 macro 0.7793)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9659 |
| Precision macro | 0.8523 |
| Recall macro | 0.9103 |
| **F1 macro** | **0.8750** |
| Precision weighted | 0.9683 |
| Recall weighted | 0.9659 |
| F1 weighted | 0.9668 |
| Jumlah sampel test | 762 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9824 | 0.9793 | 0.9808 |
| Smallish | 125 | 0.9268 | 0.9120 | 0.9194 |
| Yellowish | 8 | 0.5000 | 0.7500 | 0.6000 |
| Dead | 2 | 1.0000 | 1.0000 | 1.0000 |

![Confusion matrix](../figures/eval_cm_final.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n test` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Test set dipakai sekali, setelah konfigurasi dipilih di validation set.