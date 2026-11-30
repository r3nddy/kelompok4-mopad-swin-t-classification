# Evaluasi Test Set — final

Checkpoint: `outputs\models\r5_sampler.pt`  
Skema unfreeze: `all` · epoch terbaik: 6 (val F1 macro 0.7793)  
TTA: flip horizontal (rata-rata 2 pandangan)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9685 |
| Precision macro | 0.8642 |
| Recall macro | 0.9127 |
| **F1 macro** | **0.8844** |
| Precision weighted | 0.9702 |
| Recall weighted | 0.9685 |
| F1 weighted | 0.9692 |
| Jumlah sampel test | 762 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9840 | 0.9809 | 0.9824 |
| Smallish | 125 | 0.9274 | 0.9200 | 0.9237 |
| Yellowish | 8 | 0.5455 | 0.7500 | 0.6316 |
| Dead | 2 | 1.0000 | 1.0000 | 1.0000 |

![Confusion matrix](../figures/eval_cm_final.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n test` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Model dipilih dari validation; test dipakai untuk angka final. Run pembanding
  (R1-R4) dan R5 tanpa TTA juga pernah dievaluasi di test, jadi test tidak
  sepenuhnya netral.