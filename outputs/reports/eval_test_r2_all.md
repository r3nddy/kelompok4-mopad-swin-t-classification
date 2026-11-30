# Evaluasi Test Set — test_r2_all

Checkpoint: `outputs\models\r2_all.pt`  
Skema unfreeze: `all` · epoch terbaik: 9 (val F1 macro 0.7530)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9685 |
| Precision macro | 0.8826 |
| Recall macro | 0.8138 |
| **F1 macro** | **0.8413** |
| Precision weighted | 0.9668 |
| Recall weighted | 0.9685 |
| F1 weighted | 0.9671 |
| Jumlah sampel test | 762 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9734 | 0.9920 | 0.9826 |
| Smallish | 125 | 0.9569 | 0.8880 | 0.9212 |
| Yellowish | 8 | 0.6000 | 0.3750 | 0.4615 |
| Dead | 2 | 1.0000 | 1.0000 | 1.0000 |

![Confusion matrix](../figures/eval_cm_test_r2_all.png)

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