# Evaluasi Test Set — test_r3_stage4

Checkpoint: `outputs\models\r3_stage4.pt`  
Skema unfreeze: `stage4` · epoch terbaik: 6 (val F1 macro 0.5278)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9554 |
| Precision macro | 0.5844 |
| Recall macro | 0.5005 |
| **F1 macro** | **0.5142** |
| Precision weighted | 0.9498 |
| Recall weighted | 0.9554 |
| F1 weighted | 0.9514 |
| Jumlah sampel test | 762 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9762 | 0.9809 | 0.9785 |
| Smallish | 125 | 0.8615 | 0.8960 | 0.8784 |
| Yellowish | 8 | 0.5000 | 0.1250 | 0.2000 |
| Dead | 2 | 0.0000 | 0.0000 | 0.0000 |

![Confusion matrix](../figures/eval_cm_test_r3_stage4.png)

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