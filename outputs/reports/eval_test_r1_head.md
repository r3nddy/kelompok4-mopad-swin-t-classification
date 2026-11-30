# Evaluasi Test Set — test_r1_head

Checkpoint: `outputs\models\r1_head.pt`  
Skema unfreeze: `head` · epoch terbaik: 8 (val F1 macro 0.4591)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9475 |
| Precision macro | 0.4546 |
| Recall macro | 0.4624 |
| **F1 macro** | **0.4585** |
| Precision weighted | 0.9353 |
| Recall weighted | 0.9475 |
| F1 weighted | 0.9413 |
| Jumlah sampel test | 762 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9669 | 0.9777 | 0.9722 |
| Smallish | 125 | 0.8516 | 0.8720 | 0.8617 |
| Yellowish | 8 | 0.0000 | 0.0000 | 0.0000 |
| Dead | 2 | 0.0000 | 0.0000 | 0.0000 |

![Confusion matrix](../figures/eval_cm_test_r1_head.png)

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