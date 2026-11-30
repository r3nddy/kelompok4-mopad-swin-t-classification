# Evaluasi Test Set — test_r4_wloss

Checkpoint: `outputs\models\r4_wloss.pt`  
Skema unfreeze: `all` · epoch terbaik: 15 (val F1 macro 0.7537)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9672 |
| Precision macro | 0.8972 |
| Recall macro | 0.9416 |
| **F1 macro** | **0.9169** |
| Precision weighted | 0.9680 |
| Recall weighted | 0.9672 |
| F1 weighted | 0.9675 |
| Jumlah sampel test | 762 |

## Per kelas (FR-24)

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9840 | 0.9793 | 0.9816 |
| Smallish | 125 | 0.9048 | 0.9120 | 0.9084 |
| Yellowish | 8 | 0.7000 | 0.8750 | 0.7778 |
| Dead | 2 | 1.0000 | 1.0000 | 1.0000 |

![Confusion matrix](../figures/eval_cm_test_r4_wloss.png)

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