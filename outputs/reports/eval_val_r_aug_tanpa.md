# Evaluasi Validasi Set — val_r_aug_tanpa

Checkpoint: `outputs\models\r_aug_tanpa.pt`  
Skema unfreeze: `all` · epoch terbaik: 5 (val F1 macro 0.7355)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9488 |
| Precision macro | 0.8241 |
| Recall macro | 0.6960 |
| **F1 macro** | **0.7355** |
| Precision weighted | 0.9527 |
| Recall weighted | 0.9488 |
| F1 weighted | 0.9493 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9868 | 0.9569 | 0.9717 |
| Smallish | 125 | 0.8095 | 0.9520 | 0.8750 |
| Yellowish | 8 | 0.5000 | 0.3750 | 0.4286 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r_aug_tanpa.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.