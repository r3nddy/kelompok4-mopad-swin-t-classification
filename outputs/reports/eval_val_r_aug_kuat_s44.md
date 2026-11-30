# Evaluasi Validasi Set — val_r_aug_kuat_s44

Checkpoint: `outputs\models\r_aug_kuat_s44.pt`  
Skema unfreeze: `all` · epoch terbaik: 3 (val F1 macro 0.8193)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9606 |
| Precision macro | 0.8377 |
| Recall macro | 0.8034 |
| **F1 macro** | **0.8193** |
| Precision weighted | 0.9597 |
| Recall weighted | 0.9606 |
| F1 weighted | 0.9595 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9673 | 0.9904 | 0.9787 |
| Smallish | 125 | 0.9550 | 0.8480 | 0.8983 |
| Yellowish | 8 | 0.4286 | 0.3750 | 0.4000 |
| Dead | 2 | 1.0000 | 1.0000 | 1.0000 |

![Confusion matrix](../figures/eval_cm_val_r_aug_kuat_s44.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.