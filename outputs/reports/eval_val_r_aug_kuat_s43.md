# Evaluasi Validasi Set — val_r_aug_kuat_s43

Checkpoint: `outputs\models\r_aug_kuat_s43.pt`  
Skema unfreeze: `all` · epoch terbaik: 4 (val F1 macro 0.8701)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9501 |
| Precision macro | 0.9082 |
| Recall macro | 0.8411 |
| **F1 macro** | **0.8701** |
| Precision weighted | 0.9505 |
| Recall weighted | 0.9501 |
| F1 weighted | 0.9475 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9498 | 0.9952 | 0.9720 |
| Smallish | 125 | 0.9688 | 0.7440 | 0.8416 |
| Yellowish | 8 | 0.7143 | 0.6250 | 0.6667 |
| Dead | 2 | 1.0000 | 1.0000 | 1.0000 |

![Confusion matrix](../figures/eval_cm_val_r_aug_kuat_s43.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.