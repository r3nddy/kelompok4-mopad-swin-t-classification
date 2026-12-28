# Evaluasi Validasi Set — val_r_aug_kuat

Checkpoint: `outputs\models\r_aug_kuat.pt`  
Skema unfreeze: `all` · epoch terbaik: 16 (val F1 macro 0.7880)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9661 |
| Precision macro | 0.8349 |
| Recall macro | 0.7789 |
| **F1 macro** | **0.7880** |
| Precision weighted | 0.9668 |
| Recall weighted | 0.9661 |
| F1 weighted | 0.9662 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9809 | 0.9825 | 0.9817 |
| Smallish | 125 | 0.9268 | 0.9120 | 0.9194 |
| Yellowish | 8 | 0.6667 | 0.7500 | 0.7059 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.6000 | 0.7500 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r_aug_kuat.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.