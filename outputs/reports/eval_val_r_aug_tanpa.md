# Evaluasi Validasi Set — val_r_aug_tanpa

Checkpoint: `outputs\models\r_aug_tanpa.pt`  
Skema unfreeze: `all` · epoch terbaik: 7 (val F1 macro 0.7677)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9621 |
| Precision macro | 0.9069 |
| Recall macro | 0.6959 |
| **F1 macro** | **0.7677** |
| Precision weighted | 0.9619 |
| Recall weighted | 0.9621 |
| F1 weighted | 0.9610 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9703 | 0.9904 | 0.9803 |
| Smallish | 125 | 0.9391 | 0.8640 | 0.9000 |
| Yellowish | 8 | 0.6250 | 0.6250 | 0.6250 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 1.0000 | 0.5000 | 0.6667 |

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