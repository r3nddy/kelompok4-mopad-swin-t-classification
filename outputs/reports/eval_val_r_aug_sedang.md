# Evaluasi Validasi Set — val_r_aug_sedang

Checkpoint: `outputs\models\r_aug_sedang.pt`  
Skema unfreeze: `all` · epoch terbaik: 6 (val F1 macro 0.7793)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9646 |
| Precision macro | 0.8462 |
| Recall macro | 0.7577 |
| **F1 macro** | **0.7793** |
| Precision weighted | 0.9663 |
| Recall weighted | 0.9646 |
| F1 weighted | 0.9651 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9855 | 0.9777 | 0.9816 |
| Smallish | 125 | 0.8992 | 0.9280 | 0.9134 |
| Yellowish | 8 | 0.5000 | 0.6250 | 0.5556 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r_aug_sedang.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.