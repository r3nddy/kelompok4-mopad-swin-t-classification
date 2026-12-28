# Evaluasi Validasi Set — val_r_decoupled

Checkpoint: `outputs\models\r_decoupled.pt`  
Skema unfreeze: `head` · epoch terbaik: 1 (val F1 macro 0.7939)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9687 |
| Precision macro | 0.8103 |
| Recall macro | 0.7859 |
| **F1 macro** | **0.7939** |
| Precision weighted | 0.9701 |
| Recall weighted | 0.9687 |
| F1 weighted | 0.9691 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9903 | 0.9777 | 0.9839 |
| Smallish | 125 | 0.8947 | 0.9520 | 0.9225 |
| Yellowish | 8 | 0.6667 | 0.7500 | 0.7059 |
| Dead | 2 | 0.5000 | 0.5000 | 0.5000 |
| Mismanaged | 4 | 1.0000 | 0.7500 | 0.8571 |

![Confusion matrix](../figures/eval_cm_val_r_decoupled.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.