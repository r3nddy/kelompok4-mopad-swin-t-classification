# Evaluasi Validasi Set — val_r_aug_kuat

Checkpoint: `outputs\models\r_aug_kuat.pt`  
Skema unfreeze: `all` · epoch terbaik: 5 (val F1 macro 0.8155)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9646 |
| Precision macro | 0.8580 |
| Recall macro | 0.8502 |
| **F1 macro** | **0.8155** |
| Precision weighted | 0.9689 |
| Recall weighted | 0.9646 |
| F1 weighted | 0.9657 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9855 | 0.9729 | 0.9791 |
| Smallish | 125 | 0.9134 | 0.9280 | 0.9206 |
| Yellowish | 8 | 0.5333 | 1.0000 | 0.6957 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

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