# Evaluasi Validasi Set — val_r_decoupled_tanpa

Checkpoint: `outputs\models\r_decoupled_tanpa.pt`  
Skema unfreeze: `head` · epoch terbaik: 5 (val F1 macro 0.7957)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9634 |
| Precision macro | 0.8402 |
| Recall macro | 0.7898 |
| **F1 macro** | **0.7957** |
| Precision weighted | 0.9680 |
| Recall weighted | 0.9634 |
| F1 weighted | 0.9645 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9967 | 0.9649 | 0.9806 |
| Smallish | 125 | 0.8542 | 0.9840 | 0.9145 |
| Yellowish | 8 | 0.6000 | 0.7500 | 0.6667 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.7500 | 0.7500 | 0.7500 |

![Confusion matrix](../figures/eval_cm_val_r_decoupled_tanpa.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.