# Evaluasi Validasi Set — val_r_jit_ringan

Checkpoint: `outputs\models\r_jit_ringan.pt`  
Skema unfreeze: `all` · epoch terbaik: 9 (val F1 macro 0.8116)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9606 |
| Precision macro | 0.8578 |
| Recall macro | 0.8230 |
| **F1 macro** | **0.8116** |
| Precision weighted | 0.9653 |
| Recall weighted | 0.9606 |
| F1 weighted | 0.9619 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9918 | 0.9649 | 0.9782 |
| Smallish | 125 | 0.8561 | 0.9520 | 0.9015 |
| Yellowish | 8 | 0.5833 | 0.8750 | 0.7000 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r_jit_ringan.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.