# Evaluasi Validasi Set — val_r_jit_ringan_s44

Checkpoint: `outputs\models\r_jit_ringan_s44.pt`  
Skema unfreeze: `all` · epoch terbaik: 4 (val F1 macro 0.7794)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9659 |
| Precision macro | 0.8367 |
| Recall macro | 0.7857 |
| **F1 macro** | **0.7794** |
| Precision weighted | 0.9701 |
| Recall weighted | 0.9659 |
| F1 weighted | 0.9673 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9840 | 0.9809 | 0.9824 |
| Smallish | 125 | 0.9344 | 0.9120 | 0.9231 |
| Yellowish | 8 | 0.4286 | 0.7500 | 0.5455 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r_jit_ringan_s44.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.