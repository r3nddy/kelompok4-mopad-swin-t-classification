# Evaluasi Validasi Set — val_r_jit_tanpa

Checkpoint: `outputs\models\r_jit_tanpa.pt`  
Skema unfreeze: `all` · epoch terbaik: 4 (val F1 macro 0.7814)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9672 |
| Precision macro | 0.8510 |
| Recall macro | 0.7569 |
| **F1 macro** | **0.7814** |
| Precision weighted | 0.9685 |
| Recall weighted | 0.9672 |
| F1 weighted | 0.9675 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9840 | 0.9825 | 0.9832 |
| Smallish | 125 | 0.9200 | 0.9200 | 0.9200 |
| Yellowish | 8 | 0.5000 | 0.6250 | 0.5556 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r_jit_tanpa.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.