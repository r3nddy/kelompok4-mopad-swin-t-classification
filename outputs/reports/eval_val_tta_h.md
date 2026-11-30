# Evaluasi Validasi Set — val_tta_h

Checkpoint: `outputs\models\r5_sampler.pt`  
Skema unfreeze: `all` · epoch terbaik: 6 (val F1 macro 0.7793)  
Split: `val`  
TTA: flip horizontal (rata-rata 2 pandangan)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9685 |
| Precision macro | 0.8790 |
| Recall macro | 0.8514 |
| **F1 macro** | **0.8329** |
| Precision weighted | 0.9712 |
| Recall weighted | 0.9685 |
| F1 weighted | 0.9691 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9871 | 0.9777 | 0.9824 |
| Smallish | 125 | 0.9134 | 0.9280 | 0.9206 |
| Yellowish | 8 | 0.6154 | 1.0000 | 0.7619 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_tta_h.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.