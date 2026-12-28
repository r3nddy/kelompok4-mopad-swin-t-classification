# Evaluasi Validasi Set — val_r6_tta_h

Checkpoint: `outputs\models\r6_seed43.pt`  
Skema unfreeze: `all` · epoch terbaik: 12 (val F1 macro 0.8045)  
Split: `val`  
TTA: flip horizontal (rata-rata 2 pandangan)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9661 |
| Precision macro | 0.8260 |
| Recall macro | 0.7603 |
| **F1 macro** | **0.7680** |
| Precision weighted | 0.9690 |
| Recall weighted | 0.9661 |
| F1 weighted | 0.9667 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9919 | 0.9745 | 0.9831 |
| Smallish | 125 | 0.8881 | 0.9520 | 0.9189 |
| Yellowish | 8 | 0.5833 | 0.8750 | 0.7000 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.6667 | 0.5000 | 0.5714 |

![Confusion matrix](../figures/eval_cm_val_r6_tta_h.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.