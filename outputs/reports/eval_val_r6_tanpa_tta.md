# Evaluasi Validasi Set — val_r6_tanpa_tta

Checkpoint: `outputs\models\r6_seed43.pt`  
Skema unfreeze: `all` · epoch terbaik: 12 (val F1 macro 0.8045)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9674 |
| Precision macro | 0.8440 |
| Recall macro | 0.8103 |
| **F1 macro** | **0.8045** |
| Precision weighted | 0.9705 |
| Recall weighted | 0.9674 |
| F1 weighted | 0.9682 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9919 | 0.9745 | 0.9831 |
| Smallish | 125 | 0.8947 | 0.9520 | 0.9225 |
| Yellowish | 8 | 0.5833 | 0.8750 | 0.7000 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.7500 | 0.7500 | 0.7500 |

![Confusion matrix](../figures/eval_cm_val_r6_tanpa_tta.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.