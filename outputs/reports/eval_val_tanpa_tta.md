# Evaluasi Validasi Set — val_tanpa_tta

Checkpoint: `outputs\models\r5_sampler.pt`  
Skema unfreeze: `all` · epoch terbaik: 18 (val F1 macro 0.7947)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9700 |
| Precision macro | 0.8126 |
| Recall macro | 0.7850 |
| **F1 macro** | **0.7947** |
| Precision weighted | 0.9709 |
| Recall weighted | 0.9700 |
| F1 weighted | 0.9703 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9887 | 0.9809 | 0.9848 |
| Smallish | 125 | 0.9077 | 0.9440 | 0.9255 |
| Yellowish | 8 | 0.6667 | 0.7500 | 0.7059 |
| Dead | 2 | 0.5000 | 0.5000 | 0.5000 |
| Mismanaged | 4 | 1.0000 | 0.7500 | 0.8571 |

![Confusion matrix](../figures/eval_cm_val_tanpa_tta.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.