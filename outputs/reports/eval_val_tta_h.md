# Evaluasi Validasi Set — val_tta_h

Checkpoint: `outputs\models\r5_sampler.pt`  
Skema unfreeze: `all` · epoch terbaik: 18 (val F1 macro 0.7947)  
Split: `val`  
TTA: flip horizontal (rata-rata 2 pandangan)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9700 |
| Precision macro | 0.8636 |
| Recall macro | 0.7837 |
| **F1 macro** | **0.8065** |
| Precision weighted | 0.9707 |
| Recall weighted | 0.9700 |
| F1 weighted | 0.9701 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9872 | 0.9825 | 0.9848 |
| Smallish | 125 | 0.9141 | 0.9360 | 0.9249 |
| Yellowish | 8 | 0.6667 | 0.7500 | 0.7059 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.7500 | 0.7500 | 0.7500 |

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