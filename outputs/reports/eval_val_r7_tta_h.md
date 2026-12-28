# Evaluasi Validasi Set — val_r7_tta_h

Checkpoint: `outputs\models\r7_seed44.pt`  
Skema unfreeze: `all` · epoch terbaik: 11 (val F1 macro 0.7660)  
Split: `val`  
TTA: flip horizontal (rata-rata 2 pandangan)

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9700 |
| Precision macro | 0.8249 |
| Recall macro | 0.7629 |
| **F1 macro** | **0.7754** |
| Precision weighted | 0.9712 |
| Recall weighted | 0.9700 |
| F1 weighted | 0.9702 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9903 | 0.9793 | 0.9848 |
| Smallish | 125 | 0.9091 | 0.9600 | 0.9339 |
| Yellowish | 8 | 0.6250 | 0.6250 | 0.6250 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.6000 | 0.7500 | 0.6667 |

![Confusion matrix](../figures/eval_cm_val_r7_tta_h.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.