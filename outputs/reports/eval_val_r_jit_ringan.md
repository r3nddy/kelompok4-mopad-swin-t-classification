# Evaluasi Validasi Set — val_r_jit_ringan

Checkpoint: `outputs\models\r_jit_ringan.pt`  
Skema unfreeze: `all` · epoch terbaik: 16 (val F1 macro 0.8146)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9687 |
| Precision macro | 0.8817 |
| Recall macro | 0.7808 |
| **F1 macro** | **0.8146** |
| Precision weighted | 0.9686 |
| Recall weighted | 0.9687 |
| F1 weighted | 0.9684 |
| Jumlah sampel val | 766 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9809 | 0.9841 | 0.9825 |
| Smallish | 125 | 0.9274 | 0.9200 | 0.9237 |
| Yellowish | 8 | 0.7500 | 0.7500 | 0.7500 |
| Dead | 2 | 1.0000 | 0.5000 | 0.6667 |
| Mismanaged | 4 | 0.7500 | 0.7500 | 0.7500 |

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