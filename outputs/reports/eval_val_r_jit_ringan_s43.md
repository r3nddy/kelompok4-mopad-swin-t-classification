# Evaluasi Validasi Set — val_r_jit_ringan_s43

Checkpoint: `outputs\models\r_jit_ringan_s43.pt`  
Skema unfreeze: `all` · epoch terbaik: 7 (val F1 macro 0.8240)  
Split: `val`  
TTA: tidak dipakai

## Metrik keseluruhan (FR-23)

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.9633 |
| Precision macro | 0.7590 |
| Recall macro | 0.9191 |
| **F1 macro** | **0.8240** |
| Precision weighted | 0.9681 |
| Recall weighted | 0.9633 |
| F1 weighted | 0.9649 |
| Jumlah sampel val | 762 |

## Per kelas (FR-24)

| Kelas | n val | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0.9934 | 0.9665 | 0.9798 |
| Smallish | 125 | 0.8759 | 0.9600 | 0.9160 |
| Yellowish | 8 | 0.5000 | 0.7500 | 0.6000 |
| Dead | 2 | 0.6667 | 1.0000 | 0.8000 |

![Confusion matrix](../figures/eval_cm_val_r_jit_ringan_s43.png)

## Catatan pembacaan

- F1 macro memberi bobot sama per kelas, sehingga kelas langka (Dead,
  Yellowish) tidak tenggelam oleh Healthy yang menguasai data.
- F1 weighted mengikuti proporsi sampel; selisih besar antara macro dan
  weighted menandakan performa kelas minoritas jauh di bawah mayoritas.
- Kelas dengan `n` kecil harus dibaca bersama n-nya; satu kesalahan
  menggeser F1 secara besar.
- Ini evaluasi **validation**, bukan test. Dipakai hanya untuk studi
  sensitivitas (mis. TTA) dan tidak boleh dipakai memilih model lagi.