# Evaluasi Kelima Checkpoint pada Test Set

> **Catatan metodologi.** Test set awalnya dipakai sekali untuk model terpilih
> (R5, dipilih lewat validation set). Tabel di bawah memakai test set untuk
> membandingkan kelima konfigurasi, atas permintaan tim. Akibatnya test set
> tidak lagi netral: ia kini berperan sebagai validation kedua. Pemilihan
> akhir tetap mengikuti validation set (R5, F1 macro 0,7793), dan hal ini
> dilaporkan apa adanya.
>
> **Catatan TTA.** Tabel di bawah adalah prediksi tanpa TTA, supaya kelima run
> dibandingkan setara. Model final yang dilaporkan (`eval_final.md`) memakai TTA
> flip horizontal: akurasi 0,9685 dan F1 macro 0,8844.

## Metrik keseluruhan

| Run | Konfigurasi | Imbalance | Akurasi | Benar | F1 macro | F1 weighted |
|---|---|---|---:|---:|---:|---:|
| R1 | head saja | — | 0.9475 | 722/762 | 0.4585 | 0.9413 |
| R2 | semua layer | — | 0.9685 | 738/762 | 0.8413 | 0.9671 |
| R3 | stage 4 + head | — | 0.9554 | 728/762 | 0.5142 | 0.9514 |
| R4 | semua layer | weighted loss | 0.9672 | 737/762 | 0.9169 | 0.9675 |
| R5 | semua layer | weighted sampler | 0.9659 | 736/762 | 0.8750 | 0.9668 |

## Performa per kelas

| Run | Healthy F1 | Smallish F1 | Yellowish F1 | Dead F1 |
|---|---:|---:|---:|---:|
| R1 | 0.9722 | 0.8617 | 0.0000 | 0.0000 |
| R2 | 0.9826 | 0.9212 | 0.4615 | 1.0000 |
| R3 | 0.9785 | 0.8784 | 0.2000 | 0.0000 |
| R4 | 0.9816 | 0.9084 | 0.7778 | 1.0000 |
| R5 | 0.9808 | 0.9194 | 0.6000 | 1.0000 |

Jumlah sampel uji: Healthy 627, Smallish 125, Yellowish 8, Dead 2.

## Uji McNemar: R4 vs R5

R4 dan R5 berbeda prediksi pada **16 dari 762** sampel:

| | Jumlah |
|---|---:|
| R4 benar, R5 salah | 10 |
| R4 salah, R5 benar | 9 |
| p-value (binomial dua sisi) | **1,000** |

Selisih akurasi 1 sampel (737 vs 736) dan selisih F1 macro 0,0419 tidak
dapat dibedakan dari kebetulan. Hampir seluruh selisih F1 macro berasal dari
kelas Yellowish yang hanya punya 8 sampel uji: R4 benar 7/8, R5 benar 6/8,
kontribusinya ke F1 macro (0,7778 − 0,6000)/4 = 0,0445.

## Kesimpulan

1. **R1 dan R3 gugur secara jelas.** F1 macro 0,4585 dan 0,5142. Keduanya
   tidak pernah memprediksi Yellowish dengan benar (R1: 0/8, R3: 1/8) dan
   tidak pernah memprediksi Dead (0/2). Akurasi 0,9475 dan 0,9554 hanya
   mencerminkan dominasi kelas Healthy.
2. **R2, R4, dan R5 setara.** Akurasi 0,9685 / 0,9672 / 0,9659 (selisih 2
   sampel), F1 macro 0,8413 / 0,9169 / 0,8750. Uji McNemar R4 vs R5 memberi
   p = 1,000.
3. **R4 tampak lebih baik di test tetapi tidak di validation.** Di validation
   R4 (0,7537) lebih rendah dari R5 (0,7793), dan loss validasinya 0,603
   versus 0,109. Membalik pilihan berdasarkan test berarti memilih model
   memakai data uji — praktik yang membuat klaim generalisasi tidak sah.
4. **Keputusan tetap pada R5**, sesuai protokol: validation untuk memilih,
   test untuk melaporkan sekali. R4 dilaporkan sebagai pembanding.
5. **Kelas langka tetap tidak terukur.** Dead selalu 1,000 (2 sampel) pada
   R2/R4/R5 dan 0,000 pada R1/R3. Perbedaan itu bukan bukti kualitas model,
   melainkan akibat n=2.