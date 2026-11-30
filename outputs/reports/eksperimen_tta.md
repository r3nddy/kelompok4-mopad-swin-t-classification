# Sensitivitas TTA Flip Horizontal (tindak lanjut K1)

Pertanyaan: keuntungan TTA flip horizontal (val macro-F1 0,7793 → 0,8329) cukup
kuat untuk dipertahankan, atau hanya kebetulan satu seed?

Semua angka **dihitung ulang** dari `outputs/models/r5_sampler.pt` (epoch 6),
bukan dikutip dari dokumen lain.

## Cara menghitung ulang

```bash
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama val_tanpa_tta --split val
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama val_tta_h --split val --tta
```

Luaran: `outputs/reports/eval_val_tanpa_tta.{json,md}` dan `eval_val_tta_h.{json,md}`.
`--split val` menulis luaran berawalan `val_` supaya laporan test tidak tertimpa.

## Hasil validation (seed 42)

| Metrik | Tanpa TTA | TTA flip-H | Selisih |
|---|---:|---:|---:|
| Akurasi | 0,9646 | 0,9685 | +0,0039 |
| F1 macro | 0,7793 | 0,8329 | +0,0536 |
| F1 weighted | 0,9651 | 0,9691 | +0,0040 |

Per kelas, beserta andilnya ke macro-F1 (selisih F1 ÷ 4 kelas):

| Kelas | n | F1 tanpa TTA | F1 dengan TTA | Selisih | Andil ke macro-F1 |
|---|---:|---:|---:|---:|---:|
| Healthy | 627 | 0,9816 | 0,9824 | +0,0008 | +0,0002 |
| Smallish | 125 | 0,9134 | 0,9206 | +0,0072 | +0,0018 |
| Yellowish | 8 | 0,5556 | 0,7619 | +0,2063 | **+0,0516** |
| Dead | 2 | 0,6667 | 0,6667 | 0,0000 | 0,0000 |
| **Jumlah** | 762 | 0,7793 | 0,8329 | +0,0536 | +0,0536 |

Recall Yellowish naik dari 0,625 (5/8 benar) menjadi 1,0 (8/8 benar). Recall Dead
tidak berubah (1/2 benar) dengan maupun tanpa TTA.

## Bacaan

**96% kenaikan macro-F1 berasal dari 3 citra Yellowish.** Healthy dan Smallish
hampir tidak bergerak (+0,0002 dan +0,0018); Dead tetap. Jadi "TTA menaikkan
macro-F1 +0,054" benar secara aritmetika, tetapi isinya adalah tiga gambar
menguning yang kebetulan menjadi benar — bukan perbaikan yang menyebar.

**Tidak stabil antar-seed.** Angka dua seed lain (dari `eksperimen_ensemble.md`,
tidak dapat dihitung ulang karena checkpointnya dihapus):

| Run | Tanpa TTA | TTA | Selisih |
|---|---:|---:|---:|
| r5 (seed 42) | 0,7793 | 0,8329 | +0,0536 |
| r6 (seed 43) | 0,7940 | 0,7940 | 0,0000 |
| r7 (seed 44) | 0,7853 | 0,7749 | −0,0104 |
| Rata-rata ± sd | 0,7862 ± 0,0074 | 0,8006 ± 0,0296 | +0,0144 ± 0,0343 |

Rata-rata selisih lebih kecil dari simpangan bakunya sendiri. Pada dua dari tiga
seed TTA tidak menolong, bahkan menurunkan.

**Di test, efeknya 2 sampel.** Tanpa TTA akurasi 0,9659 / F1 macro 0,8750
(736/762 benar); dengan TTA 0,9685 / 0,8844 (738/762). Dihitung ulang dari
checkpoint, cocok persis dengan `eval_final.json`.

**Satu catatan kejujuran tambahan.** Checkpoint yang dievaluasi adalah epoch 6,
yang dipilih berdasarkan validation yang sama. Jadi 0,7793 dan 0,8329 bukan
estimasi tak bias; keduanya sedikit optimistis. Perbandingan antar-varian TTA
tetap sah karena memakai checkpoint dan split identik.

## Keputusan

1. **TTA flip horizontal tetap dipakai** untuk angka final dan API: rata-rata
   antar-seed positif walau kecil, dipilih sebelum test, dan tidak menambah biaya
   inferensi yang berarti.
2. **Laporan menampilkan kedua angka** (dengan dan tanpa TTA) plus dekomposisi per
   kelas, bukan hanya 0,8844. Sudah masuk Tabel 5b dan §10.4 `LAPORAN.md`.
3. **Tidak mengklaim TTA sebagai perbaikan** tanpa kualifikasi. Kalimat yang
   dipakai: "keuntungan kecil dan tidak stabil antar-seed; pada seed 42 hampir
   seluruhnya berasal dari 3 citra Yellowish".
4. Untuk bukti lebih kuat: latih ulang seed 43/44 lalu ulangi evaluasi val dengan
   dan tanpa TTA (±2 × 8 menit di RTX 4050).

## Perubahan kode

`src/evaluate.py` mendapat argumen `--split {val,test}` (default `test`) supaya
studi ini bisa direproduksi. Luaran val ditulis berawalan `val_` agar tidak
menimpa laporan test. Isi laporan menyesuaikan judul dan catatan ("ini evaluasi
validation, bukan test").
