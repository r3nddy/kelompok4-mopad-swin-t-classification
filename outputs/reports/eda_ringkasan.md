# Ringkasan EDA

## Distribusi kelas per split (FR-09)

| Split | Healthy | Smallish | Yellowish | Dead | Total |
|---|---:|---:|---:|---:|---:|
| train | 2925 | 582 | 40 | 6 | 3553 |
| val | 627 | 125 | 8 | 2 | 762 |
| test | 627 | 125 | 8 | 2 | 762 |

## Rasio imbalance (FR-10)

| Split | Terbanyak | Tersedikit | Rasio |
|---|---|---|---:|
| train | Healthy | Dead | 487.5:1 |
| val | Healthy | Dead | 313.5:1 |
| test | Healthy | Dead | 313.5:1 |

## Ukuran bbox per kelas, data train (FR-12)

| Kelas | n | Lebar min | Lebar rata-rata | Lebar maks | Tinggi min | Tinggi rata-rata | Tinggi maks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Healthy | 2925 | 37 | 104.1 | 125 | 38 | 104.8 | 126 |
| Smallish | 582 | 25 | 56.7 | 88 | 25 | 57.1 | 88 |
| Yellowish | 40 | 37 | 88.2 | 125 | 37 | 88.7 | 126 |
| Dead | 6 | 75 | 87.5 | 100 | 76 | 88.2 | 101 |

## Dampak ketidakseimbangan (FR-13)

- Akurasi mentah akan didominasi kelas `Healthy` (~82% data latih);
  akurasi tinggi tidak berarti model mengenali kelas lain.
- Metrik utama: **F1 makro** dan F1 per kelas, bukan akurasi.
- `Dead` hanya belasan pohon; hasil per kelasnya dilaporkan dengan
  jumlah sampel dan diperlakukan sebagai keterbatasan, bukan klaim kuat.
- Augmentasi (flip, rotasi, color jitter) dan class weight / weighted
  sampler diuji sebagai pembanding (FR-17, FR-18).
- Ukuran bbox sempit (median ~100 px) berarti crop di-upscale ke 224 px;
  detail tajuk bisa hilang. Ukuran bbox dilaporkan bersama hasil evaluasi.