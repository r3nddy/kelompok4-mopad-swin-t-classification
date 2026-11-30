# Varians Antar-Seed dan Ensemble (tindak lanjut #3)

Semua angka di halaman ini berasal dari **validation set** (762 sampel). Test set
tidak dipakai untuk memilih apa pun.

## Latar

Checkpoint terbaik R5 dipilih dari val macro-F1 per epoch yang bergerak
`0,694 / 0,689 / 0,778 / 0,718 / 0,742 / 0,779 / ...`. Selisih epoch 3 dan 6
hanya 0,0009 — setara satu sampel. Val memuat 8 Yellowish dan 2 Dead, jadi
"epoch terbaik" sebagian besar mengikuti noise.

## Model tunggal, tiga seed

Konfigurasi identik (skema `all`, weighted sampler, LR 1e-4, batch 32); hanya
seed berbeda.

| Run | Seed | Epoch terbaik | F1 macro val (tanpa TTA) | F1 macro val (TTA) |
|---|---:|---:|---:|---:|
| `r5_sampler` | 42 | 6 | 0,7793 | **0,8329** |
| `r6_seed43` | 43 | 1 | 0,7940 | 0,7940 |
| `r7_seed44` | 44 | 6 | 0,7853 | 0,7749 |

Tanpa TTA: rata-rata 0,7862, simpangan baku 0,0074, rentang 0,779–0,794.
Dengan TTA: rata-rata 0,8006, simpangan baku 0,0296.

Dua hal yang perlu dibaca dari tabel ini:

1. **Satu run tidak bisa dipercaya untuk selisih kecil.** Sebaran antar-seed
   0,007 tanpa TTA berarti selisih konfigurasi di bawah ~0,015 adalah noise.
   Perbandingan R2 vs R5 (0,753 vs 0,779) berada tepat di ambang itu.
2. **TTA tidak selalu menolong.** Ia menaikkan r5 (+0,054) tetapi menurunkan
   r7 (−0,010) dan tidak mengubah r6. Keuntungan TTA juga punya varians.

## Ensemble (rata-rata softmax)

| Anggota | TTA | F1 macro val | Akurasi val |
|---|---|---:|---:|
| r5 + r6 | ya | 0,8163 | 0,9672 |
| r5 + r7 | ya | 0,8092 | 0,9685 |
| r6 + r7 | ya | 0,7802 | 0,9619 |
| r5 + r6 + r7 | ya | 0,8156 | 0,9659 |
| r5 + r6 | tidak | 0,8004 | 0,9659 |
| r5 + r7 | tidak | 0,8090 | 0,9685 |
| r6 + r7 | tidak | 0,7718 | 0,9619 |
| r5 + r6 + r7 | tidak | 0,8076 | 0,9672 |

## Apakah selisih R2 vs R5 melampaui noise?

Simpangan baku antar-seed (tanpa TTA) = 0,0074. Selisih R2 (0,7530) dan R5
(0,7793) adalah 0,0263, sekitar 3,5 kali simpangan baku itu. Dengan hanya tiga
seed ini bukan uji signifikansi formal, tetapi cukup untuk menyatakan bahwa
keunggulan weighted sampler **tidak** dapat dijelaskan seluruhnya oleh noise
inisialisasi.

## Keuntungan TTA tidak seragam

| Run | Tanpa TTA | TTA | Selisih |
|---|---:|---:|---:|
| r5 | 0,7793 | 0,8329 | +0,0536 |
| r6 | 0,7940 | 0,7940 | 0,0000 |
| r7 | 0,7853 | 0,7749 | −0,0104 |

Rata-rata +0,0144 dengan simpangan baku 0,034. Di test set, TTA memberi +0,0094
(0,8750 → 0,8844). Jadi TTA adalah keuntungan **kecil dan tidak pasti**, bukan
perbaikan besar. Ia dipertahankan karena (a) rata-rata positif, (b) dipilih dari
validation sebelum test, dan (c) tidak menambah biaya latih. Laporan tidak boleh
mengklaimnya lebih dari itu.

Dekomposisi per kelas untuk seed 42 (dihitung ulang dari checkpoint) ada di
`outputs/reports/eksperimen_tta.md`: **96% kenaikan macro-F1 berasal dari kelas
Yellowish** (recall 5/8 → 8/8), sedangkan Healthy, Smallish, dan Dead hampir tidak
berubah. Artinya keuntungan TTA pada seed 42 adalah tiga citra, bukan perbaikan
yang menyebar.

## Keputusan

**Ensemble tidak dipakai.** Tidak ada kombinasi yang mengalahkan model tunggal
terbaik (r5 + TTA, 0,8329). Yang terbaik hanya 0,8163, yaitu 0,017 di bawah —
lebih kecil dari simpangan baku antar-seed (0,030), jadi selisih itu pun tidak
berarti. Ensemble juga menurunkan F1 Dead di val menjadi 0,667 (1 dari 2 benar).

Model final tetap **`r5_sampler` + TTA flip horizontal**, sesuai protokol
pemilihan di validation set. Ensemble dilaporkan sebagai eksperimen negatif:
teknik ini lazim dipakai, tetapi pada dataset ini kelas langka terlalu sedikit
untuk memberi keuntungan yang terukur.

Kode: `src/ensemble.py` (tetap tersedia untuk diuji ulang bila data bertambah).

## Konsekuensi untuk laporan

Angka F1 macro val model final (0,8329 dengan TTA) sebaiknya dilaporkan bersama
ketidakpastiannya: tiga seed memberi 0,775–0,833. Ini keterbatasan yang lebih
jujur daripada satu angka tunggal.
