# Tahap Decoupled: Backbone Beku + Head Dilatih Ulang pada Subset Seimbang (A5)

Hasil **negatif**. Tidak ada keuntungan terukur. Semua angka validation (762
sampel), seed 42.

## Yang diuji

1. Tahap 1: `r5_sampler` (skema `all`, weighted sampler, LR 1e-4, epoch 6,
   val macro-F1 0,7793).
2. Tahap 2: muat checkpoint tahap 1, **bekukan seluruh backbone** (skema `head`,
   3.076 parameter dilatih), latih ulang head dengan CrossEntropy tanpa bobot
   pada **subset train seimbang** 6 pohon/kelas = **24 sampel**.
   LR head 1e-3, cosine, weight decay 0,05, maks 20 epoch, patience 5.

Dua varian augmentasi head: `sedang` (jitter penuh) dan `tanpa`.

```bash
uv run python -m src.train --decoupled-dari outputs/models/r5_sampler.pt --nama r_decoupled --aug sedang
uv run python -m src.train --decoupled-dari outputs/models/r5_sampler.pt --nama r_decoupled_tanpa --aug tanpa
```

## Hasil

| Run | aug | F1 macro val | Akurasi val | Epoch terbaik | Waktu |
|---|---|---:|---:|---:|---:|
| `r5_sampler` (tahap 1) | sedang | 0,7793 | 0,9646 | 6/11 | 430 s |
| `r_decoupled` | sedang | 0,7793 | 0,9646 | 1/6 | 15 s |
| `r_decoupled_tanpa` | tanpa | 0,7784 | 0,9633 | 2/7 | 17 s |

Per kelas:

| Run | Healthy F1 | Smallish F1 | Yellowish F1 | Dead F1 | macro |
|---|---:|---:|---:|---:|---:|
| `r5_sampler` | 0,9816 | 0,9134 | 0,5556 | 0,6667 | 0,7793 |
| `r_decoupled` | 0,9816 | 0,9134 | 0,5556 | 0,6667 | 0,7793 |
| `r_decoupled_tanpa` | 0,9807 | 0,9105 | 0,5556 | 0,6667 | 0,7784 |

**`r_decoupled` identik sampai empat desimal dengan tahap 1 di semua kelas.**
`r_decoupled_tanpa` berbeda 0,0009 — di bawah `min_delta` early stopping.

## Bacaan

**Mengapa tidak ada perubahan.** Head di checkpoint tahap 1 sudah berada di
minimum yang sama untuk subset 24 sampel itu. Melatih ulang head di atas 24
sampel selama 6–7 epoch hanya menggeser bobot menjauhi titik yang sama, lalu
early stopping memilih epoch 1 (atau 2) — yaitu kondisi yang hampir sama dengan
tahap 1. Bukti dari `hist_r_decoupled.csv`: loss train turun 0,0857 → 0,0357
(model menghafal 24 sampel), tetapi loss val datar di 0,11 dan macro-F1 val
justru turun ke 0,7643–0,7645 setelah epoch 1. Tidak ada transfer ke val.

**Subset seimbang 24 sampel terlalu kecil.** 6 per kelas adalah batas data (Dead
hanya 6 pohon latih). Dengan 24 sampel, "class-balanced loss" tidak bisa
memperbaiki apa pun: kelas langka tidak mendapat informasi baru, hanya
pengulangan sampel yang sama.

**Mengapa ini bukan bug.** `jumlah_subset = 24`, `per_kelas = 6`,
`parameter_dilatih = 3.076` (hanya head), semuanya sesuai desain. Tahap 1 juga
dimuat dengan benar (`ckpt_awal = r5_sampler.pt`, skema `head`).

## Kenapa hasilnya tetap dilaporkan

Teknik decoupled lazim dipakai pada dataset timpang dan hasilnya wajar positif.
Di dataset ini ia **tidak bisa bekerja** karena kelas tersedikit hanya punya 6
sampel latih. Melaporkannya sebagai hasil negatif lebih jujur daripada
menghilangkannya, dan memberi bukti bahwa masalahnya adalah **jumlah data**, bukan
teknik optimisasi.

## Alternatif yang belum diuji

| Ide | Kenapa belum dijalankan |
|---|---|
| Oversample Dead dengan penggantian (mis. 50/kelas) | Menambah sampel duplikat, bukan informasi; kemungkinan overfit pada 6 citra Dead |
| Tahap 2 hanya di kelas langka (Dead, Yellowish) dengan LR kecil | Lebih masuk akal, tetapi butuh desain baru (subset per kelas, bukan subset seimbang) |
| Latih head di seluruh 3.553 sampel dengan bobot kelas sangat besar | Ini sebenarnya setara `r4_wloss`, yang sudah dicoba: F1 val 0,7537, lebih buruk dari sampler |
| Latih ulang tahap 1 dengan augmentasi `kuat` lalu decoupled | Tahap 1 `kuat` lebih baik (0,8155–0,8701); decoupled di atasnya belum diuji |

## Reproduksi

```bash
uv run python -m src.train --decoupled-dari outputs/models/r5_sampler.pt --nama r_decoupled --aug sedang
uv run python -m src.evaluate --ckpt outputs/models/r_decoupled.pt --nama val_r_decoupled --split val
```

Artefak: `run_r_decoupled*.json`, `hist_r_decoupled*.csv`, `eval_val_r_decoupled*.{json,md}`,
checkpoint `outputs/models/r_decoupled*.pt`.
