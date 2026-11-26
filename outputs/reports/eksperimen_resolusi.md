# Resolusi Input 384 px (tindak lanjut #4)

Hipotesis: bbox Smallish median 50 px di-upscale ~4,5x ke 224, sehingga detail
pembeda "tajuk kecil" melembut. Crop dari tile asli pada 384 px (bukan upscale
crop 224) mungkin mengembalikan sebagian detail itu.

## Yang sudah dikerjakan

- Crop 384 px dibuat ulang dari tile asli untuk train/val/test: 5.077 crop,
  ~110 MB, disimpan di `outputs/tmp/crop384/`. Pipeline 224 tidak diubah.
- Skrip eksperimen (`eksp_384.py`, latih skema `all` + sampler, batch 8,
  crop 384) dijalankan dari `outputs/tmp/`.

## Hasil uji murah: model 224 diuji pada input lain

Model `r5_sampler` dilatih pada 224. Diuji pada val dengan dua jenis crop dan
dua ukuran input:

| Crop | Input | F1 macro | Akurasi |
|---|---:|---:|---:|
| 224 | 224 | 0,7793 | 0,9646 |
| 224 | 384 | 0,3500 | 0,4751 |
| 384 | 224 | 0,7593 | 0,9646 |
| 384 | 384 | 0,3724 | 0,5420 |

Bacaan:

- **Input 384 tanpa latih ulang merusak model** (F1 0,78 → 0,35). Ini bukan
  bukti resolusi tidak membantu, hanya bukti model harus dilatih pada resolusi
  yang akan dipakai. Sebabnya arsitektural: patch 4 px menghasilkan grid
  56×56 pada 224 (keluaran `features[0]` terverifikasi `(1, 56, 56, 96)`) dan
  96×96 pada 384. Window tetap 7×7, tetapi 96 tidak habis dibagi 7, sehingga
  torchvision memad grid ke 98 dan pola window bergeser; atensi yang dipelajari
  pada 56×56 tidak lagi berlaku. Mekanisme pastinya tidak diuji terpisah —
  yang terukur hanya penurunan F1.
- **Crop 384 yang di-resize ke 224 hampir setara crop 224** (0,759 vs 0,779).
  Artinya informasi tambahan dari tile asli tidak hilang saat crop dibuat pada
  384 lalu diperkecil; perbedaannya di dalam noise antar-seed (0,007–0,030).

## Yang belum selesai

Latih ulang pada 384 px (batch 8) **belum selesai**. Prosesnya dihentikan
otomatis karena mesin kehabisan memori saat sesi idle; checkpoint yang
setengah tertulis (`r9_seed45.pt`, 69 MB dari 105 MB) sudah dihapus karena
tidak bisa dibaca.

Perkiraan biaya: 384 px ≈ 3× biaya 224 px per sampel. Run 224 pada batch 32
butuh 430 s (11 epoch); pada batch 8 dan 384 px, satu run diperkirakan
25–40 menit dan VRAM 6 GB hanya menyisakan sedikit ruang.

## Keputusan

Eksperimen resolusi 384 **dibatalkan** dan tidak dilanjutkan. Uji murah di atas
sudah cukup menunjukkan tidak ada keuntungan terukur: model harus dilatih ulang
dari nol pada 384 untuk dibandingkan adil, sedangkan crop 384 yang dikecilkan
ke 224 (0,759) tidak lebih baik dari crop 224 (0,779). Biaya latih ulang
(25–40 menit/run, VRAM 6 GB) tidak sepadan untuk kemungkinan peningkatan yang
masih di dalam rentang noise antar-seed.

Artefak eksperimen (`outputs/tmp/crop384/`, `outputs/tmp/eksp_384.py`) sudah
dihapus. Crop 384 dapat dibuat ulang dengan menjalankan `src/preprocess.py`
setelah mengubah `SISI_CROP` ke 384 dan `PROCESSED_DIR` ke folder sementara,
bila suatu saat ingin diulang.
