# Slide Presentasi — Klasifikasi Kesehatan Pohon Sawit (MOPAD + Swin-T, 5 Kelas)

**Kelompok 4 · Tugas Pengganti UTS · Kecerdasan Buatan**

Durasi: 15 menit presentasi + 10 menit tanya jawab. 15 slide, ±1 menit per slide.

Panduan ekspor: buka file ini di Marp / Slidev, atau salin tiap `---` sebagai satu
slide di PowerPoint/Google Slides. Font: Cambria untuk judul, Calibri/Cambria untuk
isi; kode memakai Courier New.

---

## 1. Judul

# Klasifikasi Kesehatan Pohon Sawit dari Citra UAV

### Swin Transformer Tiny + Transfer Learning (5 Kelas)

Kelompok 4 · Kecerdasan Buatan · Tugas Pengganti UTS

**Pesan:** satu crop pohon masuk, satu kelas keluar (`Healthy` / `Smallish` / `Yellowish` / `Dead` / `Mismanaged`).

---

## 2. Masalah

- Kebun sawit ribuan hektar; memeriksa pohon satu per satu tidak praktis.
- Drone memotret setiap pohon, tetapi jumlahnya puluhan ribu.
- Tugas: **klasifikasi** kondisi tiap pohon dari crop citra UAV.

**Bukan ruang lingkup:** deteksi objek (bounding box sudah tersedia di MOPAD).

---

## 3. Dataset MOPAD

| Hal | Nilai |
|---|---|
| Sumber | MOPAD (Zheng et al., 2021) |
| Citra | UAV 1024×1024, 3 ortomosaik |
| Anotasi | bounding box per pohon (COCO) |
| Pohon unik | **5.104** |
| Kelas | Healthy, Smallish, Yellowish, Dead, Mismanaged |

**Catatan jujur:** label `Grass` (27 pohon unik) dipetakan ke **`Mismanaged`** setelah
verifikasi visual menunjukkan mayoritas bbox memuat pohon sawit kecil yang dikelilingi
gulma/rumput lebat (`verifikasi_grass_vs_palm.jpg`, `verifikasi_grass_konteks.jpg`).

---

## 4. Ketimpangan Kelas

| Kelas | Train | Val | Test |
|---|---:|---:|---:|
| Healthy | 2.925 | 627 | 627 |
| Smallish | 582 | 125 | 125 |
| Yellowish | 40 | 8 | 8 |
| Dead | 6 | 2 | 2 |
| Mismanaged | 19 | 4 | 4 |

Rasio **487,5 : 1** (`Healthy` vs `Dead`). Menebak "Healthy" untuk semua input sudah
memberi akurasi ~82%.

**Konsekuensi:** akurasi menyesatkan → metrik utama **macro-F1**.

---

## 5. Temuan Kebocoran Data

- Tile MOPAD bergeser hanya **1–4 piksel** dari ortomosaik yang sama.
- **99,4% pohon di val resmi juga muncul di train.**
- Split per tile → model menghafal, skor palsu tinggi.

**Solusi:** split per **pohon unik** (identitas = ortomosaik + pusat bbox), seed 42.

---

## 6. Split per Pohon

```
5.104 pohon unik
├── train 3.572   (70%)
├── val     766   (15%)
└── test    766   (15%)
```

Verifikasi otomatis: 0 pohon lintas split, semua tile ada, crop di dalam batas tile.

**Batas jujur:** crop pohon tetangga tetap berbagi piksel (median ~21%). Itu sifat
dataset, bukan kebocoran objek.

---

## 7. Arsitektur

- **Backbone:** `torchvision.models.swin_t` pra-latih ImageNet (27,5 juta parameter).
- **Head:** `nn.Linear(768, 5)` — 5 kelas proyek (`config.JUMLAH_KELAS`).
- **Input:** crop 224×224, normalisasi ImageNet.
- **Swin dipilih karena:** shifted window (biaya linear) + feature map hierarkis.

---

## 8. Strategi Pelatihan

| Komponen | Nilai |
|---|---|
| Optimizer | AdamW, weight decay 0,05 |
| LR | 1e-4 (5e-5 untuk stage4) |
| Scheduler | CosineAnnealing, T_max = 20 |
| Batch | 32 |
| Epoch | maks 20, early stop patience 5 |
| Augmentasi | preset `sedang` (flip H/V, rotasi ±15°, color jitter p=1) |
| Pemilihan | **macro-F1 validation** |

Tiga skema: head saja (3.845 param) · stage4 (55,85%) · semua layer (100%).

---

## 9. Lima Konfigurasi (validation, 5 kelas)

| Run | Konfigurasi | Epoch terbaik | F1 macro val (5 kelas) | Pembanding 4 kelas |
|---|---|---:|---:|---:|
| R1 | head saja | 12/17 | 0,3737 | 0,4591 |
| R2 | semua layer | 8/13 | 0,7238 | 0,7530 |
| R3 | stage 4 + head | 4/9 | 0,5007 | 0,5278 |
| R4 | semua + weighted loss | 16/20 | 0,7219 | 0,7537 |
| **R5** | **semua + weighted sampler** | **18/20** | **0,7947** ← dipilih | 0,7793 |

**Pelajaran:** head-saja akurasi 0,9530 tapi F1 0,3737 — akurasi menipu.

---

## 10. Sensitivitas TTA (validation)

Model `r5_sampler` (epoch 18), diuji pada validation set (766 pohon):

| Varian | Akurasi val | F1 macro val | Dead F1 (n=2) | Mismanaged F1 (n=4) |
|---|---:|---:|---:|---:|
| Tanpa TTA | 0,9700 | 0,7947 | 0,5000 | 0,8571 |
| TTA flip-H | 0,9700 | **0,8065** | 0,6667 | 0,7500 |

Kenaikan +0,0118 pada validation sangat sensitif karena sampel `Dead` (n=2) dan
`Mismanaged` (n=4) sangat kecil.

---

## 11. Hasil Test Set (dievaluasi sekali)

Model: `r5_sampler` + TTA flip horizontal, **766 pohon uji**.

| Metrik | 5 kelas | Pembanding 4 kelas lama |
|---|---:|---:|
| Akurasi | **0,9648** | 0,9685 |
| F1 macro | **0,7247** | 0,8844 |
| F1 weighted | **0,9642** | 0,9692 |

---

## 12. Per Kelas (test set, 766 pohon)

| Kelas | n | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0,9809 | 0,9841 | 0,9825 |
| Smallish | 125 | 0,9268 | 0,9120 | 0,9194 |
| Yellowish | 8 | 0,5556 | 0,6250 | 0,5882 |
| Dead | 2 | 0,6667 | 1,0000 | 0,8000 |
| Mismanaged | 4 | 0,5000 | 0,2500 | 0,3333 |

**Baca bersama n:** `Dead` (n=2), `Mismanaged` (n=4), dan `Yellowish` (n=8) sangat
tidak stabil; satu kesalahan menggeser F1 secara drastis.

---

## 13. Kesalahan Model

Confusion matrix test (27 dari 766 salah):

| Aktual ↓ / Prediksi → | Healthy | Smallish | Yellowish | Dead | Mismanaged |
|---|---:|---:|---:|---:|---:|
| Healthy | **617** | 7 | 2 | 1 | 0 |
| Smallish | 9 | **114** | 1 | 0 | 1 |
| Yellowish | 2 | 1 | **5** | 0 | 0 |
| Dead | 0 | 0 | 0 | **2** | 0 |
| Mismanaged | 1 | 1 | 1 | 0 | **1** |

Pola utama: **Healthy ↔ Smallish** (16/27 kesalahan). `Mismanaged` tersebar ke
Healthy, Smallish, dan Yellowish karena jumlah latih hanya 19 pohon dan median bbox
sama dengan `Smallish` (~50 px).

---

## 14. Keterbatasan (jujur)

1. **`Mismanaged` berasal dari pemetaan label `Grass`** — asumsi tim berdasarkan verifikasi visual, bukan label asli bertuliskan `Mismanaged`.
2. **Kelas langka tidak terukur stabil** — Yellowish 8, Mismanaged 4, Dead 2 sampel uji.
3. **Val sangat berisik** — satu sampel `Dead`/`Mismanaged` menggeser macro-F1 secara besar.
4. **Crop tetangga berbagi piksel** (median ~21%) — sifat dataset.
5. **Hanya 3 ortomosaik** — generalisasi lintas kebun belum diuji.

---

## 15. Kesimpulan & Rekomendasi

1. Swin-T + transfer learning (5 kelas) mencapai **akurasi 0,9648, F1 macro 0,7247, F1 weighted 0,9642** (vs 4 kelas lama: akurasi 0,9685, F1 macro 0,8844).
2. Performa `Healthy` (0,9825) dan `Smallish` (0,9194) tetap kuat dan konsisten.
3. **Weighted sampler** (`r5_sampler`, val F1 0,7947) jelas unggul dibanding skema lain.
4. Penambahan `Mismanaged` dari label `Grass` (n=27 unik) memperlihatkan batas data nyata: kelas minoritas butuh jauh lebih banyak contoh berlabel.
5. **Split per pohon** wajib; per tile akan bocor.

**Lanjutan:** tambah data `Mismanaged`/`Dead`/`Yellowish` (mis. situs lain), ulangi ablasi augmentasi `kuat` untuk 5 kelas, evaluasi lintas kebun.

---

## Cadangan: Tanya Jawab

**Q: Kenapa `Grass` dipetakan ke `Mismanaged`?**
Pemeriksaan visual pada contact sheet dan tile konteks menunjukkan mayoritas bbox `Grass`
memuat tajuk pohon sawit kecil yang dikelilingi gulma/rumput lebat. Pemetaan ini dicatat
jujur sebagai asumsi dataset beserta keterbatasannya.

**Q: Kenapa F1 macro test turun dari 0,8844 menjadi 0,7247?**
Performa `Healthy` (0,9825) dan `Smallish` (0,9194) tidak turun. Penurunan berasal dari
masuknya kelas ke-5 `Mismanaged` (F1 0,3333; hanya 1/4 benar karena n=19 latih dan mirip
`Smallish`) serta 1 false positive pada `Dead` (F1 0,8000; n=2).

**Q: Kenapa F1 macro, bukan akurasi?**
Healthy 82% data. Model yang selalu menebak Healthy sudah 82% akurat. Macro-F1
memberi bobot sama tiap kelas.

**Q: Apakah test dipakai sekali?**
Ya, pada run 5 kelas ini test set dievaluasi sekali pada `r5_sampler` (dipilih dari
validation macro-F1 0,7947).

**Q: Kenapa tidak pakai YOLO?**
Deteksi bukan ruang lingkup; bounding box sudah tersedia di MOPAD.
