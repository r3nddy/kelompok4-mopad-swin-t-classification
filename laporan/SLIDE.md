# Slide Presentasi — Klasifikasi Kesehatan Pohon Sawit (MOPAD + Swin-T)

**Kelompok 4 · Tugas Pengganti UTS · Kecerdasan Buatan**

Durasi: 15 menit presentasi + 10 menit tanya jawab. 15 slide, ±1 menit per slide.

Panduan ekspor: buka file ini di Marp / Slidev, atau salin tiap `---` sebagai satu
slide di PowerPoint/Google Slides. Font: Cambria untuk judul, Calibri/Cambria untuk
isi; kode memakai Courier New.

---

## 1. Judul

# Klasifikasi Kesehatan Pohon Sawit dari Citra UAV

### Swin Transformer Tiny + Transfer Learning

Kelompok 4 · Kecerdasan Buatan · Tugas Pengganti UTS

**Pesan:** satu crop pohon masuk, satu kelas keluar (Healthy / Smallish / Yellowish / Dead).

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
| Pohon unik | **5.077** |
| Kelas | Healthy, Smallish, Yellowish, Dead |

**Catatan jujur:** tugas meminta 5 kelas, data hanya punya 4 (Mismanaged 0 anotasi).

---

## 4. Ketimpangan Kelas

| Kelas | Train | Val | Test |
|---|---:|---:|---:|
| Healthy | 2.925 | 627 | 627 |
| Smallish | 582 | 125 | 125 |
| Yellowish | 40 | 8 | 8 |
| Dead | 6 | 2 | 2 |

Rasio **487,5 : 1**. Menebak "Healthy" untuk semua input sudah memberi akurasi ~82%.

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
5.077 pohon unik
├── train 3.553   (70%)
├── val     762   (15%)
└── test    762   (15%)
```

Verifikasi otomatis: 0 pohon lintas split, semua tile ada, crop di dalam batas tile.

**Batas jujur:** crop pohon tetangga tetap berbagi piksel (median 21%). Itu sifat
dataset, bukan kebocoran objek.

---

## 7. Arsitektur

- **Backbone:** `torchvision.models.swin_t` pra-latih ImageNet (27,5 juta parameter).
- **Head:** `nn.Linear(768, 4)` — 4 kelas proyek.
- **Input:** crop 224×224, normalisasi ImageNet.
- **Swin dipilih karena:** shifted window (biaya linear) + feature map hierarkis.

Verifikasi: 183 dari 185 layer identik byte-per-byte dengan bobot ImageNet.

---

## 8. Strategi Pelatihan

| Komponen | Nilai |
|---|---|
| Optimizer | AdamW, weight decay 0,05 |
| LR | 1e-4 (5e-5 untuk stage4) |
| Scheduler | CosineAnnealing, T_max = 20 |
| Batch | 32 |
| Epoch | maks 20, early stop patience 5 |
| Pemilihan | **macro-F1 validation** |

Tiga skema: head saja (3.076 param) · stage4 (55,85%) · semua layer (100%).

---

## 9. Lima Konfigurasi (validation)

| Run | Konfigurasi | F1 macro val |
|---|---|---:|
| R1 | head saja | 0,4591 |
| R2 | semua layer | 0,7530 |
| R3 | stage 4 + head | 0,5278 |
| R4 | semua + weighted loss | 0,7537 |
| **R5** | **semua + weighted sampler** | **0,7793** ← dipilih |

**Pelajaran:** head-saja akurasi 0,946 tapi F1 0,459 — akurasi menipu.

---

## 10. Ablasi Augmentasi

| Preset | F1 macro val (3 seed) |
|---|---:|
| tanpa | 0,7355 (1 seed) |
| sedang (R1–R7) | 0,7862 ± 0,0074 |
| **kuat** | **0,8350 ± 0,0305** |

`kuat` lebih baik dari baseline di **ketiga seed**, tetapi kenaikan per kelas
bergerak acak (Yellowish n=8, Dead n=2).

**Model final tetap R5**; `kuat` direkomendasikan untuk eksperimen lanjutan.

---

## 11. Hasil Test Set

Model: `r5_sampler` + TTA flip horizontal, **762 pohon uji**.

| Metrik | Nilai |
|---|---:|
| Akurasi | **0,9685** |
| F1 macro | **0,8844** |
| F1 weighted | 0,9692 |

Tanpa TTA: akurasi 0,9659 · F1 macro 0,8750 (TTA mengubah 2 dari 762 prediksi).

---

## 12. Per Kelas

| Kelas | n | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0,9840 | 0,9809 | 0,9824 |
| Smallish | 125 | 0,9274 | 0,9200 | 0,9237 |
| Yellowish | 8 | 0,5455 | 0,7500 | 0,6316 |
| Dead | 2 | 1,0000 | 1,0000 | 1,0000 |

**Baca bersama n:** Dead 1,0 dari 2 sampel = **tidak terukur**, bukan "sempurna".

---

## 13. Kesalahan Model

Confusion matrix test (24 dari 762 salah):

| Aktual ↓ / Prediksi → | Healthy | Smallish | Yellowish | Dead |
|---|---:|---:|---:|---:|
| Healthy | **615** | 8 | 4 | 0 |
| Smallish | 9 | **115** | 1 | 0 |
| Yellowish | 1 | 1 | **6** | 0 |
| Dead | 0 | 0 | 0 | **2** |

Pola utama: **Healthy ↔ Smallish** — bedanya hanya ukuran tajuk, dan Smallish
di-upscale dari bbox lebih kecil.

---

## 14. Keterbatasan (jujur)

1. **4 kelas, bukan 5** — Mismanaged tidak ada di rilis data.
2. **Kelas langka tidak terukur** — Yellowish 8, Dead 2 sampel uji.
3. **Val sangat berisik** — satu sampel Dead menggeser macro-F1 ~0,25.
4. **Test dipakai >1 kali** — 4 run pembanding + R5 tanpa TTA juga dievaluasi di test.
5. **Crop tetangga berbagi piksel** (median 21%) — sifat dataset.
6. **Hanya 3 ortomosaik** — generalisasi belum diuji.

---

## 15. Kesimpulan & Rekomendasi

1. Swin-T + transfer learning mencapai **akurasi 0,9685, F1 macro 0,8844**.
2. **Fine-tuning penuh** mengalahkan head-saja dan stage4.
3. **Weighted sampler** lebih efektif dari weighted loss.
4. **Pemilihan metrik** (macro-F1, bukan akurasi) adalah keputusan paling berpengaruh.
5. **Split per pohon** wajib; per tile akan bocor.

**Lanjutan:** augmentasi `kuat`, data kelas langka, evaluasi lintas kebun.

---

## Cadangan: Tanya Jawab

**Q: Kenapa bukan 5 kelas?**
Rilis MOPAD yang dipakai tidak memuat satu pun anotasi Mismanaged. Memaksakan
kelas ke-5 tanpa sampel tidak bermakna; dilaporkan sebagai keterbatasan.

**Q: Kenapa F1 macro, bukan akurasi?**
Healthy 82% data. Model yang selalu menebak Healthy sudah 82% akurat. Macro-F1
memberi bobot sama tiap kelas.

**Q: Apakah test dipakai sekali?**
Tidak sepenuhnya. Empat run pembanding dan R5 tanpa TTA juga dievaluasi di test.
Pemilihan model tetap di validation. Ini dilaporkan terbuka di laporan.

**Q: Kenapa TTA dipakai kalau cuma 2 sampel berubah?**
Rata-rata antar-seed positif dan dipilih sebelum test, tetapi keuntungannya kecil
dan tidak stabil. Angka dengan dan tanpa TTA dilaporkan berdampingan.

**Q: Kenapa decoupled gagal?**
Subset seimbang maksimal 24 sampel karena Dead hanya 6 pohon latih. Head hanya
menghafal; loss val datar. Masalahnya jumlah data, bukan teknik.

**Q: Kenapa tidak pakai YOLO?**
Deteksi bukan ruang lingkup; bounding box sudah tersedia di MOPAD.
