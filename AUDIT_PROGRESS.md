# Audit Progres Proyek — Klasifikasi Kesehatan Pohon Sawit (MOPAD + Swin-T)

Tanggal audit: 2026-11-26 (diperbarui: putaran kedua, setelah tindak lanjut)

**Putaran pertama** dijalankan read-only: tidak ada file repo yang diubah/dihapus. Yang dibuat hanya laporan ini. Menjalankan skrip verifikasi meng-import modul `src/`, sehingga cache `src/__pycache__/*.pyc` ikut disegarkan (di-ignore Git). Tidak ada training dan tidak ada unduhan dataset.

**Putaran kedua** (bagian §7) mencatat perubahan yang dikerjakan tim setelah audit pertama: README, penghapusan checkpoint, notebook Colab baru, anotasi notebook, sel inferensi, dan penyiapan Run All. Tabel status di §2–§4 di bawah **tetap mencerminkan kondisi saat audit pertama**; lihat §7 untuk status terkini.

Metode: pembacaan seluruh `src/*.py`, `README.md`, `docs/PRD.md`, `laporan/LAPORAN.md`, ketiga notebook beserta output tersimpan, semua `outputs/reports/*`, manifest split, serta **penghitungan ulang independen** atas manifest, checkpoint, dan metrik (bukan hanya membaca klaim laporan).

Putaran kedua juga memakai `gdown` di venv sementara dan klon `--depth 1` repo publik di folder sementara untuk menguji notebook; keduanya sudah dihapus setelah pengujian. `gdown` tidak ditambahkan ke dependensi proyek.

---

## 1. Ringkasan eksekutif (kondisi awal, sebelum tindak lanjut)

**Estimasi kelengkapan: ~78%.**

Inti teknis proyek ini di atas rata-rata: split per pohon benar-benar bebas kebocoran objek (diverifikasi ulang: 0 `pohon_id` beririsan, 0 crop identik lintas split), bobot ImageNet benar-benar termuat (diverifikasi: 183/185 layer identik dengan `Swin_T_Weights.IMAGENET1K_V1`, hanya head `(4,768)` yang acak), normalisasi dan augmentasi tidak bocor ke val/test, dan semua angka metrik utama di laporan **cocok persis** dengan checkpoint saat dihitung ulang (val F1 0,7793; test acc 0,9685; F1 macro 0,8844; confusion matrix 615/8/4…). Yang kurang bukan kualitas eksperimen, melainkan **kepatuhan format luaran** dan **konsistensi klaim antar-dokumen**.

Tiga risiko terbesar terhadap nilai:

1. **Slide presentasi belum ada sama sekali** (bobot 10%). Tidak ada `.pptx`/`.key`/PDF slide di repo. Ini kehilangan penuh satu komponen.
2. **Laporan masih Markdown, belum dalam bentuk dokumen sesuai ketentuan** (Cambria 12, spasi 1,5, A4, margin normal, cover, maks 20 halaman). `laporan/LAPORAN.md` tidak punya cover/identitas kelompok, dan tidak ada `.docx`/`.pdf`. Format adalah syarat administratif yang mudah dinilai "tidak memenuhi".
3. **Klaim "test set dipakai sekali" bertentangan dengan artefak repo.** `laporan/LAPORAN.md:384` dan `README.md:110` menyatakan test dipakai sekali, tetapi `outputs/reports/eval_test_r{1..4}.json` (4 run) + R5 tanpa TTA (dilaporkan di `eksperimen_test.md:22`, tanpa JSON) + `eval_final.json` (TTA) = **6 kali prediksi pada test**. Praktiknya sudah diakui di `outputs/reports/eksperimen_test.md:3-8`, jadi ini masalah **kontradiksi dokumen**, bukan penyembunyian — tetapi penguji yang membaca kedua file akan melihat laporan utama menyatakan hal yang tidak benar.

Risiko keempat yang perlu keputusan segera: **tugas meminta 5 kelas, model memakai 4 kelas** (Mismanaged tidak ada di rilis data). Penanganannya jujur dan terdokumentasi, tetapi `README.md:3,33-34` saat itu masih menulis "5 kelas / `nn.Linear(..., 5)`" — bertentangan dengan kode (`src/config.py:41`, `JUMLAH_KELAS = 4`). **Sudah diperbaiki** (lihat §7.1).

---

## 2. Tabel status per butir

### 2.1 Akuisisi data

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Dataset MOPAD diunduh/dimuat | ✅ | `dataset/raw/MOPAD/{train2017(1803),val2017(500),annotations}`; `src/config.py:11-12` | Ada di disk. Path jelas dan relatif ke root. |
| Skrip unduh | ❌ | `grep gdown/wget/curl/drive.google` pada `src/` dan `*.md` → tidak ada di kode proyek | Hanya instruksi naratif (`README.md:45`, `docs/PRD.md:43`). Tidak bisa diulang tanpa langkah manual. |
| Dokumentasi struktur direktori | ✅ | `README.md:59-90` | Pohon direktori lengkap. |
| Dokumentasi format anotasi | 🟡 | `README.md:11-12` ("format COCO") | Disebut COCO, tetapi semantik field tidak dijelaskan (bbox `[x,y,w,h]` pojok kiri-atas, `category_id`, `image_id`). Nama file tile dijelaskan baik (`README.md:22`, `laporan/LAPORAN.md:72-75`). |
| Metadata citra (resolusi, jumlah, split bawaan) | ✅ | `notebooks/01_audit_split_eda.ipynb` sel 4 output: `ukuran gambar unik: [(1024, 1024)]`, `[train] gambar di disk=1803 … anotasi=262811`, `[val] 500 … 32846` | Jumlah & resolusi terbukti dari output tersimpan. |

### 2.2 Praproses

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Ekstraksi RoI dari bbox, koordinat benar | ✅ | `src/preprocess.py:66-72`; `src/split.py:122-134` (offset mosaik + margin) | Crop = bbox + `pad`, `pad = min(16, max(0, margin))` (`src/split.py:156`). Koordinat lokal tile + offset mosaik dipakai benar. |
| Bbox di luar batas / nol / sangat kecil | ✅ | `src/audit.py:179-184` (`_bbox_valid`), hasil `bbox_invalid = 0` (`outputs/reports/audit_train.md:12`); `src/split.py:293-321` (`cek_manifest` meng-assert crop di dalam tile) | Padding otomatis mengecil untuk 67 pohon dekat tepi (diverifikasi: 67 baris `pad<16`, 0 baris `pad=0`). Lebar bbox minimum di data 25 px (`eda_ringkasan.md:24-26`); tidak ada ambang buang, tetapi tidak ada crop rusak. |
| Resize 224×224 | ✅ | `src/preprocess.py:70` (Lanczos), `cek_hasil` assert `size == (224,224)` (`src/preprocess.py:134`); 5.077 file di `dataset/processed/` | Diverifikasi: 3553/762/762 crop. |
| Normalisasi mean/std ImageNet | ✅ | `src/dataset.py:28-29`, dipakai `transform_train`/`transform_eval` (`:36-57`); `src/inference.py:24-34` | Benar dan konsisten dengan bobot pra-latih. Tidak diterapkan saat simpan crop (alasan tepat: JPEG 8-bit). |
| Penanganan data hilang/tidak konsisten + jumlahnya dicatat | ✅ | `src/audit.py` (8 pemeriksaan), `outputs/reports/audit_train.md`, `audit_val.md`; `src/preprocess.py:98-100` (`tile_hilang` dihitung) | Diverifikasi ulang: 2196 tile train hilang, 144.071 anotasi terdampak (cocok dengan laporan). |
| Duplikat | ✅ | `src/audit.py:169-174` (kunci `image_id+category_id+bbox`), 0 temuan | Dedup lintas-tile per pohon lewat pembulatan pusat bbox 8 px (`src/split.py:129-134`). |
| **Split bebas leakage (level objek)** | ✅ | `src/split.py:163-197` (stratified, seed 42); `cek_manifest` (`:293-329`); output `OK: 5077 pohon, tidak ada pohon lintas split` | **Diverifikasi ulang independen**: irisan `pohon_id` train-val/test = 0; 0 crop dengan MD5 identik lintas split; 0 pusat pohon identik (<0,1 px) lintas split. |
| **Split bebas leakage (level piksel)** | 🟡 | Perhitungan audit: 581/762 crop val (76,2%) dan 587/762 crop test (77,0%) berasal dari **tile sumber yang juga dipakai train**; tumpang tindih crop dengan crop train terdekat: median 20,9%, p90 29,5%, maks 47,1% | Sudah diakui (`src/split.py:16-19`, `split_ringkasan.md:18-20`, `LAPORAN.md:214-227`). Objek tidak bocor, konteks piksel bocor. Klaim "pemisahan spasial akan membuang sebagian besar data" (LAPORAN:222-225) **TIDAK TERVERIFIKASI** — angka "kelompok terbesar 1.508 pohon" tidak punya skrip/output pendukung di repo. |
| Stratified + seed dikunci | ✅ | `src/split.py:163-197`; `config.py:44` `SEED=42`; distribusi per split di `split_ringkasan.md:5-9` | Stratifikasi per kelas, kelas langka diproses lebih dulu. |

### 2.3 EDA

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Distribusi per kelas (tabel + plot) | ✅ | `outputs/reports/eda_distribusi.csv`, `eda_ringkasan.md:5-9`, `outputs/figures/eda_distribusi_kelas.png`; angka: train H 2925 / S 582 / Y 40 / D 6 | Angka cocok dengan manifest (dihitung ulang). |
| Visualisasi contoh per kelas | ✅ | `src/eda.py:253-292`; `outputs/figures/eda_contoh_citra.png` (6 per kelas) | — |
| Analisis tertulis imbalance → keputusan teknis | ✅ | `eda_ringkasan.md:28-38`; `src/eda.py:356-369`; `LAPORAN.md:243-256` | Dihubungkan eksplisit ke: metrik utama F1 macro, weighted loss, weighted sampler, dan pembacaan per kelas. |
| Distribusi kelas per split | ✅ | `eda_ringkasan.md:5-9`; `split_ringkasan.md` | Rasio imbalance per split juga dilaporkan (487,5:1 train). |

### 2.4 Pemodelan

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Swin-T pretrained ImageNet aktif | ✅ | `src/model.py:53-54` (`Swin_T_Weights.IMAGENET1K_V1`); **diverifikasi audit**: 183/185 layer identik byte-per-byte dengan bobot resmi, hanya `head.weight`/`head.bias` berbeda | Klaim di `LAPORAN.md` §7.1 dan `notebooks/02_pelatihan.ipynb` sel markdown 5 benar — tetapi **tidak ada sel kode** yang membuktikannya di notebook (klaim tanpa eksekusi). |
| Head diganti jadi **5** output | ⚠️ | `src/model.py:57` `nn.Linear(in_features, jumlah_kelas)`; `src/config.py:41` `NAMA_KELAS = ["Healthy","Smallish","Yellowish","Dead"]` | Model 4 kelas. Deviasi dari tugas, dijelaskan di `LAPORAN.md:91-97`. Saat audit, `README.md:3,33-34` masih menulis 5 kelas — **sudah diperbaiki** (§7.1); `docs/PRD.md` masih 5 kelas. |
| LR kecil ~1e-4, optimizer/scheduler/epoch/batch/freeze tercatat | ✅ | `config.py:55-63`; `src/train.py:153-157` (AdamW, cosine, wd 0.05); `run_r*.json`; `LAPORAN.md:321-336` | Tiga skema unfreeze diuji, parameter dilatih dilaporkan (3.076 / 15.371.188 / 27.522.430). |
| Augmentasi hanya train | ✅ | `src/dataset.py:124-126` (`augmentasi = split == "train"`); `transform_eval` tanpa augmentasi (`:50-57`); `evaluate.py:313` memanggil `buat_dataloader("test")` | Tidak ada kebocoran augmentasi. |
| Penanganan imbalance non-augmentasi | ✅ | `src/dataset.py:128-136` (WeightedRandomSampler), `:149-158` (class weight), `src/train.py:147-151`; hasil R4 vs R5 di `eksperimen_perbandingan.md` | Dua teknik dibandingkan secara eksperimen. |
| Hyperparameter tuning di validation set | 🟡 | `src/train.py:140,180,194` (semua seleksi pakai `loader_val`); `eksperimen_perbandingan.md:9-13` | **Benar memakai val, tetapi grid sangat sempit.** FR-19 meminta LR, batch size, weight decay, skema unfreeze, intensitas augmentasi. Yang divariasikan hanya: unfreeze (3), imbalance (2), LR (1e-4 vs 5e-5). Batch size (32) dan weight decay (0,05) tetap; intensitas augmentasi tidak divariasikan. LR 5e-5 **hanya** diuji bersama `stage4` → efek LR tidak terisolasi. Tidak ada tabel grid/justifikasi pemilihan rentang. |
| Model final di train, checkpoint terbaik dari val | ✅ | `src/train.py:194-215` (`f1_val > f1_terbaik + MIN_DELTA` → `torch.save`); `run_r5_sampler.json`; `eval_final.json` epoch 6 | Saat audit ada 8 checkpoint (110 MB masing-masing). Setelah §7.2 hanya `r5_sampler.pt` yang tersisa. |
| Reproducibility: seed, versi, environment | 🟡 | `src/train.py:44-51` (seed Python/NumPy/Torch/CUDA); `pyproject.toml` + `uv.lock` (torch 2.11.0+cu128 terpasang) | Seed dikunci, tetapi `torch.backends.cudnn.deterministic` tidak diset (hanya `benchmark=False`) → hasil belum tentu bit-identik. Versi library tidak dicetak di `run_*.json`; `requirements.txt` sengaja dihapus (README:120). |

### 2.5 Evaluasi (test set)

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Prediksi pada test yang tidak dipakai tuning | ⚠️ | `outputs/reports/eval_test_r1_head.json` … `eval_test_r4_wloss.json` (4 run pada test); R5 tanpa TTA di `eksperimen_test.md:22`; `eval_final.json` (TTA) | Pemilihan model tetap di val (benar), tetapi test sudah dipakai 6 kali untuk **membandingkan konfigurasi**. Lihat §3 temuan kritis #1. |
| Metrik lengkap (Acc, P, R, F1 macro+weighted, CM) | ✅ | `src/evaluate.py:85-101`, `eval_final.md:9-18`, `eval_cm_final.png` | Semua ada. **Dihitung ulang dari checkpoint**: acc 0,9685 / P-macro 0,8642 / R-macro 0,9127 / F1-macro 0,8844 / F1-weighted 0,9692 → cocok persis. |
| Laporan per kelas (termasuk minoritas) | ✅ | `eval_final.md:22-27`; `src/evaluate.py:104-127` | Healthy 0,9824 · Smallish 0,9237 · Yellowish 0,6316 (n=8) · Dead 1,0000 (n=2). |
| Grafik training (loss/acc train vs val) | ✅ | `src/evaluate.py:182-231`; `outputs/figures/eval_curve_{r1..r5,final}.png` | `eval_curve_final.png` identik byte-per-byte dengan `eval_curve_r5_sampler.png` (MD5 sama) — wajar, run yang sama. |
| Indikasi overfitting dianalisis | 🟡 | `hist_r2_all.csv`: loss train 0,0246 vs val 0,1477 (epoch 14), val naik sejak epoch 9 | Kurva ada, **pembahasan overfitting tidak ada** di `LAPORAN.md` §8.3 maupun §10. Padahal R2 adalah bukti overfitting paling jelas di proyek ini. |
| Analisis error (contoh salah, pasangan tertukar) | 🟡 | `LAPORAN.md:432-441` + tabel CM `:425-430`; dihitung ulang: CM = `[[615,8,4,0],[9,115,1,0],[1,1,6,0],[0,0,0,2]]` → cocok | Angka dan pola (Healthy↔Smallish) benar. **Tidak ada satu pun gambar contoh misklasifikasi** (tidak ada figur crop yang salah). |

### 2.6 Interpretasi dan diskusi

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Kesimpulan berbasis angka aktual | ✅ | `LAPORAN.md:534-548` | Semua angka konsisten dengan artefak. |
| Pembahasan imbalance + bukti per kelas | ✅ | `LAPORAN.md:456-463`; perbandingan R1 (F1 0,459) vs R5 (0,779) | Argumen kuat: pemilihan metrik lebih berpengaruh daripada teknik imbalance. |
| Perbandingan kualitatif (kelompok lain / literatur) | 🟡 | `LAPORAN.md:511-530` (tabel ResNet-50 / EfficientNet-B0 / ViT-Base) | Berbasis literatur saja, tanpa angka pembanding dari kelompok lain. Checklist mengizinkan "dan/atau literatur", tetapi FR-28 menyebut "berdasarkan literatur **atau presentasi**" — belum ada bukti pembanding kuantitatif. |

### 2.7 Luaran

| Butir | Status | Bukti | Catatan |
|---|---|---|---|
| Draf laporan | 🟡 | `laporan/LAPORAN.md` (28 KB, ~4.130 kata, 12 bab + lampiran) | Isi lengkap dan bermutu. Tetapi: **tanpa cover/identitas kelompok**, tanpa daftar isi, dan **tidak ada `.docx`/`.pdf`** → Cambria 12, spasi 1,5, A4, margin, batas 20 halaman **TIDAK TERVERIFIKASI**. |
| Kode terdokumentasi & reproducible | 🟡 | `src/*.py` (docstring bahasa Indonesia, `python -m src.x`), `README.md:95-116`, `uv.lock` | Tidak ada path hardcoded laptop (diverifikasi: hanya `src/config.py:9` `Path(__file__).resolve().parents[1]`). **Tetapi `notebooks/01_audit_split_eda.ipynb` tidak dieksekusi penuh**: sel kode ke-6 dan seterusnya punya `execution_count = None` padahal outputnya ada (audit, split, crop, EDA) → output tersimpan berasal dari sesi lain, urutan sel tidak konsisten dengan state tersimpan. `README.md:77` ("semua sudah dieksekusi") tidak akurat. |
| Slide presentasi | ❌ | `find -iname "*slide*" -o -iname "*.pptx" -o -iname "*.key"` → hanya file di `.venv`/`node_modules` | Tidak ada. Target 15 menit belum punya bahan. |

---

## 3. Temuan kritis

### T1 — Test set dipakai berulang, sementara laporan menyatakan "sekali" · **Severity: Tinggi**

Bukti:
- `outputs/reports/eval_test_r1_head.json`, `eval_test_r2_all.json`, `eval_test_r3_stage4.json`, `eval_test_r4_wloss.json` — empat evaluasi test (mtime 2026-11-24 00:08–00:09).
- `outputs/reports/eksperimen_test.md:14-34` — tabel kelima run pada **test**, termasuk R5 (0,8750) yang tidak punya JSON sendiri.
- `outputs/reports/eval_final.json` (mtime 2026-11-24 21:14) — evaluasi test lagi dengan TTA.
- `LAPORAN.md:384` dan `README.md:110` — "Test set dipakai **sekali**".

Dampak: klaim generalisasi pada laporan tidak sah secara metodologis. Yang menyelamatkan: pemilihan konfigurasi tetap memakai val (`eksperimen_perbandingan.md:9-13`), dan pengakuan jujur ada di `eksperimen_test.md:3-8`. Tetapi dua dokumen saling bertentangan.

**Status per 2026-11-26:** belum diperbaiki. Ini masih tindakan prioritas #3.

### T2 — Kelas 5 → 4 tidak dikomunikasikan ke pengampu, dan README masih menulis 5 · **Severity: Tinggi**

- `src/config.py:41` hanya 4 kelas; `docs/PRD.md:19,89-93` masih mensyaratkan 5 output (`nn.Linear(..., 5)`); `README.md:3,33-34` saat audit juga (sudah diperbaiki, §7.1).
- Justifikasi ada di `LAPORAN.md:91-97` (rilis data tidak memuat Mismanaged). Secara teknis benar: diverifikasi dari JSON, kategori hanya `Dead, Healthy, Grass, Small, Yellow`.
- Risiko: butir rubrik "ganti head ke 5 kelas" dinilai tidak terpenuhi, dan README yang dibaca penguji justru menjanjikan 5 kelas.

**Status per 2026-11-26:** README sudah diperbaiki (§7.1). Risiko rubrik **belum** diselesaikan — `docs/PRD.md` masih mensyaratkan 5 kelas dan belum ada bukti komunikasi ke pengampu.

### T3 — Laporan belum berbentuk dokumen sesuai ketentuan · **Severity: Tinggi (administratif)**

`laporan/LAPORAN.md` saja; tidak ada `.docx`/`.pdf`; tanpa cover, tanpa penomoran halaman. Semua ketentuan format (Cambria 12, spasi 1,5, A4, margin normal, kode Courier New 10, maks 20 halaman) belum dapat diverifikasi.

**Status per 2026-11-26:** belum diperbaiki.

### T4 — Slide presentasi tidak ada · **Severity: Tinggi**

Tidak ada artefak slide. 10% bobot nilai tanpa bahan.

**Status per 2026-11-26:** belum diperbaiki. Ini celah terbesar yang tersisa.

### T5 — Klaim angka TTA tidak konsisten antar bagian laporan · **Severity: Sedang**

- `LAPORAN.md:389` dan `notebooks/03_evaluasi.ipynb` sel markdown 3: "0,7793 → **0,8240**".
- `LAPORAN.md:498` dan `eksperimen_ensemble.md:21`: "**0,8329**".
- Dihitung ulang oleh audit pada val: flip-H saja 0,8240; **TTA sebagaimana diimplementasikan** (rata-rata softmax asli+flip-H, `src/inference.py:48-51`) = **0,8329**.
- Angka "gabungan keduanya 0,8088" (`LAPORAN.md:390`, `inference.py:9-10`) **tidak dapat direproduksi**: rata-rata tiga pandangan memberi 0,8178.
- `LAPORAN.md:182` "4.676 dari 4.703 pohon val (99,4%)" — angka 4.703 **cocok** bila `Grass` ikut dihitung sebagai pohon; hitung ulang audit memberi 4.691 dari 4.703 (99,7%), bukan 4.676/99,4%. Selisih 15 pohon.
- `LAPORAN.md:184` "Satu pohon muncul rata-rata di 23 tile train … (maksimum 32)" — rata-rata 23,4 **cocok**; **maksimum 32 tidak cocok** (hitung ulang: 60 tile di disk, 121 tile bila semua tile JSON dihitung).
- `LAPORAN.md:131` "5.148 pohon di JSON train" — hitung ulang: 5.119 (tanpa Grass) / 5.160 (dengan Grass). Selisih 29 tidak dapat dijelaskan.
- **Yang justru terverifikasi**: klaim `LAPORAN.md:180-182` "64.074 pasangan tile train–val berjarak <1.024 px" **cocok persis** bila jarak diartikan Chebyshev (`|dx|<1024 dan |dy|<1024`); dengan jarak Euclidean angkanya 52.768. Klaim korelasi 0,996 / MAE 1,28 pada pasangan `44000_4000_1823_491.jpg` (val) vs `44000_4000_1821_495.jpg` (train) juga **terverifikasi persis** (dihitung ulang: 0,9961 dan 1,28).

### T6 — Checkpoint `r8_lr5e5.pt` tanpa dokumentasi · **Severity: Sedang**

`outputs/models/r8_lr5e5.pt` (mtime 2026-11-24 15:21) ada, isinya `skema=all, lr=5e-5, sampler=True, epoch=2, val F1=0,7635`. Tidak ada `run_r8_*.json`, `hist_r8_*.csv`, dan tidak disebut di laporan/README. Artefak eksperimen yatim — penguji bisa menganggap laporan tidak melaporkan semua run.

**Status per 2026-11-26:** ✅ selesai — checkpoint dihapus (§7.2).

### T7 — Hyperparameter tuning jauh di bawah FR-19 · **Severity: Sedang**

Hanya 5 run; batch size, weight decay, dan intensitas augmentasi tidak pernah divariasikan; LR hanya 2 nilai dan terkunci dengan skema unfreeze. Tidak ada tabel grid, tidak ada justifikasi pemilihan rentang. `LAPORAN.md:328-336` menyebutnya "lima konfigurasi dibandingkan" — jujur, tetapi klaim "hyperparameter tuning" lemah.

### T8 — Tumpang tindih piksel lintas split dibiarkan, dan justifikasinya tidak terbukti · **Severity: Sedang**

77% crop test berasal dari tile yang juga dipakai train; overlap crop median 20,9%, maks 47,1% (dihitung ulang, cocok dengan `split_ringkasan.md:19`). Sudah diakui sebagai keterbatasan. Namun argumen "pemisahan spasial akan membuang sebagian besar data / komponen terbesar 1.508 pohon" (`LAPORAN.md:222-225`) **tidak punya skrip maupun output** — tidak dapat diverifikasi, padahal itu justifikasi utama untuk tidak melakukan split per-mosaik/blok.

### T9 — Tidak ada contoh visual kesalahan klasifikasi · **Severity: Sedang**

Analisis error hanya berupa angka (`LAPORAN.md:432-441`). Rubrik "analisis error (contoh salah klasifikasi)" biasanya mengharapkan gambar. Tidak ada figur crop yang salah prediksi, tidak ada skrip yang menyimpannya.

### T10 — Notebook 01 tidak dieksekusi utuh · **Severity: Rendah–Sedang**

Sel kode ke-6 dst (`execution_count = None`) tetapi berisi output. State tersimpan tidak konsisten; `README.md:77` mengklaim semua sudah dieksekusi.

**Status per 2026-11-26:** belum diperbaiki. `README.md` sudah tidak mengklaim notebook 01 "sudah dieksekusi", tetapi notebook 01 sendiri belum dijalankan ulang.

### T11 — `docs/PRD.md` di-ignore Git · **Severity: Rendah**

`.gitignore` memuat baris `docs` → spesifikasi proyek tidak ikut ter-versi. Bersama `*.pt`, checkpoint juga tidak masuk repo (wajar karena 110 MB), tetapi tidak ada instruksi regenerasi eksplisit selain perintah CLI.

**Status per 2026-11-26:** belum diperbaiki — `docs` masih ada di `.gitignore:76`. Perlu dihapus sebelum `git add docs/`, kalau tidak PRD tetap tidak ikut ter-commit.

### T12 — Riwayat Git tidak dapat diverifikasi · **Severity: Rendah (keterbatasan audit)**

Setiap perintah `git` di lingkungan ini mengembalikan output tetap `clean — nothing to commit` (termasuk `git log`, `git ls-files`, `git check-ignore`), padahal `.git/HEAD` menunjuk `refs/heads/main` = `c358634`. Status working tree yang dilaporkan harness di awal sesi menunjukkan banyak file `M`/`??`. Karena itu pemetaan commit → artefak **TIDAK TERVERIFIKASI**.

**Status per 2026-11-26:** ✅ teratasi. `git diff --name-only`, `git ls-tree -r HEAD --name-only`, dan GitHub API bisa membaca status; lihat §7.6.

---

## 4. Estimasi dampak ke bobot nilai (kondisi awal)

Tabel ini adalah penilaian saat audit pertama. Untuk status setelah tindak lanjut, lihat §7.7.

| Komponen (bobot) | Kondisi | Estimasi kehilangan | Alasan utama |
|---|---|---|---|
| Praproses & EDA (20%) | Kuat: audit 8 pemeriksaan, crop+padding benar, split per pohon terverifikasi, EDA lengkap dengan angka | −2 s.d. −3 poin | T7/T8: overlap piksel lintas split tanpa bukti kuantitatif untuk menolak split spasial |
| Pemodelan & Tuning (25%) | Kuat secara teknis, lemah secara cakupan tuning | −4 s.d. −5 poin | T2 (4 vs 5 kelas), T7 (grid tuning sempit), T6 (run tak terdokumentasi) |
| Evaluasi & Analisis (30%) | Metrik lengkap dan akurat, tetapi protokol test tercemar dan analisis error tanpa visual | −4 s.d. −6 poin | T1, T5, T9 |
| Laporan & Kode (15%) | Isi baik, bentuk belum memenuhi ketentuan | −4 s.d. −5 poin | T3 (belum docx/PDF, tanpa cover), T10, T11 |
| Presentasi (10%) | Tidak ada artefak | −10 poin | T4 |
| **Total perkiraan** | | **≈ −24 s.d. −29 poin → nilai ≈ 71–76** | |

Jika T3 dan T4 diselesaikan tanpa mengubah isi teknis, perkiraan naik ke **≈ 85–88**.

---

## 5. Daftar tindakan prioritas

Urut dari paling berdampak. Format: **apa** → **di mana**.

1. **Buat slide 15 menit** (12–16 slide): masalah, dataset & temuan leakage, split per pohon, arsitektur, 5 eksperimen (tabel val), hasil test + CM, analisis error, keterbatasan. → file baru `laporan/SLIDE.md` lalu ekspor ke `.pptx`.
2. **Konversi laporan ke `.docx` sesuai ketentuan**: tambah cover (judul, kelompok, anggota, NIM, mata kuliah, dosen), Cambria 12, spasi 1,5, A4, margin normal, nomor halaman, kode Courier New 10, cek ≤20 halaman isi. → `laporan/LAPORAN.md` → `laporan/LAPORAN.docx`.
3. **Perbaiki klaim protokol test di laporan utama**: ganti "test set dipakai sekali" dengan kronologi jujur — "test dipakai untuk evaluasi final; sebelumnya 5 checkpoint juga diuji pada test untuk perbandingan (lihat Lampiran), sehingga angka test tidak sepenuhnya netral; pemilihan model tetap di val". → `laporan/LAPORAN.md:384`, `README.md:110`.
4. **Samakan semua angka TTA**: pakai 0,8329 sebagai hasil TTA yang benar-benar diimplementasikan; hapus/perbaiki 0,8240 dan 0,8088; perbaiki 4.676/4.703 → 4.691/4.703; perbaiki 5.148 → 5.119; perbaiki "maksimum 32 tile" → 60. → `laporan/LAPORAN.md:131,182,184,389-390`; `notebooks/03_evaluasi.ipynb` sel markdown 3; `src/inference.py:9-10`.
5. **Perbaiki README**: 5 kelas → 4 kelas, `nn.Linear(..., 5)` → `nn.Linear(..., 4)`, tambahkan catatan Mismanaged di bagian Model. → `README.md:3,33-34`. **✅ Selesai (§7.1).**
6. **Putuskan & eskalasi kelas ke-5**: tanyakan ke dosen/asisten apakah 4 kelas diterima; bila ya, minta persetujuan tertulis dan kutip di laporan; bila tidak, siapkan rencana (mis. head 5 kelas dengan kelas ke-5 tanpa sampel tidak bermakna — jelaskan). → `docs/PRD.md` FR-15, `laporan/LAPORAN.md` §2.2.
7. **Tambahkan gambar contoh misklasifikasi** (4–8 crop: Healthy→Smallish, Smallish→Healthy, Healthy→Yellowish) dengan label aktual/prediksi/confidence. → skrip kecil di `src/evaluate.py` (fungsi baru) + figur di `outputs/figures/`.
8. **Tambahkan paragraf overfitting** berbasis `hist_r2_all.csv` (train 0,025 vs val 0,148) dan `hist_r4_wloss.csv` (val 0,60). → `laporan/LAPORAN.md` §8.3.
9. **Dokumentasikan atau hapus `r8_lr5e5.pt`**: tambahkan baris di tabel eksperimen (val F1 0,7635 @epoch 2, LR 5e-5) atau hapus checkpoint. → `outputs/models/`, `eksperimen_perbandingan.md`. **✅ Selesai: dihapus bersama 6 checkpoint lain (§7.2).**
10. **Perluas bukti split spasial**: tulis skrip kecil yang menghitung komponen terhubung pohon (klaim 1.508) dan simpan outputnya, ATAU jalankan split per-mosaik (3 mosaik, semua kelas ada di tiap mosaik: 44000_16000, 44000_4000, 52000_20000) sebagai eksperimen pembanding. → `src/split.py` + `outputs/reports/`.
11. **Jalankan ulang notebook 01 sampai selesai** (Restart & Run All) agar `execution_count` berurutan dan output konsisten. → `notebooks/01_audit_split_eda.ipynb`.
12. **Tambah sel kode verifikasi bobot pretrained** (183/185 layer identik) agar klaim di sel markdown punya bukti eksekusi. → `notebooks/02_pelatihan.ipynb`.
13. **Perluas tuning** minimal: LR {5e-5, 1e-4} × skema {all, stage4} dengan imbalance tetap sampler (4 run, ~30 menit total di RTX 4050). → `src/train.py` CLI, tabel di `eksperimen_perbandingan.md`.
14. **Hapus `docs` dari `.gitignore`** agar PRD ikut terversi. → `.gitignore`.
15. **Set `torch.backends.cudnn.deterministic = True`** dan catat versi torch/torchvision di `run_*.json`. → `src/train.py:44-51,234-252`.
16. **Push kode terbaru ke GitHub** agar notebook Colab memakai versi terkini (`src/inference.py`, `evaluasi(..., tta=)`). Tanpa ini, Run All tetap jalan tetapi evaluasi tanpa TTA. → `git push origin main`, lihat §7.6.

---

## 6. Pertanyaan terbuka

1. **Apakah 4 kelas diterima pengampu?** Tidak ada bukti komunikasi dengan dosen/asisten di repo. Ini menentukan apakah T2 adalah "deviasi yang diizinkan" atau "butir rubrik gagal".
2. **Apakah split per-mosaik benar-benar tidak mungkin?** Ketiga mosaik memuat keempat kelas (44000_16000: H1207/S155/Y11/D6; 44000_4000: H1732/S86/Y29/D2; 52000_20000: H1240/S591/Y16/D2), jadi *leave-one-mosaic-out* secara statistik layak — bertentangan dengan klaim "akan membuang sebagian besar data". Perlu keputusan tim, dan bila ditolak, perlu bukti kuantitatif.
3. **Berapa nomor halaman laporan saat ini?** Tidak dapat dihitung dari Markdown; perlu konversi dulu untuk memastikan ≤20 halaman isi.
4. **Apakah R5 tanpa TTA (0,8750) punya artefak?** Tidak ada `eval_test_r5_sampler.json`; angka hanya muncul di tabel `eksperimen_test.md:22`. Provenance tidak terlacak.
5. **Apakah `r8_lr5e5.pt` bagian dari eksperimen yang diniatkan dilaporkan?** Tidak ada jejak di laporan/README. **Sudah diputuskan: dihapus (§7.2).**
6. **Riwayat Git & status commit**: saat audit pertama tidak dapat dibaca (perintah `git status`/`git log` di shell mengembalikan output tetap). **Sudah teratasi** lewat `git diff --name-only`, `git ls-tree -r HEAD --name-only`, dan GitHub API (§7.6): commit `c358634` di `main` **belum** memuat `src/inference.py`, `src/ensemble.py`, `backend/`, `frontend/`, `laporan/`, `notebooks/00_alur_lengkap_colab.ipynb`. Perlu `git push` sebelum Colab memakai versi terbaru.
7. **Target 15 menit presentasi**: belum ada rencana pembagian waktu/slide; apakah demo aplikasi (`backend/` + `frontend/`) akan ditampilkan? Ini belum masuk laporan sama sekali.

---

## 7. Log tindak lanjut (putaran kedua, 2026-11-26)

Bagian ini mencatat perubahan yang dikerjakan setelah audit pertama. Status estimasi kelengkapan diperbarui di §7.7.

### 7.1 README: 5 kelas → 4 kelas · ✅ Selesai

| Lokasi | Perubahan |
|---|---|
| `README.md:3` | "Klasifikasi 5 kelas" → "4 kelas" |
| `README.md:33-36` | Head 4 kelas, `nn.Linear(..., 4)`, ditambah alasan Mismanaged |
| `README.md:14-21` | Tabel kelas diurutkan sesuai `config.NAMA_KELAS`; Mismanaged ditandai "tidak ada di rilis data, tidak dipakai" |

Tidak ada lagi string "5 kelas" di README. `docs/PRD.md` **masih** mensyaratkan 5 kelas (keputusan tim/dosen, belum disentuh).

Tambahan kecil di putaran kedua: `README.md` bagian "Modul yang sudah jadi" (sekitar baris 95-102) diperbarui — jumlah notebook menjadi empat, alur notebook 00 menyebut langkah inferensi, dan catatan menyebut semua nilai sudah diisi bawaan sehingga cukup `Runtime > Run all`.

### 7.2 Pembersihan checkpoint · ✅ Selesai

Dipertahankan **`outputs/models/r5_sampler.pt`** (model final, 106 MB). Dihapus: `r1_head`, `r2_all`, `r3_stage4`, `r4_wloss`, `r6_seed43`, `r7_seed44`, `r8_lr5e5` (7 file, 737 MB). Folder `outputs/models/` turun dari 843 MB → 106 MB.

Terverifikasi: `eval_final.json` masih menunjuk `r5_sampler.pt` yang ada; `backend/main.py:51` `CHECKPOINT_DEFAULT = "r5_sampler.pt"` tidak terpengaruh.

Referensi contoh yang ikut diperbaiki agar tidak menunjuk file hilang: `README.md` (perintah ensemble + catatan latih ulang `r6_seed43`), `backend/README.md:40`, `backend/main.py:218`, `src/ensemble.py:11`.

**Konsekuensi:** perbandingan 5 konfigurasi dan ensemble tidak bisa dijalankan ulang tanpa training ulang; angka historis di `outputs/reports/*` tetap ada sebagai catatan.

### 7.3 Notebook baru: `notebooks/00_alur_lengkap_colab.ipynb` · ✅ Dibuat

Pipeline penuh dari nol untuk Google Colab T4: cek GPU → ambil kode → dependensi → dataset → audit → split per pohon → crop 224 → EDA → latih 5 run → pilih dari validation → evaluasi test → inferensi → simpan artefak ke Drive.

Keputusan teknis: tidak memakai `uv sync` di Colab (torch cu128 bentrok dengan CUDA bawaan Colab); bekerja di `/content` (Drive lambat untuk 5077 crop + checkpoint 106 MB); loop latih melewati run yang sudah selesai sehingga bisa dilanjutkan.

### 7.4 Anotasi notebook 00 · ✅ Selesai

- 14 sel kode diberi markdown format **Tujuan / Penjelasan / Input-Output / Yang perlu diperhatikan** + 27 komentar `#` di dalam kode.
- Struktur 13 bagian; bagian 7 (dataset/augmentasi), 8 (model), 9 (konfigurasi latihan) dijelaskan sebagai markdown karena logikanya di `src/`. Bagian 12 kemudian mendapat sel kode inferensi (§7.5), sehingga totalnya 14 bagian dan 15 sel kode.
- Daftar Isi berisi tujuan, 12 istilah teknis, diagram alur, estimasi runtime (awalnya 45–60 menit; §7.6 memperbaruinya menjadi 50–65 menit setelah menambah waktu unduh dataset), cara menjalankan, batas sesi Colab.
- Tujuh temuan audit ditandai ⚠️ di sel terkait (5 kelas vs 4, test dipakai sekali, tuning sempit, inferensi belum ada, klaim pretrained tanpa sel eksekusi, tile penuh, tumpang tindih piksel). Catatan "inferensi belum ada" sudah tidak berlaku setelah §7.5 dan sudah diganti di notebook.
- Salinan cadangan `notebooks/00_alur_lengkap_colab_BACKUP.ipynb` (22.756 byte) disimpan sebelum edit.
- Sisa rujukan lama di **teks pesan `assert`** (mis. `"Jalankan bagian 8 dulu."` di dua sel) sengaja **tidak** diubah, karena perubahan di dalam kode akan mengubah output perintah yang gagal. Pesan itu hanya muncul bila langkah sebelumnya belum dijalankan.
- Diverifikasi: AST setiap sel kode identik dengan backup (`ast.dump` per sel).

### 7.5 Sel inferensi · ✅ Selesai

Bagian 12 kini punya satu sel kode "Langkah 13": memuat checkpoint sekali (`state_dict` + `nama_kelas` + `skema`), membangun ulang model dengan `pretrained=False`, `model.eval()`, fungsi `prediksi_citra(path, tta=True)` ber-`@torch.inference_mode()`, tabel peluang semua kelas, dan tampilan gambar 224×224.

Dijalankan nyata di mesin lokal: crop test Healthy → `Healthy (p=1.0000)`; crop Yellowish → `Yellowish (p=0.6813)`. Langkah setelahnya dinomori ulang (Drive → 14, ringkasan → 15).

### 7.6 Penyiapan Run All · ✅ Selesai

| Perubahan | Detail |
|---|---|
| Ambil kode | `REPO_URL` diisi repo publik `r3nddy/kelompok4-mopad-swin-t-classification` → clone langsung, tanpa mount Drive |
| Dataset | `GDRIVE_FOLDER_ID = 17I8HVrGo812vpMdD2EKrkdw_61NVrUfb` (folder resmi MOPAD Site 2, publik) → `gdown` mengunduh 2305 file ±900 MB |
| Simpan hasil | zip dibuat di `/content` dulu, penyalinan ke Drive dibungkus `try/except` → menolak izin Drive tidak menggagalkan notebook |
| Dependensi | cek `matplotlib >= 3.9` dengan pesan restart yang jelas |
| Kompatibilitas repo lama | sel evaluasi mendeteksi dukungan `tta` lewat `inspect.signature`; sel inferensi punya fallback transformasi identik bila `src/inference.py` belum ada |

Bukti pengujian:
- Repo publik dapat di-clone (`git ls-remote` → `c358634`, visibility `public`).
- Folder Drive MOPAD bisa diunduh tanpa cookie (uji nyata, 46 MB, struktur `annotations/` + `train2017/` benar).
- Pipeline penuh dijalankan pada **repo versi lama**: audit → split 5077 pohon (0 lintas split) → crop 5077 file → EDA → evaluasi (acc 0,9659, tanpa TTA karena repo lama) → inferensi OK.
- `nbformat.validate` lolos; 15/15 sel kode `compile()` OK.

**Riwayat Git:** `git ls-tree -r HEAD --name-only` + GitHub API menunjukkan `HEAD = c358634` (= `origin/main`) **belum** memuat `src/inference.py`, `src/ensemble.py`, `notebooks/00_alur_lengkap_colab.ipynb`, `backend/`, `frontend/`, `laporan/`. Tanpa `git push`, notebook tetap jalan tetapi evaluasi di Colab berjalan tanpa TTA (F1 macro 0,8750, bukan 0,8844).

### 7.7 Status estimasi setelah tindak lanjut

| Komponen | Sebelum | Sesudah | Sisa celah |
|---|---|---|---|
| Praproses & EDA (20%) | −2 … −3 | −2 … −3 | split spasial tanpa bukti kuantitatif |
| Pemodelan & Tuning (25%) | −4 … −5 | −3 … −4 | tuning masih sempit; `docs/PRD.md` 5 kelas; checkpoint pembanding dihapus |
| Evaluasi & Analisis (30%) | −4 … −6 | −3 … −5 | klaim "test sekali" masih belum diperbaiki di `LAPORAN.md`; analisis error tanpa gambar |
| Laporan & Kode (15%) | −4 … −5 | −2 … −3 | laporan masih `.md` tanpa cover; notebook 01 belum dieksekusi penuh |
| Presentasi (10%) | −10 | −10 | **slide belum ada** |
| **Total** | ≈ −24 … −29 | **≈ −20 … −25 → nilai ≈ 75–80** | |

Penyesuaian terbesar berasal dari kode & notebook (15%) dan penyiapan reproducibility Colab. Tiga pekerjaan yang paling cepat menaikkan nilai masih sama: **slide**, **laporan `.docx` + cover**, dan **kalimat "test dipakai sekali" di `LAPORAN.md:384`**.

Checklist sebelum `git push`. Urutan per commit, dari yang paling independen:

| Urutan | Isi | Catatan |
|---|---|---|
| 0 | hapus baris `docs` dari `.gitignore:76` | **wajib dulu**, kalau tidak `docs/` tetap ter-ignore |
| 1 | `.gitignore`, `pyproject.toml`, `uv.lock` | dependensi backend |
| 2 | `src/inference.py`, `src/ensemble.py` | modul baru, tanpa dependensi internal |
| 3 | `src/evaluate.py` | memakai `src.inference`, jadi setelah #2 |
| 4 | `outputs/reports/*`, `outputs/figures/*` | data hasil, tidak bergantung kode |
| 5 | `notebooks/00_alur_lengkap_colab.ipynb`, `notebooks/01_*.ipynb`, `notebooks/03_*.ipynb` | setelah kode dan hasil ada |
| 6 | `backend/`, `frontend/` | pastikan `node_modules/` dan `.next/` tidak ikut |
| 7 | `laporan/`, `README.md`, `docs/` | dokumentasi |
| 8 | `AUDIT_PROGRESS.md` | commit terakhir |

Setelah semua commit: `git push origin main`, lalu pastikan `git ls-tree -r origin/main --name-only | grep -E "inference|00_alur"` mengeluarkan kedua file.

Jangan commit: `notebooks/00_alur_lengkap_colab_BACKUP.ipynb`, `dataset/`, `outputs/models/*.pt`. Jangan `git add -A`.
