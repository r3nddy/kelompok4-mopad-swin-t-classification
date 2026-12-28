# Klasifikasi Kesehatan Pohon Sawit dari Citra UAV Menggunakan Swin Transformer Tiny

**Kelompok 4 — Proyek Pengganti UTS**
Mata Kuliah: Kecerdasan Buatan / Dasar Kecerdasan Artifisial

---

## Abstrak

Pemantauan kesehatan pohon kelapa sawit secara manual pada skala perkebunan
memakan waktu dan biaya besar. Citra UAV memungkinkan pemantauan per pohon, dan
model pembelajaran mendalam dapat mengklasifikasikan kondisinya secara otomatis.
Proyek ini membangun pengklasifikasi lima kelas kondisi pohon sawit (Healthy,
Smallish, Yellowish, Dead, Mismanaged) dari crop Region of Interest (RoI) dataset
MOPAD menggunakan transfer learning Swin Transformer Tiny pra-latih ImageNet.
Kategori `Grass` pada JSON MOPAD (27 pohon unik) dipetakan ke kelas `Mismanaged`
setelah verifikasi visual menunjukkan mayoritas bbox memuat pohon sawit kecil yang
dikelilingi gulma/rumput lebat. Dataset diaudit, dibersihkan, dan dibagi ulang per
pohon unik karena tile MOPAD saling bergeser hanya beberapa piksel sehingga
pembagian per gambar akan membocorkan data. Lima konfigurasi fine-tuning dan
penanganan ketidakseimbangan dibandingkan pada validation set, lalu model terbaik
dievaluasi sekali pada test set. Model terpilih (`r5_sampler`) mencapai akurasi
0,9648, F1-macro 0,7247, dan F1-weighted 0,9642 pada 766 pohon uji, dengan TTA
flip horizontal yang sama dipakai aplikasi (pembanding run 4 kelas sebelumnya:
akurasi 0,9685, F1-macro 0,8844). Kelas mayoritas (Healthy) dan kelas menengah
(Smallish) dikenali dengan baik (F1 0,9825 dan 0,9194), sedangkan kelas langka
(Yellowish n=8, Mismanaged n=4, Dead n=2) memiliki sampel uji terlalu sedikit
sehingga hasilnya belum stabil.

**Kata kunci:** Swin Transformer, transfer learning, MOPAD, klasifikasi citra
UAV, ketidakseimbangan kelas.

---

## 1. Latar Belakang dan Tujuan

### 1.1 Latar Belakang

Kelapa sawit merupakan komoditas perkebunan dengan nilai ekonomi tinggi, dan
kondisi kesehatan tiap pohon memengaruhi produktivitas. Pemeriksaan manual satu
per satu tidak praktis pada areal ribuan hektar. Pesawat nirawak (UAV) dapat
merekam ortomosaik resolusi tinggi yang memuat setiap pohon, tetapi volume
citranya menuntut otomasi.

Pendekatan yang umum adalah deteksi objek untuk menemukan tiap pohon, lalu
klasifikasi kondisi pada crop di sekitar pohon tersebut. Proyek ini mengambil
bagian klasifikasi: diberikan crop RoI per pohon, model menentukan kondisinya.

### 1.2 Tujuan

1. Membangun model klasifikasi kondisi pohon sawit dari crop RoI citra UAV.
2. Menerapkan transfer learning dengan Swin Transformer Tiny pra-latih ImageNet.
3. Menangani dan menganalisis dampak ketidakseimbangan kelas yang ekstrem.
4. Mengevaluasi model secara menyeluruh pada test set yang bebas kebocoran data.

### 1.3 Ruang Lingkup

Termasuk: akuisisi dan audit dataset, ekstraksi RoI, praproses, analisis data
eksploratif, fine-tuning, hyperparameter tuning pada validation set, dan
evaluasi. Tidak termasuk: deteksi objek (YOLO, Faster R-CNN), membangun
arsitektur dari nol, dan machine learning klasik berbasis fitur tabular.

---

## 2. Dataset

### 2.1 Sumber dan Format

Dataset yang digunakan adalah **MOPAD (Multi-class Oil PAlm Detection)** dari
Zheng et al. (2021), tersedia di <https://github.com/rs-dl/MOPAD>. Data dirilis
dalam format COCO dengan folder `train2017/` dan `val2017/` serta anotasi
`instances_train2017.json` dan `instances_val2017.json`. Seluruh citra berukuran
1024 × 1024 piksel dan berasal dari tiga ortomosaik UAV.

Nama file tile berbentuk `{mosaik_x}_{mosaik_y}_{offset_x}_{offset_y}.jpg`.
Empat angka itu bukan nomor urut: dua angka pertama menandai ortomosaik asal,
dua angka berikutnya adalah offset potongan di dalam ortomosaik. Pola ini
penting untuk memahami struktur data dan dibahas pada Bagian 5.

### 2.2 Kategori Aktual

Rilis MOPAD yang dipakai memuat lima kategori: `Dead`, `Healthy`, `Grass`,
`Small`, dan `Yellow`. Setelah pemeriksaan visual pada contact sheet 50 triplet
*anotasi* acak ([`verifikasi_grass_vs_palm.jpg`](../outputs/figures/verifikasi_grass_vs_palm.jpg))
dan 3 tile konteks ([`verifikasi_grass_konteks.jpg`](../outputs/figures/verifikasi_grass_konteks.jpg)),
mayoritas bbox `Grass` memuat tajuk pohon sawit kecil yang dikelilingi
gulma/rumput lebat. *(Catatan: karena hanya ada 27 pohon `Grass` unik, beberapa
pohon muncul berulang pada contact sheet 50 anotasi tersebut.)* Berdasarkan
keputusan tim, seluruh lima kategori dipakai dan `Grass` dipetakan ke kelas
`Mismanaged`:

| Kategori MOPAD | Kelas proyek |
|---|---|
| `Healthy` | Healthy |
| `Small` | Smallish |
| `Yellow` | Yellowish |
| `Dead` | Dead |
| `Grass` | Mismanaged |

**Catatan jujur:** label asli di JSON adalah `Grass`, bukan `Mismanaged`.
Pemetaan `Grass` → `Mismanaged` merupakan asumsi dataset tim berdasarkan
inspeksi visual dan definisi agronomis *mismanaged palm* pada Zheng et al. (2021).
Keterbatasan utamanya: jumlah pohon unik sangat kecil (27 pohon → 19 train / 4 val
/ 4 test) dan median ukuran bbox `Grass` (50 × 50 px) nyaris identik dengan
`Smallish` (50 × 51 px).

---

## 3. Audit Konsistensi Data

Sebelum praproses, dataset diperiksa terhadap delapan jenis ketidakkonsistenan:
gambar di disk yang tidak terdaftar di JSON, entri JSON yang filenya hilang,
gambar tanpa anotasi, anotasi yatim, bounding box tidak valid, `category_id` di
luar daftar, anotasi duplikat, dan gambar korup.

**Tabel 1.** Hasil audit per split.

| Pemeriksaan | train | val |
|---|---:|---:|
| Gambar di disk | 1.803 | 500 |
| Gambar terdaftar di JSON | 3.999 | 500 |
| Anotasi | 262.811 | 32.846 |
| Gambar tak terdaftar di JSON | 0 | 0 |
| Entri JSON dengan file hilang | **2.196** | 0 |
| Gambar tanpa anotasi | 0 | 0 |
| Anotasi yatim | 0 | 0 |
| Bbox tidak valid | 0 | 0 |
| `category_id` di luar daftar | 0 | 0 |
| Anotasi duplikat | 0 | 0 |
| Gambar korup | 0 | 0 |

Satu-satunya masalah adalah **2.196 dari 3.999 tile train tidak tersedia di
disk**; anotasi yang menunjuk file tersebut berjumlah 144.071 dan tidak dapat
dipakai. File asli tidak dihapus dan dataset tidak dimodifikasi. Perlakuan yang
diambil adalah melewati anotasi pada tile yang tidak ada.

Karena satu pohon muncul di puluhan tile (Bagian 5), sebagian besar pohon tetap
terwakili: **5.104 pohon unik** dapat dipakai (termasuk 27 pohon `Mismanaged`
yang dipetakan dari `Grass`).

---

## 4. Praproses

### 4.1 Ekstraksi RoI

Setiap anotasi menghasilkan satu crop. Kotak crop adalah bounding box ditambah
16 piksel konteks di setiap sisi, karena tajuk sawit pada citra UAV umumnya
melewati bbox anotasi. Untuk 67 pohon yang bbox-nya terlalu dekat tepi tile,
padding diperkecil seperlunya (dicatat per pohon pada manifest) agar tidak ada
pohon yang dibuang.

Hasil crop di-resize ke **224 × 224 piksel** dengan interpolasi Lanczos dan
disimpan sebagai JPEG kualitas 92. Total **5.104 crop** dihasilkan (55,0 MB) dan
lolos verifikasi `python -m src.preprocess --cek`.

### 4.2 Normalisasi

Normalisasi ImageNet (`mean = [0.485, 0.456, 0.406]`,
`std = [0.229, 0.224, 0.225]`) **tidak** diterapkan saat penyimpanan crop, karena
JPEG hanya menyimpan nilai 8-bit dan nilai ternormalisasi akan hilang. Normalisasi
dikerjakan saat batch dibaca oleh `DataLoader`.

### 4.3 Augmentasi

Augmentasi hanya diterapkan pada data latih, dengan tiga preset yang bisa dipilih
lewat `--aug` di `src/train.py`:

| Preset | Isi |
|---|---|
| `tanpa` | tanpa augmentasi; hanya normalisasi |
| `sedang` | flip horizontal & vertikal, rotasi ±15°, color jitter penuh (p=1,0) |
| `kuat` | flip H/V, rotasi 90/180/270, translasi 0,05, skala 0,9–1,1, Gaussian blur, jitter p=0,3, sudut terisi abu-abu (128) |

Preset `sedang` adalah transformasi yang dipakai kelima run awal (R1–R5), jadi
angkanya tetap sebanding. Preset `kuat` menambahkan rotasi sudut kanan (tajuk
tidak punya orientasi baku) dan `fill` abu-abu supaya sudut kosong tidak tampak
seperti objek gelap. Intensitas color jitter dapat dipisahkan lewat `--jitter
{tanpa,ringan,penuh}` untuk ablasi.

Flip vertikal masuk akal karena citra UAV adalah pandangan dari atas. Validation
dan test **tidak** diaugmentasi; `buat_dataloader` selalu memakai
`transform_eval()` untuk split selain train, dan `python -m src.dataset`
meng-assert hal itu untuk semua preset.

**Ablasi.** Ketiga level preset dan dua intensitas jitter telah diuji pada
validation set **5 kelas** (Bagian 8.4). Hasilnya dirinci di
`outputs/reports/eksperimen_aug.md`.

---

## 5. Pembagian Data dan Pencegahan Kebocoran

### 5.1 Masalah: Tile Bukan Gambar Independen

Rencana awal adalah membagi data per gambar sumber (tile). Pemeriksaan data
menunjukkan rencana itu keliru. Tile MOPAD dipotong dari ortomosaik yang sama
dengan pergeseran hanya 1–4 piksel, sehingga dua tile bertetangga memuat hampir
seluruh isi yang sama.

Bukti yang ditemukan:

1. Tile val `44000_4000_1823_491.jpg` dan tile train `44000_4000_1821_495.jpg`
   berjarak 4 piksel. Irisan keduanya seluas 1.020 × 1.022 piksel dengan
   korelasi intensitas **0,996** dan rata-rata selisih absolut 1,28 (skala
   0–255).
2. Terdapat 64.074 pasangan tile train–val berjarak kurang dari 1.024 piksel
   pada ortomosaik yang sama.
3. Setelah anotasi digabungkan, **4.676 dari 4.703 pohon di val resmi (99,4%)
   memiliki posisi dan kelas yang identik dengan pohon di train.**
4. Satu pohon muncul rata-rata di 23 tile train dan 7 tile val (maksimum 32).

Konsekuensinya, validation resmi MOPAD tidak dapat dipakai sebagai test set, dan
split per tile akan membuat seluruh metrik evaluasi terlalu optimistis.

**Tabel 1–2 catatan sumber analisis ortomosaik.** Statistik pasangan tile
(64.074 pasangan), irisan val resmi (4.676/4.703), tumpang tindih piksel
tetangga (median ~21%, maks 47%), dan ukuran komponen spasial (1.508 pohon)
diukur pada ortomosaik yang sama saat audit awal (dataset 4 kelas) dan
mencerminkan sifat geometri tile MOPAD; pemetaan `Grass` → `Mismanaged` hanya
menambah 27 pohon unik dari 5.104 total.

### 5.2 Solusi: Split per Pohon Unik

Split dibentuk ulang dengan unit **pohon unik**:

1. Anotasi train dan val MOPAD digabung.
2. Identitas pohon ditentukan oleh ortomosaik asal dan pusat bbox yang dibulatkan
   ke kelipatan 8 piksel. Pemeriksaan menunjukkan setiap pohon punya tepat satu
   bbox global yang konsisten di semua tile tempat ia muncul, dan tidak ada pohon
   dengan label bentrok.
3. Untuk setiap pohon dipilih satu tile sumber, yaitu tile yang bbox-nya paling
   jauh dari tepi sehingga crop mendapat konteks maksimum.
4. Pohon dibagi ke train/val/test dengan stratifikasi per kelas dan seed tetap
   (42).

**Tabel 2.** Jumlah pohon per kelas per split (5 kelas, seed 42).

| Split | Healthy | Smallish | Yellowish | Dead | Mismanaged | Total | Rasio imbalance |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 2.925 | 582 | 40 | 6 | 19 | 3.572 | 487,5 : 1 |
| val | 627 | 125 | 8 | 2 | 4 | 766 | 313,5 : 1 |
| test | 627 | 125 | 8 | 2 | 4 | 766 | 313,5 : 1 |

Verifikasi otomatis memastikan: tidak ada pohon yang muncul di dua split, semua
tile sumber ada di disk, dan setiap crop berada di dalam batas tile.

### 5.3 Batas Jaminan yang Jujur

Split per pohon menghilangkan kebocoran tingkat objek, tetapi tidak
menghilangkan tumpang tindih piksel antar pohon **berbeda**. Jarak antar-pohon
sekitar 110 piksel sedangkan crop 224 piksel, sehingga crop dua pohon
bertetangga selalu berbagi sebagian piksel; median tumpang tindih dengan satu
crop train terdekat adalah 21% luas crop, maksimum 47%.

Pemisahan spasial (blok/kelompok) sudah diuji: pohon membentuk kisi yang saling
terhubung, dengan kelompok terbesar memuat 1.508 pohon, sehingga pemisahan
spasial akan membuang sebagian besar data atau merusak stratifikasi. Karena itu
tumpang tindih ini dicatat sebagai **sifat dataset**, bukan kebocoran split.
Yang dijamin adalah tidak ada satu pohon pun yang dipakai untuk melatih dan
menguji sekaligus.

---

## 6. Analisis Data Eksploratif

### 6.1 Distribusi Kelas

![Distribusi kelas per split](../outputs/figures/eda_distribusi_kelas.png)

**Gambar 1.** Jumlah pohon per kelas per split (skala log).

Skala log dipakai karena rentang kelas 6 (`Dead`) sampai 2.925 (`Healthy`),
dengan kelas langka lain yaitu `Yellowish` (40) dan `Mismanaged` (19); pada
skala linear kelas langka tidak terlihat sama sekali. Setiap batang diberi label
angka karena panjang batang pada skala log tidak dapat dibaca sebagai nilai.

### 6.2 Ketidakseimbangan Kelas

Rasio kelas terbanyak terhadap tersedikit adalah **487,5 : 1** pada data latih
(Healthy 2.925 vs Dead 6). Healthy menguasai sekitar 82% data latih.

Implikasi metodologis:

- Akurasi mentah akan didominasi Healthy. Model yang menebak "Healthy" untuk
  semua input tetap memperoleh akurasi sekitar 82%. Karena itu **akurasi tidak
  dipakai sebagai metrik pemilihan model**.
- Metrik utama adalah **F1-macro** dan F1 per kelas, dengan jumlah sampel
  dilaporkan bersama setiap angka.
- Teknik penanganan ketidakseimbangan (weighted loss, weighted sampler) diuji
  secara eksperimental, bukan dipilih tanpa bukti.

### 6.3 Contoh Citra per Kelas

![Contoh crop per kelas](../outputs/figures/eda_contoh_citra.png)

**Gambar 2.** Enam contoh crop per kelas dari data latih.

### 6.4 Ukuran Bounding Box

![Sebaran ukuran bbox](../outputs/figures/eda_ukuran_bbox.png)

**Gambar 3.** Sebaran lebar dan tinggi bbox per kelas pada data latih.

**Tabel 3.** Statistik ukuran bbox per kelas (data latih).

| Kelas | n | Lebar min | Lebar rata-rata | Lebar maks | Tinggi min | Tinggi rata-rata | Tinggi maks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Healthy | 2.925 | 37 | 104,0 | 125 | 38 | 104,7 | 126 |
| Smallish | 582 | 25 | 56,5 | 88 | 25 | 56,8 | 89 |
| Yellowish | 40 | 37 | 87,2 | 125 | 37 | 87,8 | 126 |
| Dead | 6 | 75 | 87,5 | 100 | 76 | 88,2 | 101 |
| Mismanaged | 19 | 37 | 59,1 | 112 | 38 | 59,7 | 114 |

Tidak ada bbox yang lebih kecil dari 25 piksel, sehingga tidak ada crop yang
rusak karena terlalu kecil. Namun bbox `Smallish` (median 50,0 × 51,0 px) dan
**`Mismanaged` (median 50 × 51 px)** jauh lebih kecil daripada `Healthy`
(median 100 × 101 px), artinya crop kedua kelas tersebut di-upscale jauh lebih
agresif ke 224 piksel dan memiliki rentang ukuran yang nyaris identik. Hal ini
menjelaskan mengapa `Mismanaged` sulit dipisahkan dari `Smallish` maupun
`Healthy` (lihat Tabel 7).

## 7. Arsitektur Model

### 7.1 Backbone

Model menggunakan `torchvision.models.swin_t` dengan bobot pra-latih
`Swin_T_Weights.IMAGENET1K_V1`. Arsitektur tidak dibangun dari nol. Swin
Transformer memakai mekanisme *shifted window attention* yang membatasi
perhitungan atensi pada jendela lokal yang bergeser antar-blok, sehingga
kompleksitasnya linear terhadap jumlah piksel dan tetap menangkap hubungan
lokal — sifat yang relevan untuk pola tajuk pohon.

Verifikasi memastikan bobot benar-benar termuat: 183 layer backbone identik
byte-per-byte dengan bobot pra-latih, 0 layer berbeda, dan hanya head baru
(`768 × 5`) yang acak.

### 7.2 Classification Head

Head 1.000 kelas ImageNet diganti menjadi 5 kelas (`config.JUMLAH_KELAS`):

```python
model.head = nn.Linear(model.head.in_features, 5)   # 768 -> 5
```

### 7.3 Skema Fine-Tuning

Tiga skema pembekuan diuji:

| Skema | Yang dilatih | Parameter dilatih | Persentase |
|---|---|---:|---:|
| `head` | hanya head | 3.845 | 0,01% |
| `stage4` | stage terakhir + norm + head | 15.371.957 | 55,85% |
| `all` | seluruh model (head baru 768 × 5 + bias) | 27.523.199 | 100,00% |

---

## 8. Pelatihan dan Tuning

### 8.1 Konfigurasi Umum

Tabel berikut adalah nilai yang **benar-benar dipakai** di kode (`src/config.py`,
`src/train.py`), bukan nilai yang diusulkan:

| Komponen | Nilai | Catatan |
|---|---|---|
| Optimizer | AdamW (`torch.optim.AdamW`) | β default PyTorch (0,9 / 0,999) |
| Learning rate backbone | **1e-4** (R3 `stage4`: 5e-5) | satu `param_group` untuk semua parameter |
| Learning rate head | **1e-4** (R3: 5e-5) | **sama dengan backbone**, tidak dipisah |
| Weight decay | 0,05 | diterapkan ke semua parameter yang dilatih |
| Scheduler | `CosineAnnealingLR(T_max = epoch_maks)` | LR turun halus, bukan step decay |
| Batch size | 32 | |
| Epoch maksimum | 20 | |
| Epoch yang benar-benar dijalankan | R1 12/17 · R2 8/13 · R3 4/9 · R4 16/20 · R5 18/20 | angka kiri = epoch terbaik, kanan = total |
| Early stopping | patience 5, `min_delta` 1e-4 | berbasis macro-F1 validation |
| Presisi | AMP (`torch.amp.autocast` + `GradScaler`) | |
| Seed | 42 (Python, NumPy, PyTorch, CUDA) | `cudnn.benchmark = False` |

**Backbone dibekukan di fase awal?** Tidak dalam pengertian bertahap. Pembekuan
diterapkan **sekaligus sepanjang run**, bukan sebagai fase pemanasan:

| Skema | Backbone | Parameter dilatih |
|---|---|---|
| `head` | beku total | 3.845 (0,01%) |
| `stage4` | beku kecuali stage terakhir + norm | 15.371.957 (55,85%) |
| `all` (final) | **tidak beku** | 27.523.199 (100%) |

Tidak ada jadwal "beku dulu lalu buka" (progressive unfreezing). R1 dan R3
menguji pembekuan sebagai **skema permanen**, dan hasilnya (0,3737 dan 0,5007)
lebih buruk dari melatih semua layer (0,7238), sehingga skema final tidak
membekukan backbone sama sekali.

**Apakah LR dituning di validation?** Ya, tetapi **sempit** dan tidak terisolasi:

- Hanya dua nilai LR diuji: 1e-4 (R1, R2, R4, R5) dan 5e-5 (R3).
- LR 5e-5 **hanya** dipakai bersama skema `stage4`, sehingga efek LR bercampur
  dengan efek skema. Tidak ada run `all` pada LR 5e-5 di set awal.
- Pemilihan 1e-4 sebagai nilai dasar mengikuti PRD (FR-16, "LR kecil"), bukan
  hasil sweep. Justifikasinya: LR besar merusak bobot pra-latih pada dataset
  kecil; 1e-4 adalah nilai konservatif yang umum untuk fine-tuning Swin.
- Tidak ada tabel grid (LR × weight decay × batch size) dan tidak ada
  justifikasi tertulis untuk rentang yang dipilih. Ini keterbatasan yang diakui.

Tahap decoupled (Bagian 8.5) memakai LR head terpisah 1e-3, lebih besar karena
hanya parameter head yang dilatih (3.845 parameter untuk 5 kelas: 768 × 5 bobot
+ 5 bias; pada percobaan 4 kelas lama berjumlah 3.076 parameter). Ini
satu-satunya tempat LR head dan backbone dibedakan.

Semua run memakai batch size 32, weight decay 0,05, cosine annealing, dan AMP.
Pemilihan checkpoint dan early stopping memakai **macro-F1 validation** dengan
patience 5 epoch dan selisih minimum 1e-4. Test set tidak dipakai pada tahap ini.

Lima konfigurasi dibandingkan:

| Run | Konfigurasi | LR | Penanganan imbalance |
|---|---|---:|---|
| R1 | head saja | 1e-4 | — |
| R2 | seluruh model | 1e-4 | — |
| R3 | stage 4 + head | 5e-5 | — |
| R4 | seluruh model | 1e-4 | weighted loss |
| R5 | seluruh model | 1e-4 | weighted sampler |

Weighted loss memakai bobot kelas berbanding terbalik dengan frekuensinya
(Dead 3,383; Mismanaged 1,068; Yellowish 0,507; Smallish 0,035; Healthy 0,007).
Weighted sampler mengambil sampel latih dengan peluang berbanding terbalik
dengan frekuensi kelas, sehingga setiap batch memuat kelas langka sesering kelas
mayoritas.

### 8.2 Hasil Tuning

**Tabel 4.** Perbandingan lima konfigurasi pada validation set (5 kelas, seed 42).

| Run | Skema | LR | Imbalance | Epoch terbaik | F1-macro val | Akurasi val | Loss train/val | Waktu |
|---|---|---:|---|---:|---:|---:|---:|---:|
| R1 | head | 1e-4 | — | 12/17 | 0,3737 | 0,9530 | 0,2115/0,2022 | 457,0 s |
| R2 | all | 1e-4 | — | 8/13 | 0,7238 | 0,9608 | 0,0921/0,1160 | 521,5 s |
| R3 | stage4 | 5e-5 | — | 4/9 | 0,5007 | 0,9582 | 0,1487/0,1533 | 246,1 s |
| R4 | all | 1e-4 | weighted loss | 16/20 | 0,7219 | 0,9595 | 0,1411/0,4015 | 865,2 s |
| R5 | all | 1e-4 | weighted sampler | 18/20 | **0,7947** | 0,9700 | 0,0122/0,1235 | 829,3 s |

*(Kolom Akurasi val menampilkan nilai pada **epoch terbaik**. Nilai maksimum
sepanjang run tercatat di `run_*.json`; perbedaannya hanya terjadi pada
`r2_all` [0,9661 maks vs 0,9608 di epoch 8] dan `r3_stage4` [0,9621 maks vs
0,9582 di epoch 4]. Pembanding run 4 kelas sebelumnya, hanya sebagai referensi
historis: R1 0,4591 · R2 0,7530 · R3 0,5278 · R4 0,7537 · R5 0,7793.)*

![Kurva R5](../outputs/figures/eval_curve_r5_sampler.png)

**Gambar 4.** Kurva loss dan metrik validasi model terpilih (R5, 5 kelas).

### 8.3 Analisis Hasil Tuning

1. **Head saja menipu bila hanya melihat akurasi.** R1 mencapai akurasi 0,9530
   tetapi F1-macro hanya 0,3737. Model menebak Healthy hampir selalu.
2. **Fine-tuning penuh mengalahkan skema parsial.** R2 (0,7238) jauh di atas R3
   (0,5007) dan R1 (0,3737). Dengan 3.572 crop latih, membuka seluruh model
   masih memberi keuntungan.
3. **Weighted loss tidak membantu F1.** R4 (0,7219) praktis setara R2 (0,7238),
   tetapi loss validasi naik ke 0,4015 karena bobot besar untuk Dead (3,383) dan
   Mismanaged (1,068).
4. **Weighted sampler memberi hasil terbaik.** R5 mencapai F1-macro **0,7947**
   sekaligus akurasi validasi tertinggi (0,9700), unggul +0,0709 di atas R2.
5. **Sensitivitas validation tetap tinggi.** Dengan hanya 2 sampel Dead,
   4 Mismanaged, dan 8 Yellowish pada validation set (766 pohon), perubahan satu
   prediksi kelas langka menggeser F1-macro secara besar.

### 8.4 Ablasi Augmentasi dan Jitter (5 kelas)

Setelah lima skema di atas, preset augmentasi dan intensitas *color jitter*
diuji pada dataset **5 kelas** dengan konfigurasi tetap sama seperti
`r5_sampler` (skema `all`, weighted sampler, LR 1e-4, batch 32, WD 0,05,
seed 42). Seluruh penilaian memakai validation set (766 pohon); test set tidak
disentuh. Sumber angka: `outputs/reports/eksperimen_aug.md`.

| Run | `--aug` | `--jitter` | Epoch terbaik | F1-macro val | Akurasi val | Loss train/val | Δ vs baseline |
|---|---|---|---:|---:|---:|---:|---:|
| `r_aug_tanpa` | tanpa | tanpa | 7/12 | 0,7677 | 0,9621 | 0,0250/0,1508 | −0,0270 |
| `r_jit_tanpa` | sedang | tanpa | 13/18 | 0,7612 | 0,9595 | 0,0177/0,1764 | −0,0335 |
| **`r_jit_ringan`** | **sedang** | **ringan (p=0,3)** | **16/20** | **0,8146** | **0,9687** | 0,0097/0,1332 | **+0,0199** |
| `r5_sampler` (baseline) | sedang | penuh (p=1,0) | 18/20 | 0,7947 | 0,9700 | 0,0122/0,1235 | 0,0000 |
| `r_aug_kuat` | kuat | ringan (p=0,3) | 16/20 | 0,7880 | 0,9661 | 0,0231/0,1366 | −0,0067 |

Dekomposisi F1 per kelas (validation):

| Run | Healthy (627) | Smallish (125) | Yellowish (8) | Dead (2) | Mismanaged (4) |
|---|---:|---:|---:|---:|---:|
| `r_aug_tanpa` | 0,9803 | 0,9000 | 0,6250 | 0,6667 | 0,6667 |
| `r_jit_tanpa` | 0,9790 | 0,9057 | 0,5882 | 0,6667 | 0,6667 |
| `r_jit_ringan` | 0,9825 | 0,9237 | **0,7500** | 0,6667 | 0,7500 |
| `r5_sampler` | **0,9848** | **0,9255** | 0,7059 | 0,5000 | **0,8571** |
| `r_aug_kuat` | 0,9817 | 0,9194 | 0,7059 | 0,6667 | 0,6667 |

Yang dapat disimpulkan:

- **Menghilangkan augmentasi atau jitter merugikan.** `r_aug_tanpa` (0,7677)
  dan `r_jit_tanpa` (0,7612) sama-sama turun pada Healthy, Smallish, dan Yellowish.
- **`r_aug_kuat` tidak melampaui baseline pada 5 kelas** (0,7880 vs 0,7947,
  Δ −0,0067). Berbeda dari tren 4 kelas lama, rotasi sudut kanan dan blur tidak
  memberi keuntungan pada satu seed ini.
- **`r_jit_ringan` (jitter p=0,3) meraih skor tertinggi pada seed 42** (0,8146,
  Δ +0,0199), terutama dari kenaikan Yellowish (0,7059 → 0,7500). Namun selisihnya
  hampir sama dengan simpangan baku 3 seed baseline (**σ = 0,0200**, Bagian 10.5),
  sehingga perlu diulang dengan beberapa seed sebelum dijadikan default.
- **Model final tetap `r5_sampler`** (`sedang`, jitter penuh), karena test set
  dievaluasi sekali pada konfigurasi terpilih awal sebelum ablasi ini dijalankan.

### 8.5 Tahap Decoupled (5 kelas)

Eksperimen tambahan mengikuti pola penanganan data timpang dua tahap: setelah
melatih `r5_sampler`, seluruh backbone dibekukan dan hanya head (**3.845
parameter**: 768 × 5 + 5) dilatih ulang dengan `lr_head = 1e-3` pada **subset
train seimbang** yang dibatasi kelas tersedikit (`Dead` = 6 pohon latih → **30
sampel**, 6 per kelas). Sumber angka: `outputs/reports/eksperimen_decoupled.md`.

| Run | Aug | Epoch terbaik | Loss train (ep1→akhir) | Loss val (ep1→akhir) | F1-macro val | Healthy | Smallish | Yellowish | Dead | Mismanaged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r5_sampler` (tahap 1) | sedang | 18/20 | 0,0122 | 0,1235 | 0,7947 | 0,9848 | 0,9255 | 0,7059 | 0,5000 | 0,8571 |
| `r_decoupled` | sedang | 1/6 | 0,0356 → 0,0030 | 0,1314 → 0,1806 | 0,7939 | 0,9839 | 0,9225 | 0,7059 | 0,5000 | 0,8571 |
| `r_decoupled_tanpa` | tanpa | 5/10 | 0,0138 → 0,0012 | 0,1306 → 0,2039 | 0,7957 | 0,9806 | 0,9145 | 0,6667 | 0,6667 | 0,7500 |

**Hasilnya negatif.** Pada `r_decoupled`, loss latih anjlok mendekati nol
(0,0356 → 0,0030) sementara loss validasi naik (0,1314 → 0,1806); checkpoint
terbaik berhenti di epoch 1 (0,7939). Pada `r_decoupled_tanpa`, kenaikan tipis
+0,0010 (0,7957) disertai penurunan akurasi (0,9700 → 0,9634) dan kenaikan loss
validasi ke 0,2039. Penyebabnya bukan implementasi, melainkan **batas data**:
`Dead` hanya punya 6 pohon latih sehingga subset seimbang maksimal 30 sampel dan
head langsung menghafal. Teknik ini dilaporkan jujur sebagai hasil negatif.

---

## 9. Hasil Evaluasi Test Set

Pemilihan konfigurasi (skema, LR, penanganan imbalance, dan checkpoint) seluruhnya
memakai validation set. Pada run 5 kelas ini, test set dievaluasi **sekali** pada
model terpilih: **R5 (`r5_sampler`)** — seluruh layer, weighted sampler, epoch 18
(val F1-macro 0,7947 tanpa TTA; **0,8065** dengan TTA flip horizontal).

Prediksi memakai **test-time augmentation (TTA) flip horizontal**: softmax citra
asli dirata-ratakan dengan softmax citra yang dicerminkan kiri-kanan, sama dengan
yang dipakai API (`src/inference.py`).

**Tabel 5.** Metrik keseluruhan pada test set (766 sampel, 5 kelas).

| Metrik | 5 kelas |
|---|---:|
| Akurasi | **0,9648** |
| Precision macro | 0,7260 |
| Recall macro | 0,7542 |
| **F1-macro** | **0,7247** |
| Precision weighted | 0,9643 |
| Recall weighted | 0,9648 |
| F1-weighted | **0,9642** |

*(Pembanding run 4 kelas lama, 762 sampel uji, hanya sebagai referensi: akurasi
0,9685 · F1-macro 0,8844 · F1-weighted 0,9692.)*

**Tabel 5b.** Sensitivitas TTA pada validation set 5 kelas (`r5_sampler`, seed 42, 766 sampel).

| Varian | Akurasi val | F1-macro val | Dead F1 (n=2) | Mismanaged F1 (n=4) |
|---|---:|---:|---:|---:|
| Tanpa TTA | 0,9700 | 0,7947 | 0,5000 | 0,8571 |
| Dengan TTA flip-H | 0,9700 | **0,8065** | 0,6667 | 0,7500 |

**Tabel 6.** Performa per kelas pada test set (766 sampel, 5 kelas).

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0,9809 | 0,9841 | 0,9825 |
| Smallish | 125 | 0,9268 | 0,9120 | 0,9194 |
| Yellowish | 8 | 0,5556 | 0,6250 | 0,5882 |
| Dead | 2 | 0,6667 | 1,0000 | 0,8000 |
| Mismanaged | 4 | 0,5000 | 0,2500 | 0,3333 |

![Confusion matrix](../outputs/figures/eval_cm_final.png)

**Gambar 5.** Confusion matrix test set 5 kelas: jumlah sampel (kiri) dan persen
per baris (kanan).

Selisih besar antara F1-macro (0,7247) dan F1-weighted (0,9642) menunjukkan kelas
minoritas (`Yellowish`, `Dead`, dan terutama `Mismanaged`) masih tertinggal jauh
dibanding kelas mayoritas.

**Tabel 7.** Confusion matrix test set 5 kelas (baris = aktual, kolom = prediksi).

| Aktual \ Prediksi | Healthy | Smallish | Yellowish | Dead | Mismanaged |
|---|---:|---:|---:|---:|---:|
| Healthy | **617** | 7 | 2 | 1 | 0 |
| Smallish | 9 | **114** | 1 | 0 | 1 |
| Yellowish | 2 | 1 | **5** | 0 | 0 |
| Dead | 0 | 0 | 0 | **2** | 0 |
| Mismanaged | 1 | 1 | 1 | 0 | **1** |

Dari 766 sampel uji, **739 terklasifikasi benar dan 27 salah** (96,48%).
Kesalahan terbanyak tetap terjadi antara **Healthy ↔ Smallish** (9 + 7 = 16
kesalahan). Pada kelas baru `Mismanaged` (n=4), hanya 1 terprediksi benar;
tiga sisanya masing-masing salah diprediksi sebagai Healthy, Smallish, dan
Yellowish. Ini mencerminkan dua batas nyata: jumlah sampel latih yang sangat
kecil (19 pohon) serta kemiripan ukuran/tampilan bbox `Grass` dengan `Smallish`
(median 50 px).

---

## 10. Diskusi

### 10.1 Kinerja Swin-T

Model mengenali Healthy (F1 0,9825) dan Smallish (F1 0,9194) dengan baik —
hampir identik dengan run 4 kelas sebelumnya (0,9824 dan 0,9237). Dua kelas ini
menyumbang 752 dari 766 sampel uji. Kesalahan yang tersisa terutama berupa
tertukarnya Healthy dan Smallish, ditambah rendahnya F1 `Mismanaged` (0,3333;
n=4 uji).

### 10.2 Apakah Penanganan Imbalance Berhasil?

Ya untuk *weighted sampler*. Pada 5 kelas, `r5_sampler` unggul jelas di
validation (0,7947 vs 0,7238 untuk `r2_all`, +0,0709) sekaligus meraih akurasi
validation tertinggi (0,9700). Weighted loss tidak membantu (0,7219) dan
menaikkan loss validasi ke 0,4015. Pemilihan checkpoint berbasis F1-macro tetap
krusial untuk menghindari tebakan dominan Healthy seperti pada R1 (akurasi
0,9530, F1 0,3737).

### 10.3 Keterbatasan

1. **Dead hanya 2 sampel uji dan 6 sampel latih.** F1 = 0,8000 pada test berasal
   dari **2 true positive dan 1 false positive** (`Healthy → Dead`), sehingga
   tidak bermakna secara statistik.
2. **Mismanaged berasal dari pemetaan label `Grass` (27 pohon unik).** Hanya
   19 pohon latih dan 4 uji; median bbox (50 × 50 px) nyaris sama dengan
   `Smallish` (50 × 51 px). Pada test set hanya 1 dari 4 sampel terprediksi benar
   (F1 0,3333).
3. **Yellowish hanya 8 sampel uji** (F1 0,5882).
4. **Tumpang tindih piksel antar-pohon** (median ~21% luas crop) adalah sifat
   dataset. Yang dijamin split adalah tidak ada pohon yang dipakai dua kali.
5. **Varians antar-seed tinggi dan uji resolusi belum diulang.** Tiga seed
   baseline pada dataset 5 kelas menghasilkan simpangan baku **σ = 0,0200**
   tanpa TTA dan **σ = 0,0204** dengan TTA (Bagian 10.5), sehingga selisih
   antar-konfigurasi di bawah ~0,02 sulit dibedakan dari noise. Ablasi
   augmentasi dan *decoupled* sudah dijalankan ulang untuk 5 kelas (seed 42);
   uji resolusi 384 px belum diulang.
6. **Dataset hanya dari tiga ortomosaik.** Generalisasi ke kebun, kamera, atau
   ketinggian terbang lain belum diuji.

---

### 10.4 Sensitivitas TTA dan Protokol Pemilihannya

TTA flip horizontal dipilih dari validation set, **bukan** dari test. Namun
pemilihan itu punya kelemahan yang perlu dinyatakan terbuka.

**Angka yang mendasari pilihan (5 kelas, seed 42, 766 sampel val).** Tanpa TTA,
val F1-macro = **0,7947**; dengan TTA flip-H = **0,8065** (selisih +0,0118),
dengan akurasi validasi tetap 0,9700 (743/766 benar) di kedua varian. Sumber
angka: `outputs/reports/eval_val_tanpa_tta.md`,
`outputs/reports/eval_val_tta_h.md`, serta confusion matrix
[`eval_cm_val_tanpa_tta.png`](../outputs/figures/eval_cm_val_tanpa_tta.png) dan
[`eval_cm_val_tta_h.png`](../outputs/figures/eval_cm_val_tta_h.png). Varian TTA
lain (flip vertikal, gabungan) belum diuji untuk 5 kelas, dan pada test set 5
kelas hanya dilakukan **satu kali evaluasi** (dengan TTA flip-H) sehingga angka
test tanpa TTA tidak tersedia.

**Dekomposisi per kelas — sumber keuntungannya.**

| Kelas | n | F1 tanpa TTA | F1 dengan TTA | Selisih | Andil ke macro-F1 |
|---|---:|---:|---:|---:|---:|
| Healthy | 627 | 0,9848 | 0,9848 | 0,0000 | 0,0000 |
| Smallish | 125 | 0,9255 | 0,9249 | −0,0006 | −0,0001 |
| Yellowish | 8 | 0,7059 | 0,7059 | 0,0000 | 0,0000 |
| Dead | 2 | 0,5000 | 0,6667 | +0,1667 | **+0,0333** |
| Mismanaged | 4 | 0,8571 | 0,7500 | −0,1071 | −0,0214 |

Dari confusion matrix validasi, **recall kedua kelas langka itu tidak berubah**
(`Dead` tetap 1/2 = 50,0%; `Mismanaged` tetap 3/4 = 75,0%; `Yellowish` tetap
6/8 = 75,0%). Selisih +0,0118 seluruhnya berasal dari pergeseran **false
positive**:

- 1 sampel `Mismanaged` yang sebelumnya salah diprediksi sebagai **`Dead`**
  berpindah menjadi prediksi **`Yellowish`**, sehingga false positive `Dead`
  turun 1 → 0 (precision `Dead`: 0,5000 → 1,0000; andil macro-F1 **+0,0333**).
- 1 sampel `Healthy` yang sebelumnya salah diprediksi sebagai `Yellowish`
  berpindah menjadi prediksi **`Mismanaged`**, sehingga false positive
  `Mismanaged` naik 0 → 1 (precision `Mismanaged`: 1,0000 → 0,7500; andil
  macro-F1 **−0,0214**).

*(Selain itu, 1 `Healthy → Smallish` menjadi benar dan 1 `Smallish → Healthy`
bertambah sehingga total prediksi benar tetap 743/766.)* Artinya "TTA menaikkan
macro-F1" secara teknis benar, tetapi isinya adalah pergeseran satu-dua false
positive pada kelas langka, bukan perbaikan recall yang merata.

**Kenapa angka itu rapuh.** Val hanya memuat 8 Yellowish, 4 Mismanaged, dan 2
Dead. Satu sampel Dead menggeser F1 kelas Dead sebesar 0,1667 → **0,0333 poin
macro-F1**; satu sampel Mismanaged menggeser **0,0214 poin**. Selisih TTA
(+0,0118) lebih kecil dari efek satu sampel pada kelas langka.

**Keputusan protokol.** TTA-H tetap dipakai untuk angka final dan API. Alternatif
yang lebih konservatif — melaporkan tanpa TTA (val 0,7947) — juga sah dan
disediakan di Tabel 5b. Yang **tidak** boleh dilakukan adalah memilih varian TTA
atau model berdasarkan test; itu tidak terjadi di sini (semua pilihan memakai val).

**Keterbatasan bukti (3 seed, 5 kelas).** Saat diuji lintas tiga seed
(42/43/44, validation 766 pohon), **TTA flip-H tidak memberikan keuntungan
rata-rata**:

| Seed | Run | Tanpa TTA | TTA flip-H | Selisih |
|---|---|---:|---:|---:|
| 42 | `r5_sampler` | 0,7947 | 0,8065 | +0,0118 |
| 43 | `r6_seed43` | 0,8045 | 0,7680 | −0,0365 |
| 44 | `r7_seed44` | 0,7660 | 0,7754 | +0,0094 |
| **Rata-rata ± sd** | — | **0,7884 ± 0,0200** | **0,7833 ± 0,0204** | **−0,0051 ± 0,0272** |

Pada seed 43, F1 `Mismanaged` turun 0,7500 → 0,5714 (n = 4) sehingga menarik
macro-F1 turun −0,0365. Rincian lengkap ada di `outputs/reports/eksperimen_tta.md`.
Semua checkpoint (`r5_sampler.pt`, `r6_seed43.pt`, `r7_seed44.pt`) tersedia di
mesin lokal untuk dihitung ulang.

### 10.5 Eksperimen Lanjutan: Varians Seed dan Ensemble (5 kelas)

Konfigurasi baseline `r5_sampler` diulang dengan seed 43 (`r6_seed43`) dan
seed 44 (`r7_seed44`), lalu ketiganya digabung dengan rata-rata softmax (TTA
flip-H) pada **validation set (766 pohon)**. Sumber angka:
`outputs/reports/eksperimen_ensemble.md`.

| Model | Epoch terbaik | Akurasi val | F1-macro val (TTA) | F1-weighted val |
|---|---:|---:|---:|---:|
| `r5_sampler` (seed 42) | 18/20 | 0,9700 | **0,8065** | 0,9701 |
| `r6_seed43` (seed 43) | 12/17 | 0,9661 | 0,7680 | 0,9667 |
| `r7_seed44` (seed 44) | 11/16 | 0,9700 | 0,7754 | 0,9702 |
| **Ensemble 3 seed** | — | **0,9713** | 0,7845 | **0,9718** |

F1 per kelas ensemble 3 seed (validation, TTA flip-H): Healthy **0,9856**,
Smallish **0,9370**, Yellowish 0,6667, Dead 0,6667, Mismanaged 0,6667.

**Pembacaan.** Ensemble 3 seed meraih akurasi (0,9713) dan F1-weighted (0,9718)
tertinggi di validation serta sedikit melampaui rata-rata TTA model tunggal
(0,7845 vs 0,7833), tetapi tetap di bawah seed 42 tunggal (0,8065) karena noise
pada kelas langka. Simpangan baku baseline antar-seed adalah **0,0200** tanpa
TTA dan **0,0204** dengan TTA. Uji resolusi input lebih tinggi (mis. 384 px)
belum diulang pada dataset 5 kelas.

---

## 11. Perbandingan Kualitatif dengan Arsitektur Lain

Bagian ini bersifat **kualitatif dan berbasis literatur**. Tidak ada model
pembanding yang dilatih ulang pada data ini, sehingga tidak ada angka akurasi
pembanding yang dapat diklaim.

| Arsitektur | Karakteristik | Perkiraan perilaku pada data ini |
|---|---|---|
| ResNet-50 (He et al., 2016) | CNN residual 50 layer, 25,6 juta parameter, induktif bias lokal kuat | Kuat pada dataset kecil karena bias konvolusi; namun tidak punya atensi global, sehingga pola tajuk yang tersebar bisa kurang tertangkap |
| EfficientNet-B0 (Tan & Le, 2019) | Penskalaan majemuk, 5,3 juta parameter, sangat efisien | Biaya komputasi paling rendah; kapasitas lebih kecil sehingga kelas langka berisiko lebih sulit dipisahkan |
| ViT-Base (Dosovitskiy et al., 2021) | Transformer murni, 86 juta parameter, atensi global penuh | Butuh data lebih banyak; pada 3.572 crop latih berisiko overfitting lebih tinggi daripada Swin-T |
| Swin-T (Liu et al., 2021) | Atensi jendela bergeser, hierarkis, 28 juta parameter | Kompromi: atensi lokal yang efisien dan hierarki fitur, cocok untuk objek berukuran sedang seperti tajuk pohon |

Literatur terkait dataset ini juga mendukung pilihan berbasis Transformer:
Zheng et al. (2021) memperkenalkan MOPAD untuk pengamatan status tumbuh sawit
dari citra UAV, dan Thapa et al. (2025) menunjukkan pendekatan deteksi objek
berbasis deep learning dapat memisahkan kondisi pohon sawit pada citra UAV.
Perbandingan kuantitatif dengan kelompok lain (ResNet-50, EfficientNet-B0,
ViT-Base) sebaiknya dilakukan dengan protokol split dan metrik yang sama; tanpa
itu, perbandingan angka antar-penelitian tidak bermakna.

---

## 12. Kesimpulan

1. Transfer learning Swin-T dengan head **lima kelas** mencapai akurasi
   **0,9648**, F1-macro **0,7247**, dan F1-weighted **0,9642** pada 766 pohon uji
   (TTA flip horizontal; dievaluasi sekali setelah pemilihan dari validation).
   Sebagai pembanding, run 4 kelas sebelumnya mencapai akurasi 0,9685 dan
   F1-macro 0,8844.
2. Fine-tuning seluruh model mengalahkan skema head-saja (0,3737) dan stage-4
   (0,5007) secara jelas; head-saja menghasilkan akurasi tinggi (0,9530) tetapi
   F1-macro rendah.
3. Weighted sampler (`r5_sampler`, val F1 0,7947) adalah teknik penanganan
   imbalance yang paling efektif di antara yang diuji; weighted loss (0,7219)
   tidak memberi keuntungan pada F1.
4. Pemilihan model berdasarkan F1-macro, bukan akurasi, merupakan keputusan
   metodologis yang paling berpengaruh pada hasil.
5. Penambahan `Mismanaged` melalui pemetaan `Grass` (27 pohon unik)
   menunjukkan batas data nyata: kelas minoritas (`Mismanaged` n=4, `Dead` n=2,
   `Yellowish` n=8 di test) terlalu sedikit untuk evaluasi yang stabil dan
   menurunkan F1-macro secara drastis meski `Healthy` dan `Smallish` tetap kuat.
6. Pembagian data harus dilakukan per pohon unik, bukan per tile, karena tile
   MOPAD saling bergeser hanya beberapa piksel.

---

## Referensi

1. Zheng, J., Fu, H., Li, W., Wu, W., Yu, L., Yuan, S., ... & Kanniah, K. D.
   (2021). Growing status observation for oil palm trees using Unmanned Aerial
   Vehicle (UAV) images. *ISPRS Journal of Photogrammetry and Remote Sensing*,
   173, 95–121.
2. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B.
   (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted
   Windows. *Proceedings of the IEEE/CVF International Conference on Computer
   Vision (ICCV)*, 10012–10022.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for
   Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and
   Pattern Recognition (CVPR)*, 770–778.
4. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for
   Convolutional Neural Networks. *Proceedings of the 36th International
   Conference on Machine Learning (ICML)*, 6105–6114.
5. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X.,
   Unterthiner, T., ... & Houlsby, N. (2021). An Image is Worth 16x16 Words:
   Transformers for Image Recognition at Scale. *International Conference on
   Learning Representations (ICLR)*.
6. Thapa, A., Horanont, T., Neupane, B., Klaylee, J., & Witayangkurn, A. (2025).
   Classification of oil palm tree conditions from UAV imagery using the YOLO
   object detector. *Geocarto International*.
7. Repositori dataset MOPAD: <https://github.com/rs-dl/MOPAD>

---

## Lampiran A — Struktur Kode

| Modul | Fungsi |
|---|---|
| `src/config.py` | path, kelas, hyperparameter, seed |
| `src/audit.py` | audit konsistensi COCO (FR-03, FR-04) |
| `src/split.py` | split per pohon unik (FR-08) |
| `src/preprocess.py` | crop RoI + resize 224 (FR-05, FR-06) |
| `src/eda.py` | EDA distribusi, imbalance, bbox (FR-09..FR-13) |
| `src/dataset.py` | Dataset, augmentasi, normalisasi, DataLoader (FR-07, FR-17) |
| `src/model.py` | Swin-T + head 5 kelas (`config.JUMLAH_KELAS`) + skema unfreeze (FR-14..FR-16) |
| `src/train.py` | loop pelatihan, checkpoint, early stop, tahap decoupled (FR-19..FR-21) |
| `src/evaluate.py` | metrik, confusion matrix, laporan per kelas (FR-22..FR-25) |
| `src/inference.py` | prediksi TTA (dipakai evaluasi dan API) |
| `src/ensemble.py` | ensemble beberapa checkpoint (eksperimen lanjutan) |

## Lampiran B — Reproduksi

```bash
uv sync                                        # environment (torch CUDA 12.8)
uv run python -m src.audit                     # audit dataset
uv run python -m src.split --seed 42           # split per pohon (5 kelas)
uv run python -m src.split --cek               # verifikasi 0 pohon lintas split
uv run python -m src.preprocess                # crop RoI 224x224
uv run python -m src.preprocess --cek          # verifikasi 5.104 crop
uv run python -m src.eda                       # EDA

# lima konfigurasi eksperimen (Tabel 4)
uv run python -m src.train --nama r1_head    --skema head   --lr 1e-4 --aug sedang --jitter penuh --seed 42
uv run python -m src.train --nama r2_all     --skema all    --lr 1e-4 --aug sedang --jitter penuh --seed 42
uv run python -m src.train --nama r3_stage4  --skema stage4 --lr 5e-5 --aug sedang --jitter penuh --seed 42
uv run python -m src.train --nama r4_wloss   --skema all    --lr 1e-4 --weighted-loss --aug sedang --jitter penuh --seed 42
uv run python -m src.train --nama r5_sampler --skema all    --lr 1e-4 --sampler --aug sedang --jitter penuh --seed 42

# studi sensitivitas TTA di validation (Tabel 5b)
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama val_tanpa_tta --split val
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama val_tta_h --split val --tta

# evaluasi test set sekali (Tabel 5–7)
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama final --tta
```

## Lampiran C — Notebook

| Notebook | Isi |
|---|---|
| `notebooks/00_alur_lengkap_colab.ipynb` | alur lengkap end-to-end di Google Colab (T4 GPU) |
| `notebooks/01_audit_split_eda.ipynb` | audit → split → crop → EDA |
| `notebooks/02_pelatihan.ipynb` | lima eksperimen, kurva, justifikasi |
| `notebooks/03_evaluasi.ipynb` | evaluasi test set, confusion matrix, diskusi |
