# Klasifikasi Kesehatan Pohon Sawit dari Citra UAV Menggunakan Swin Transformer Tiny

**Kelompok 4 — Proyek Pengganti UTS**
Mata Kuliah: Kecerdasan Buatan / Dasar Kecerdasan Artifisial

---

## Abstrak

Pemantauan kesehatan pohon kelapa sawit secara manual pada skala perkebunan
memakan waktu dan biaya besar. Citra UAV memungkinkan pemantauan per pohon, dan
model pembelajaran mendalam dapat mengklasifikasikan kondisinya secara otomatis.
Proyek ini membangun pengklasifikasi empat kelas kondisi pohon sawit (Healthy,
Smallish, Yellowish, Dead) dari crop Region of Interest (RoI) dataset MOPAD
menggunakan transfer learning Swin Transformer Tiny pra-latih ImageNet. Dataset
diaudit, dibersihkan, dan dibagi ulang per pohon unik karena tile MOPAD saling
bergeser hanya beberapa piksel sehingga pembagian per gambar akan membocorkan
data. Lima konfigurasi fine-tuning dan penanganan ketidakseimbangan dibandingkan
pada validation set, lalu model terbaik dilaporkan pada test set. Model
terpilih mencapai akurasi 0,9685 dan F1-macro 0,8844 pada 762 pohon uji,
dengan TTA flip horizontal yang sama dipakai aplikasi.
Kelas mayoritas (Healthy) dan kelas menengah (Smallish) dikenali dengan baik
(F1 0,981 dan 0,919), sedangkan kelas sangat langka (Yellowish, Dead) hanya
memiliki 8 dan 2 sampel uji sehingga hasilnya tidak dapat diklaim sebagai
performa yang stabil.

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
`Small`, dan `Yellow`. Kategori `Grass` adalah vegetasi latar, bukan pohon
sawit, sehingga dibuang. Empat kategori yang tersisa dipetakan ke kelas proyek:

| Kategori MOPAD | Kelas proyek |
|---|---|
| `Healthy` | Healthy |
| `Small` | Smallish |
| `Yellow` | Yellowish |
| `Dead` | Dead |
| `Grass` | dibuang |

**Temuan penting:** kategori **Mismanaged tidak ada** pada rilis data ini — nol
anotasi. Tugas menyebut lima kelas, tetapi kelas kelima tidak dapat dipelajari
maupun dievaluasi karena tidak ada satu pun contohnya. Keputusan tim: model
dibangun dengan **empat kelas**, dan ketiadaan Mismanaged dilaporkan sebagai
keterbatasan dataset, bukan diasumsikan setara dengan kategori lain (misalnya
`Grass`). Asumsi seperti itu tidak dapat dipertanggungjawabkan karena `Grass`
adalah vegetasi, bukan pohon dengan perawatan buruk.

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

Karena satu pohon muncul di puluhan tile (Bagian 5), kehilangan ini hanya
menghilangkan 71 pohon: 5.077 pohon dapat dipakai dari 5.148 pohon yang
tercatat di JSON train.

---

## 4. Praproses

### 4.1 Ekstraksi RoI

Setiap anotasi menghasilkan satu crop. Kotak crop adalah bounding box ditambah
16 piksel konteks di setiap sisi, karena tajuk sawit pada citra UAV umumnya
melewati bbox anotasi. Untuk 67 pohon yang bbox-nya terlalu dekat tepi tile,
padding diperkecil seperlunya (dicatat per pohon pada manifest) agar tidak ada
pohon yang dibuang.

Hasil crop di-resize ke **224 × 224 piksel** dengan interpolasi Lanczos dan
disimpan sebagai JPEG kualitas 92. Total 5.077 crop dihasilkan (66 MB).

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

Preset `sedang` adalah transformasi yang dipakai ketujuh run awal (R1–R7), jadi
angkanya tetap sebanding. Preset `kuat` menambahkan rotasi sudut kanan (tajuk
tidak punya orientasi baku) dan `fill` abu-abu supaya sudut kosong tidak tampak
seperti objek gelap. Intensitas color jitter dapat dipisahkan lewat `--jitter
{tanpa,ringan,penuh}` untuk ablasi.

Flip vertikal masuk akal karena citra UAV adalah pandangan dari atas. Validation
dan test **tidak** diaugmentasi; `buat_dataloader` selalu memakai
`transform_eval()` untuk split selain train, dan `python -m src.dataset`
meng-assert hal itu untuk semua preset.

**Ablasi.** Ketiga level dan dua intensitas jitter diuji pada validation dengan
konfigurasi lain tetap (Bagian 8.4). Ringkasnya: tanpa augmentasi 0,7355;
`sedang` (R1–R7) 0,7793; `kuat` 0,8155. `kuat` tetap lebih baik dari baseline di
ketiga seed (rata-rata 0,8350 vs 0,7862), tetapi kenaikan per-kelas bergerak acak
karena kelas langka hanya punya 8 dan 2 sampel. Rincian:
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

**Tabel 2.** Jumlah pohon per kelas per split.

| Split | Healthy | Smallish | Yellowish | Dead | Total | Rasio imbalance |
|---|---:|---:|---:|---:|---:|---:|
| train | 2.925 | 582 | 40 | 6 | 3.553 | 487,5 : 1 |
| val | 627 | 125 | 8 | 2 | 762 | 313,5 : 1 |
| test | 627 | 125 | 8 | 2 | 762 | 313,5 : 1 |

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

Skala log dipakai karena rentang kelas 6 sampai 2.925; pada skala linear kelas
langka tidak terlihat sama sekali. Setiap batang diberi label angka karena
panjang batang pada skala log tidak dapat dibaca sebagai nilai.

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
| Healthy | 2.925 | 37 | 104,1 | 125 | 38 | 104,8 | 126 |
| Smallish | 582 | 25 | 56,7 | 88 | 25 | 57,1 | 88 |
| Yellowish | 40 | 37 | 88,2 | 125 | 37 | 88,7 | 126 |
| Dead | 6 | 75 | 87,5 | 100 | 76 | 88,2 | 101 |

Tidak ada bbox yang lebih kecil dari 25 piksel, sehingga tidak ada crop yang
rusak karena terlalu kecil. Namun bbox Smallish jauh lebih kecil (median 50 px)
daripada Healthy (median 100 px), artinya crop Smallish di-upscale lebih agresif
ke 224 piksel dan detail tajuknya relatif lebih halus. Hal ini relevan saat
membaca kesalahan klasifikasi.

## 7. Arsitektur Model

### 7.1 Backbone

Model menggunakan `torchvision.models.swin_t` dengan bobot pra-latih
`Swin_T_Weights.IMAGENET1K_V1`. Arsitektur tidak dibangun dari nol. Swin
Transformer memakai mekanisme *shifted window attention* yang membatasi
perhitungan atensi pada jendela lokal yang bergeser antar-blok, sehingga
kompleksitasnya linear terhadap jumlah piksel dan tetap menangkap hubungan
lokal — sifat yang relevan untuk pola tajuk pohon.

Verifikasi memastikan bobot benar-benar termuat: 183 layer identik byte-per-byte
dengan bobot pra-latih, 0 layer berbeda, dan hanya head baru yang acak.

### 7.2 Classification Head

Head 1.000 kelas ImageNet diganti menjadi 4 kelas:

```python
model.head = nn.Linear(model.head.in_features, 4)   # 768 -> 4
```

### 7.3 Skema Fine-Tuning

Tiga skema pembekuan diuji:

| Skema | Yang dilatih | Parameter dilatih | Persentase |
|---|---|---:|---:|
| `head` | hanya head | 3.076 | 0,01% |
| `stage4` | stage terakhir + norm + head | 15.371.188 | 55,85% |
| `all` | seluruh model | 27.522.430 | 100,00% |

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
| Epoch yang benar-benar dijalankan | R1 8/13 · R2 9/14 · R3 6/11 · R4 15/20 · R5 6/11 | angka kiri = epoch terbaik, kanan = total |
| Early stopping | patience 5, `min_delta` 1e-4 | berbasis macro-F1 validation |
| Presisi | AMP (`torch.amp.autocast` + `GradScaler`) | |
| Seed | 42 (Python, NumPy, PyTorch, CUDA) | `cudnn.benchmark = False` |

**Backbone dibekukan di fase awal?** Tidak dalam pengertian bertahap. Pembekuan
diterapkan **sekaligus sepanjang run**, bukan sebagai fase pemanasan:

| Skema | Backbone | Parameter dilatih |
|---|---|---|
| `head` | beku total | 3.076 (0,01%) |
| `stage4` | beku kecuali stage terakhir + norm | 15.371.188 (55,85%) |
| `all` (final) | **tidak beku** | 27.522.430 (100%) |

Tidak ada jadwal "beku dulu lalu buka" (progressive unfreezing). R1 dan R3
menguji pembekuan sebagai **skema permanen**, dan hasilnya (0,4591 dan 0,5278)
lebih buruk dari melatih semua layer (0,7530), sehingga skema final tidak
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
hanya 3.076 parameter yang dilatih; ini satu-satunya tempat LR head dan backbone
dibedakan.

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
(Dead 3,441; Yellowish 0,516; Smallish 0,035; Healthy 0,007). Weighted sampler
mengambil sampel latih dengan peluang berbanding terbalik dengan frekuensi
kelas, sehingga setiap batch memuat kelas langka sesering kelas mayoritas.

### 8.2 Hasil Tuning

**Tabel 4.** Perbandingan lima konfigurasi pada validation set.

| Run | Skema | LR | Imbalance | Epoch terbaik | F1-macro val | Akurasi val | Loss train/val | Waktu |
|---|---|---:|---|---:|---:|---:|---:|---:|
| R1 | head | 1e-4 | — | 8/13 | 0,4591 | 0,9462 | 0,197/0,199 | 287 s |
| R2 | all | 1e-4 | — | 9/14 | 0,7530 | 0,9711 | 0,059/0,104 | 549 s |
| R3 | stage4 | 5e-5 | — | 6/11 | 0,5278 | 0,9619 | 0,107/0,123 | 292 s |
| R4 | all | 1e-4 | weighted loss | 15/20 | 0,7537 | 0,9659 | 0,101/0,603 | 765 s |
| R5 | all | 1e-4 | weighted sampler | 6/11 | **0,7793** | 0,9646 | 0,051/0,109 | 430 s |

![Kurva R5](../outputs/figures/eval_curve_final.png)

**Gambar 4.** Kurva loss dan metrik validasi model terpilih (R5).

### 8.3 Analisis Hasil Tuning

1. **Head saja menipu bila hanya melihat akurasi.** R1 mencapai akurasi 0,946
   tetapi F1-macro hanya 0,459. Model menebak Healthy hampir selalu. Fitur
   ImageNet sudah memisahkan tajuk dengan cukup baik, tetapi head linear tidak
   cukup untuk kelas minoritas.
2. **Fine-tuning penuh mengalahkan skema parsial.** R2 (0,753) jauh di atas R3
   (0,528) dan R1 (0,459). Dengan 3.553 crop latih, membuka seluruh model masih
   memberi keuntungan; melatih 55,85% parameter belum cukup.
3. **Weighted loss tidak membantu F1.** R4 (0,754) praktis setara R2 (0,753),
   tetapi loss validasi naik ke 0,603. Bobot sangat besar untuk Dead membuat
   model ragu pada semua kelas, dan peningkatan recall kelas langka tidak cukup
   untuk menutupi penurunan kelas lain.
4. **Weighted sampler memberi hasil terbaik.** R5 mencapai F1-macro 0,779 tanpa
   mengorbankan akurasi (0,9646). Keuntungannya berasal dari komposisi batch
   yang seimbang, sementara skala loss tetap wajar sehingga optimisasi stabil.
5. **Selisih R2 dan R5 kecil.** Validation hanya 762 sampel dengan Dead = 2,
   sehingga perbedaan 0,026 dapat berasal dari variasi acak. Keduanya dilaporkan;
   R5 dipilih karena memakai metrik pemilihan yang sama dan tidak ada kerugian
   akurasi.

### 8.4 Ablasi Augmentasi

Setelah lima skema di atas, preset augmentasi diuji dengan konfigurasi tetap
(skema `all`, weighted sampler, LR 1e-4). Hasil seed 42:

| Run | `--aug` | `--jitter` | F1-macro val | Epoch terbaik |
|---|---|---|---:|---:|
| `r_aug_tanpa` | tanpa | – | 0,7355 | 5/10 |
| `r_aug_sedang` (= R5) | sedang | penuh | 0,7793 | 6/11 |
| `r_aug_kuat` | kuat | ringan | **0,8155** | 5/10 |
| `r_jit_tanpa` | sedang | tanpa | 0,7814 | 4/9 |
| `r_jit_ringan` | sedang | ringan | 0,8116 | 9/14 |

Karena `kuat` dan `jit_ringan` melampaui ambang noise 0,015, keduanya diulang
dengan seed 43 dan 44:

| Konfigurasi | Seed 42 | Seed 43 | Seed 44 | Rata-rata ± sd |
|---|---:|---:|---:|---:|
| `kuat` | 0,8155 | 0,8701 | 0,8193 | **0,8350 ± 0,0305** |
| `jit_ringan` | 0,8116 | 0,8240 | 0,7794 | 0,8050 ± 0,0230 |
| `sedang` (baseline) | 0,7793 | 0,7940 | 0,7853 | 0,7862 ± 0,0074 |

Yang dapat disimpulkan:

- **Tanpa augmentasi jelas lebih buruk** (0,7355), lebih rendah di Healthy,
  Smallish, dan Yellowish sekaligus.
- **`kuat` lebih baik dari baseline di ketiga seed**; seed terendahnya (0,8155)
  masih di atas seed tertinggi baseline (0,7940). Selisih rata-rata +0,0488.
- **Kenaikan per-kelas tidak konsisten.** F1 Yellowish `kuat` bergerak
  0,4000–0,6957 antar-seed (n = 8); Dead benar 1 atau 2 dari 2 secara acak. Jadi
  keunggulan `kuat` tidak bisa dijelaskan sebagai "memperbaiki kelas langka".
- **Jitter p=0,3 memberi keuntungan kecil** (+0,0188 rata-rata), dengan seed 44
  hanya +0,0148 — tepat di ambang noise.
- **Model final yang dilaporkan tetap R5 (`sedang`).** Rekomendasi `kuat` untuk
  eksperimen berikutnya dicatat, tetapi mengganti model final tanpa menguji TTA
  pada `kuat` dan tanpa kebijakan test yang jelas tidak dilakukan di sini.

Rincian lengkap, termasuk dekomposisi per kelas dan keterbatasan:
`outputs/reports/eksperimen_aug.md`.

### 8.5 Tahap Decoupled

Satu eksperimen tambahan mengikuti anjuran penanganan data timpang dua tahap:
setelah melatih `r5_sampler`, seluruh backbone dibekukan dan hanya head (3.076
parameter) dilatih ulang pada **subset train seimbang** 6 pohon per kelas
(24 sampel), dengan CrossEntropy tanpa bobot kelas.

| Run | F1-macro val | Healthy | Smallish | Yellowish | Dead |
|---|---:|---:|---:|---:|---:|
| `r5_sampler` (tahap 1) | 0,7793 | 0,9816 | 0,9134 | 0,5556 | 0,6667 |
| `r_decoupled` | 0,7793 | 0,9816 | 0,9134 | 0,5556 | 0,6667 |
| `r_decoupled_tanpa` | 0,7784 | 0,9807 | 0,9105 | 0,5556 | 0,6667 |

**Hasilnya negatif.** Tahap 2 identik sampai empat desimal dengan tahap 1. Loss
latih turun (0,0857 → 0,0357) tetapi loss validasi datar, jadi head hanya
menghafal 24 sampel. Penyebabnya bukan implementasi, melainkan **batas data**:
kelas Dead hanya punya 6 pohon latih, sehingga subset seimbang tidak bisa lebih
besar dari 24 sampel. Teknik ini dilaporkan sebagai percobaan negatif, bukan
disembunyikan. Rincian: `outputs/reports/eksperimen_decoupled.md`.

---

## 9. Hasil Evaluasi Test Set

Pemilihan konfigurasi (skema, LR, penanganan imbalance, dan checkpoint) seluruhnya
memakai validation set. Angka final di bawah dilaporkan dari **satu** model terpilih.

**Catatan protokol yang harus dibaca bersama angka di bawah.** Test set tidak
sepenuhnya netral. Setelah model terpilih, empat run pembanding (R1–R4) dan R5
tanpa TTA juga dievaluasi di test atas permintaan tim; rinciannya ada di
`outputs/reports/eksperimen_test.md`. Evaluasi ulang itu **tidak** mengubah
pilihan model — keputusan tetap mengikuti validation set — tetapi pembaca harus
tahu bahwa test sudah dilihat lebih dari satu kali. Model terpilih adalah
R5 (seluruh layer, weighted sampler, epoch 6).

Prediksi memakai **test-time augmentation (TTA) flip horizontal**: softmax citra
asli dirata-ratakan dengan softmax citra yang dicerminkan kiri-kanan. Varian TTA
dipilih dari validation set sebelum test disentuh: F1-macro 0,7793 tanpa TTA →
0,8329 dengan TTA sebagaimana diimplementasikan `src/inference.py` (flip vertikal
saja 0,7913; gabungan keduanya 0,8088). TTA yang sama dipakai API, sehingga angka
laporan mencerminkan yang dilihat pengguna aplikasi.

Namun keuntungan TTA **tidak stabil antar-seed** dan pada test hanya mengubah
2 dari 762 prediksi. Karena itu angka dengan dan tanpa TTA dilaporkan berdampingan
(Tabel 5b), dan pembahasan lengkapnya ada di §10.4.

**Tabel 5.** Metrik keseluruhan pada test set (762 sampel).

| Metrik | Nilai |
|---|---:|
| Akurasi | 0,9685 |
| Precision macro | 0,8642 |
| Recall macro | 0,9127 |
| **F1-macro** | **0,8844** |
| Precision weighted | 0,9702 |
| Recall weighted | 0,9685 |
| F1-weighted | 0,9692 |

**Tabel 5b.** Sensitivitas TTA: validasi tiga seed dan test set.

| Set | Tanpa TTA | Dengan TTA flip-H | Selisih |
|---|---:|---:|---:|
| Val, seed 42 | 0,7793 | 0,8329 | +0,0536 |
| Val, seed 43 | 0,7940 | 0,7940 | 0,0000 |
| Val, seed 44 | 0,7853 | 0,7749 | −0,0104 |
| Val, rata-rata ± sd | 0,7862 ± 0,0074 | 0,8006 ± 0,0296 | +0,0144 ± 0,0343 |
| Test (model final) | 0,8750 | 0,8844 | +0,0094 |

Pada test, TTA hanya mengubah **2 dari 762** prediksi (736 → 738 benar). Rincian
angka val ada di `outputs/reports/eksperimen_ensemble.md`; checkpoint seed 43/44
tidak disimpan di repo (masing-masing ±106 MB), jadi angkanya tidak dapat dihitung
ulang tanpa melatih ulang.

**Tabel 6.** Performa per kelas pada test set.

| Kelas | n test | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Healthy | 627 | 0,9840 | 0,9809 | 0,9824 |
| Smallish | 125 | 0,9274 | 0,9200 | 0,9237 |
| Yellowish | 8 | 0,5455 | 0,7500 | 0,6316 |
| Dead | 2 | 1,0000 | 1,0000 | 1,0000 |

![Confusion matrix](../outputs/figures/eval_cm_final.png)

**Gambar 5.** Confusion matrix test set: jumlah sampel (kiri) dan persen per
baris (kanan).

Selisih antara F1-macro (0,8844) dan F1-weighted (0,9692) menunjukkan kelas
minoritas masih tertinggal, meskipun jauh lebih baik dibanding skema head saja.

**Tabel 7.** Confusion matrix test set (baris = aktual, kolom = prediksi).

| Aktual \ Prediksi | Healthy | Smallish | Yellowish | Dead |
|---|---:|---:|---:|---:|
| Healthy | **615** | 8 | 4 | 0 |
| Smallish | 9 | **115** | 1 | 0 |
| Yellowish | 1 | 1 | **6** | 0 |
| Dead | 0 | 0 | 0 | **2** |

Dari 762 sampel, 738 terklasifikasi benar dan 24 salah. Rincian kesalahan:
Smallish → Healthy 9, Healthy → Smallish 8, Healthy → Yellowish 4, lalu
Smallish → Yellowish, Yellowish → Healthy, dan Yellowish → Smallish
masing-masing 1. Pola ini konsisten dengan karakter data: kekeliruan terbesar
terjadi antara Healthy dan Smallish, dua kelas yang perbedaannya hanya ukuran
tajuk, dan Smallish di-upscale dari bbox yang lebih kecil (median 50 px) sehingga
detail pembedanya melembut. Keempat kesalahan Healthy → Yellowish menunjukkan
warna tajuk yang menguning ringan bisa tertukar dengan variasi warna alami
Healthy. Tidak ada sampel Dead yang salah, tetapi angka ini hanya berasal dari
2 sampel.

---

## 10. Diskusi

### 10.1 Kinerja Swin-T

Model mengenali Healthy (F1 0,982) dan Smallish (F1 0,924) dengan baik. Dua kelas
ini menyumbang 752 dari 762 sampel uji, sehingga angka tersebut relatif stabil
secara statistik. Kesalahan yang tersisa terutama berupa tertukarnya Smallish
dengan Healthy, yang masuk akal: perbedaan keduanya adalah ukuran tajuk, dan
Smallish di-upscale lebih agresif dari bbox yang lebih kecil (median 50 px
menjadi 224 px) sehingga detail pembeda ikut melembut.

### 10.2 Apakah Penanganan Imbalance Berhasil?

Sebagian. Weighted sampler memberi keuntungan kecil namun konsisten pada
F1-macro (0,779 vs 0,753 di validasi) tanpa mengorbankan akurasi. Weighted loss
tidak membantu dan membuat loss validasi naik. Yang paling berpengaruh justru
keputusan **metrik**: memilih checkpoint berdasarkan F1-macro, bukan akurasi,
mencegah model jatuh ke tebakan "semua Healthy" — perbedaan yang terlihat jelas
antara R1 (akurasi 0,946, F1 0,459) dan R5 (akurasi 0,965, F1 0,779).

### 10.3 Keterbatasan

1. **Dead hanya 2 sampel uji dan 6 sampel latih.** F1 = 1,0 pada test tidak
   bermakna secara statistik; ini hasil dari 2 sampel. Angka tersebut tidak
   boleh diklaim sebagai performa model pada pohon mati.
2. **Yellowish hanya 8 sampel uji.** Precision 0,50 berarti separuh prediksi
   Yellowish salah. Satu-dua sampel dapat menggeser angka ini secara besar.
3. **Mismanaged tidak ada di data.** Model empat kelas; kelas kelima tidak dapat
   dievaluasi karena tidak ada satu anotasi pun pada rilis MOPAD yang dipakai.
4. **Tumpang tindih piksel antar-pohon** (median 21% luas crop dengan crop latih
   terdekat) adalah sifat dataset. Yang dijamin split adalah tidak ada pohon yang
   dipakai dua kali.
5. **Tiga seed, bukan banyak.** Konfigurasi terpilih dilatih ulang dengan seed
   43 dan 44 (konfigurasi identik). Val macro-F1: 0,779 / 0,794 / 0,785 tanpa
   TTA (rata-rata 0,786, simpangan baku 0,007) dan 0,833 / 0,794 / 0,775 dengan
   TTA. Selisih antar-konfigurasi di bawah ~0,015 karena itu tidak dapat
   dibedakan dari noise. Ensemble tiga seed tidak mengalahkan model tunggal
   terbaik (0,816 vs 0,833), sehingga tidak dipakai. Rincian:
   `outputs/reports/eksperimen_ensemble.md`.
6. **Dataset hanya dari tiga ortomosaik.** Generalisasi ke kebun, kamera, atau
   ketinggian terbang lain belum diuji.

---

### 10.4 Sensitivitas TTA dan Protokol Pemilihannya

TTA flip horizontal dipilih dari validation set, **bukan** dari test. Namun
pemilihan itu punya kelemahan yang perlu dinyatakan terbuka.

**Angka yang mendasari pilihan.** Tanpa TTA, val macro-F1 seed 42 = 0,7793.
Dengan TTA flip-H = 0,8329; flip vertikal saja 0,7913; gabungan keduanya 0,8088.
Jadi TTA-H menang +0,0536 di seed 42. Kedua angka utama dihitung ulang dari
checkpoint untuk laporan ini (`outputs/reports/eksperimen_tta.md`).

**Dekomposisi per kelas — sumber keuntungannya.** Hampir seluruh kenaikan berasal
dari kelas Yellowish, yang hanya punya 8 sampel di val:

| Kelas | n | F1 tanpa TTA | F1 dengan TTA | Selisih | Andil ke macro-F1 |
|---|---:|---:|---:|---:|---:|
| Healthy | 627 | 0,9816 | 0,9824 | +0,0008 | +0,0002 |
| Smallish | 125 | 0,9134 | 0,9206 | +0,0072 | +0,0018 |
| Yellowish | 8 | 0,5556 | 0,7619 | +0,2063 | **+0,0516** |
| Dead | 2 | 0,6667 | 0,6667 | 0,0000 | 0,0000 |

Recall Yellowish naik dari 5/8 menjadi 8/8. Dibagi empat kelas, itu menyumbang
**96% dari total kenaikan**. Artinya "TTA menaikkan macro-F1 +0,054" secara
teknis benar, tetapi isinya adalah **tiga gambar menguning yang kebetulan menjadi
benar**, bukan perbaikan yang menyebar ke semua kelas.

**Kenapa angka itu rapuh.** Val hanya memuat **8 Yellowish dan 2 Dead**. Satu
sampel Dead yang berubah prediksi menggeser F1 kelas Dead dari 1,0 ke 0,0, yaitu
**0,25 poin macro-F1** — sekitar 34 kali simpangan baku antar-seed (0,0074). Satu
sampel Yellowish menggeser sekitar 0,045. Jadi kenaikan +0,0536 pada seed 42
setara dengan satu-dua sampel yang kebetulan cocok dengan TTA.

**Bukti dari dua seed lain.** Pada konfigurasi identik, TTA memberi +0,0536
(seed 42), 0,0000 (seed 43), dan −0,0104 (seed 44). Rata-rata +0,0144 dengan
simpangan baku 0,0343 — lebih besar dari rata-ratanya. Di test, TTA hanya mengubah
2 dari 762 prediksi (+0,0094). Kesimpulan jujur: **TTA dipertahankan karena
(a) rata-ratanya positif, (b) dipilih sebelum test, dan (c) tidak menambah biaya,
bukan karena terbukti unggul.**

**Keputusan protokol.** TTA-H tetap dipakai untuk angka final dan API. Alternatif
yang lebih konservatif — melaporkan tanpa TTA (0,8750) — juga sah dan sudah
disediakan di Tabel 5b. Yang **tidak** boleh dilakukan adalah memilih varian TTA
atau model berdasarkan test; itu tidak terjadi di sini (semua pilihan memakai val).

**Keterbatasan bukti.** Checkpoint seed 43 dan 44 dihapus (masing-masing ±106 MB)
sehingga angka val ketiga seed tidak dapat dihitung ulang tanpa melatih ulang
konfigurasi R5 dengan seed tersebut (`--skema all --sampler --seed 43/44`).
Angka seed 42 dapat dihitung ulang kapan saja karena `r5_sampler.pt` tersedia.

### 10.5 Eksperimen Lanjutan: Varians Seed dan Resolusi Input

Dua pertanyaan lanjutan diuji setelah evaluasi test set, memakai validation set
saja.

**Varians antar-seed.** Konfigurasi R5 dilatih ulang dengan seed 43 dan 44.
Macro-F1 validasi: 0,7793 (seed 42), 0,7940 (43), 0,7853 (44) tanpa TTA;
rata-rata 0,7862 dengan simpangan baku 0,0074. Ensemble rata-rata softmax ketiga
model memberi 0,8076–0,8163, masih di bawah model tunggal terbaik dengan TTA
(0,8329), sehingga ensemble tidak dipakai. Keuntungan TTA juga tidak seragam
antar-seed (+0,054 / 0,000 / −0,010); di test set +0,0094.

**Resolusi input 384 px.** Crop 384 dibuat ulang dari tile asli. Model yang
dilatih pada 224 lalu diuji pada 384 jatuh ke macro-F1 0,35 — model harus
dilatih pada resolusi yang dipakai, karena grid patch 96×96 tidak sepadan
dengan window 7×7. Crop 384 yang diperkecil ke 224 memberi 0,759, setara crop
224 (0,779). Latih ulang penuh pada 384 px belum selesai (mesin kehabisan
memori); perintah dan kriteria penerimaannya ada di
`outputs/reports/eksperimen_resolusi.md`.

---

## 11. Perbandingan Kualitatif dengan Arsitektur Lain

Bagian ini bersifat **kualitatif dan berbasis literatur**. Tidak ada model
pembanding yang dilatih ulang pada data ini, sehingga tidak ada angka akurasi
pembanding yang dapat diklaim.

| Arsitektur | Karakteristik | Perkiraan perilaku pada data ini |
|---|---|---|
| ResNet-50 (He et al., 2016) | CNN residual 50 layer, 25,6 juta parameter, induktif bias lokal kuat | Kuat pada dataset kecil karena bias konvolusi; namun tidak punya atensi global, sehingga pola tajuk yang tersebar bisa kurang tertangkap |
| EfficientNet-B0 (Tan & Le, 2019) | Penskalaan majemuk, 5,3 juta parameter, sangat efisien | Biaya komputasi paling rendah; kapasitas lebih kecil sehingga kelas langka berisiko lebih sulit dipisahkan |
| ViT-Base (Dosovitskiy et al., 2021) | Transformer murni, 86 juta parameter, atensi global penuh | Butuh data lebih banyak; pada 3.553 crop latih berisiko overfitting lebih tinggi daripada Swin-T |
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

1. Transfer learning Swin-T dengan head empat kelas mencapai akurasi 0,9685 dan
   F1-macro 0,8844 pada 762 pohon uji (TTA flip horizontal).
2. Fine-tuning seluruh model mengalahkan skema head-saja dan stage-4 secara
   jelas; head-saja menghasilkan akurasi tinggi tetapi F1-macro rendah.
3. Weighted sampler adalah teknik penanganan imbalance yang paling efektif di
   antara yang diuji; weighted loss tidak memberi keuntungan pada F1.
4. Pemilihan model berdasarkan F1-macro, bukan akurasi, merupakan keputusan
   metodologis yang paling berpengaruh pada hasil.
5. Dataset MOPAD yang dipakai tidak memuat kelas Mismanaged, dan kelas Dead serta
   Yellowish terlalu sedikit untuk evaluasi yang kuat. Kedua hal ini dibatasi dan
   dilaporkan secara eksplisit, bukan disamarkan.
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
| `src/model.py` | Swin-T + head 4 kelas + skema unfreeze (FR-14..FR-16) |
| `src/train.py` | loop pelatihan, checkpoint, early stop, tahap decoupled (FR-19..FR-21) |
| `src/evaluate.py` | metrik, confusion matrix, laporan per kelas (FR-22..FR-25) |

## Lampiran B — Reproduksi

```bash
uv sync                                        # environment (torch CUDA 12.8)
uv run python -m src.audit                     # audit dataset
uv run python -m src.split                     # split per pohon
uv run python -m src.preprocess                # crop RoI 224x224
uv run python -m src.eda                       # EDA
uv run python -m src.train --skema all --lr 1e-4 --sampler --nama r5_sampler
uv run python -m src.evaluate --ckpt outputs/models/r5_sampler.pt --nama final
```

## Lampiran C — Notebook

| Notebook | Isi |
|---|---|
| `notebooks/01_audit_split_eda.ipynb` | audit → split → crop → EDA |
| `notebooks/02_pelatihan.ipynb` | lima eksperimen, kurva, justifikasi |
| `notebooks/03_evaluasi.ipynb` | evaluasi test set, confusion matrix, diskusi |
