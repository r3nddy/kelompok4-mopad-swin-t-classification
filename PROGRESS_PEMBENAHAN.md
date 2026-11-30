# Progress Pembenahan Tugas — Kelompok 4 MOPAD + Swin-T

Baseline audit: 2026-11-30 (HEAD `39ccc51`, sama dengan `origin/main`).

Dokumen ini mencatat **rencana pembenahan** untuk butir-butir yang belum selesai
pada audit terakhir, beserta statusnya. Setiap status harus diperbarui **hanya
setelah ada bukti di `git log` / file** (path:baris, nama commit, atau run
`run_*.json`). Tanpa bukti, status tetap `BELUM` — jangan menebak.

**Aturan kerja (tidak berubah):**

- Semua logika tetap di `src/`, notebook hanya memanggil.
- Test set hanya untuk pelaporan, tidak pernah untuk memilih apa pun.
- Validasi dipakai untuk memilih; angka yang dilaporkan harus bisa ditelusuri ke file.
- Kode, komentar, dan docstring berbahasa Indonesia.
- Perubahan di-commit **dan** di-`push` ke `origin/main` (notebook Colab meng-clone repo).

---

## Ringkasan status

| No | Butir | Status sekarang | Target |
|---|---|---|---|
| A1 | Preset augmentasi `tanpa` / `sedang` / `kuat` di `src/dataset.py` | SELESAI (2026-11-30) | Selesai + tes `main()` |
| A2 | `--aug` dan `--jitter` di `src/train.py`, tercatat di `run_*.json` | SELESAI (2026-11-30) | Selesai |
| A3 | Ablasi 3 level augmentasi (seed 42, +seed 43/44 bila Δ<0,015) | SELESAI (2026-11-30) | Run + `eksperimen_aug.md` |
| A4 | Ablasi jitter (tanpa / p=0,3 / penuh) pada satu level saja | SELESAI (2026-11-30) | Run + laporan |
| A5 | Tahap *decoupled* (bekukan backbone, head class-balanced di subset seimbang) | SELESAI (2026-11-30) — hasil negatif | Kode + run |
| A6 | Notebook "10b. Ablasi augmentasi", estimasi runtime, tabel Bagian 7 | SELESAI (2026-11-30) | Selesai |
| A7 | Push `src/` ke `origin/main` | **TERVERIFIKASI (2026-11-30)**: `origin/main` (`de7d577`) sudah memuat `preset_augmentasi`, `SLIDE.md`, notebook 00 baru. Perubahan lokal setelah itu (README, notebook 00) belum di-push | Push terakhir |
| B9 | Dokumentasi optimizer/scheduler/WD/epoch + LR head vs backbone di laporan | SELESAI (2026-11-30) | Lengkap + justifikasi |
| B13 | Slide presentasi; laporan `.docx` sesuai format (Cambria 12, spasi 1,5, A4, cover, maks 20 hlm) | BELUM | Selesai |
| C | Ketidakcocokan angka (R4 acc val, TTA 0,8240 vs 0,8329) | SELESAI (2026-11-30) | Satu angka kanonik |
| K1 | Pemilihan TTA flip-H berdasarkan val yang noise (σ 0,0074) | SELESAI (2026-11-30) | Dilaporkan jujur / protokol ditegaskan |
| K2 | Klaim "test dipakai sekali" vs 6 evaluasi test di `outputs/reports/` | SELESAI (2026-11-30) | Dilaporkan sebagai keterbatasan |
| N1 | Klaim Dead "tidak terukur" konsisten di README/laporan/notebook | SELESAI | — |
| N2 | Kode dan komentar berbahasa Indonesia, docstring gaya `src/` | SELESAI | — |

Legenda: **BELUM** = tidak ada jejak di repo · **KODE SIAP** = implementasi ada dan
lulus smoke test, run eksperimen belum dijalankan · **SEBAGIAN** = ada sebagian ·
**SELESAI** = ada bukti · **Terbuka** = sudah dilaporkan, keputusan ada di tim/dosen.

---

## Bagian A — Tugas implementasi

### A1. Preset augmentasi di `src/dataset.py`

**Kondisi awal (terverifikasi):** `src/dataset.py:36-47` hanya punya satu transform
latih: flip H/V, `RandomRotation(15)` **tanpa `fill=`** (jadi isi sudut = 0 / hitam),
`ColorJitter(brightness/contrast/saturation=0.2)` dengan p=1 penuh. Val/test bersih
(`dataset.py:50-57, 124-126`).

**Yang harus dibuat:**

- `preset_augmentasi(nama: str) -> transforms.Compose` dengan tiga nilai:
  - `"tanpa"` — tanpa augmentasi; hanya `ToTensor` + `Normalize`.
  - `"sedang"` — **identik** dengan transform lama `dataset.py:36-47` (jangan diubah
    satu nilai pun, supaya ketujuh run lama tetap sah).
  - `"kuat"` — flip H/V, `RandomRotation([90, 180, 270])` (rotasi sudut kanan),
    `RandomAffine(translate=(0.05, 0.05), scale=(0.9, 1.1))`, `GaussianBlur`,
    `ColorJitter(..., p=0.3)`, `fill=(128,128,128)`.
- `buat_dataloader(..., preset: str | None = None)`: default `"sedang"` untuk train,
  tanpa augmentasi untuk val/test. Val/test **tidak boleh** memakai preset apa pun.
- `main()` mengecek ulang: bentuk tensor, rentang, dan bahwa val/test tanpa augmentasi.

**Daftar periksa selesai:**

- [x] `preset_augmentasi` ada dengan tiga nama dan nilai persis.
- [x] `"sedang"` identik dengan transform lama: `preset_augmentasi("sedang","penuh")`
      mengembalikan `transform_train()` apa adanya, dan `python -m src.dataset`
      meng-assert `str(...) == str(transform_train())`.
- [x] Tidak ada `RandomRotation` yang meninggalkan `fill=0` di preset mana pun
      kecuali `"sedang"` (sengaja, itu definisi transform lama). `"kuat"` memakai
      `RandomChoice(RandomRotation((90,90)/(180,180)/(270,270), fill=(128,128,128)))`
      — rentang `(90,90)` = sudut tetap, bukan ±90.
- [x] Val/test bersih dari augmentasi (di-assert di `main()` untuk ketiga preset).
- [ ] Commit + push.

Bukti: `src/dataset.py` (`PRESET_AUG`, `PILIHAN_JITTER`, `preset_augmentasi`,
`buat_dataloader(..., preset=, jitter=)`); keluaran `python -m src.dataset`:
`OK: preset 'sedang' identik transform lama; val bersih untuk semua preset.`

---

### A2. `--aug` dan `--jitter` di `src/train.py`, tercatat di `run_*.json`

**Kondisi awal (terverifikasi):** `src/train.py:264-292` tidak punya `--aug`;
`train.py:234-252` tidak menulis augmentasi ke `run_*.json`. Akibatnya "ketujuh run
transform identik" hanya bisa dibuktikan dari kode, bukan dari artefak.

**Yang harus dibuat:**

- `latih(..., aug: str = "sedang", jitter: str | None = None)` → diteruskan ke
  `buat_dataloader("train", ...)`.
- CLI: `--aug {tanpa,sedang,kuat}` (default `sedang`) dan `--jitter {tanpa,ringan,penuh}`
  (default `None` = ikut preset).
- `ringkasan` run JSON mendapat kunci `"aug"` dan `"jitter"` (nilai efektif, bukan
  `None`).
- Untuk run lama: **jangan** mengubah file `run_r1..r7.json`. Tambahkan catatan di
  `eksperimen_perbandingan.md` bahwa ketujuh run memakai preset `"sedang"` (dari kode
  `train.py:139`), atau tulis ulang field-nya lewat skrip kecil yang terdokumentasi.
- Notebook 00 Langkah 10: `RUNS` memakai `aug="sedang"` eksplisit.

**Daftar periksa selesai:**

- [x] `--aug` dan `--jitter` ada di `--help`.
- [x] `run_*.json` baru memuat `"aug"` dan `"jitter"` (nilai efektif; `--aug kuat`
      tanpa `--jitter` tercatat `jitter="ringan"`). Kunci yang sama ditulis ke
      checkpoint.
- [x] Run lama tercatat transform-nya: catatan di `eksperimen_perbandingan.md`
      (bagian Catatan) menyatakan r1–r7 = `aug="sedang", jitter="penuh"`, tanpa
      mengubah `run_r1..r7.json`.
- [ ] Commit + push.

Bukti: `src/train.py` (`latih(..., aug=, jitter=)`, `--aug`, `--jitter`);
smoke test: `latih('smoke_aug', aug='kuat')` → JSON `{"aug": "kuat", "jitter": "ringan"}`.

---

### A3. Ablasi 3 level augmentasi

**Protokol yang disepakati (tulis di hasil):**

- Konfigurasi tetap: skema `all`, weighted sampler, LR 1e-4, batch 32, WD 0,05,
  seed 42, penilaian **val macro-F1** (bukan test).
- Run: `r_aug_tanpa`, `r_aug_sedang`, `r_aug_kuat`.
- Jika **selisih macro-F1 val < 0,015**: ulang level yang bersangkutan dengan seed 43
  dan 44. Laporkan rata-rata dan simpangan baku antar-seed, bukan satu angka.
- **Peringatan sensitivitas val:** val hanya berisi Dead 2 dan Yellowish 8. Satu sampel
  Dead salah menurunkan macro-F1 ~0,25; satu Yellowish salah ~0,045. Karena itu
  kesimpulan harus memakai 3 seed bila ambang terlewati, dan dibaca bersama F1 per kelas.

**Daftar periksa selesai:**

- [x] Tiga `run_r_aug_*.json` ada (seed 42). → 0,7355 / 0,7793 / 0,8155.
- [x] Bila Δ<0,015: `run_*_seed43/44` untuk level terkait ada. → ambang terlewati
      oleh `kuat` (+0,0362) dan `jit_ringan` (+0,0323), keduanya diulang seed 43/44.
      `r_aug_kuat`: 0,8155 / 0,8701 / 0,8193 (rata-rata 0,8350 ± 0,0305).
      `r_jit_ringan`: 0,8116 / 0,8240 / 0,7794 (rata-rata 0,8050 ± 0,0230).
      Baseline `sedang`: 0,7862 ± 0,0074.
- [x] `outputs/reports/eksperimen_aug.md` memakai format sama dengan `eksperimen_resolusi.md`
      (latar, hasil tabel, pembacaan, keputusan) + dekomposisi per kelas.
- [ ] Commit + push.

Bukti: `outputs/reports/run_r_aug_{tanpa,sedang,kuat}{,_s43,_s44}.json`,
`run_r_jit_{tanpa,ringan}{,_s43,_s44}.json`, `eval_val_r_*.json`,
`outputs/reports/eksperimen_aug.md`. Checkpoint di `outputs/models/` (ignored Git).

---

### A4. Ablasi jitter (tanpa / p=0,3 / penuh)

**Aturan untuk menghindari efek tercampur:** jitter diuji pada **satu level** saja,
yaitu `"sedang"` (tanpa rotasi 90°). Preset `"kuat"` sudah memuat jitter p=0,3, jadi
jangan ablasi jitter di `"kuat"` karena efek jitter dan rotasi sudut kanan tidak
bisa dipisahkan.

**Run:** `r_jit_tanpa` (sedang tanpa jitter), `r_jit_ringan` (sedang + jitter p=0,3),
`r_jit_penuh` (sedang + jitter p=1, = transform lama). Seed 42; ulang 43/44 bila Δ<0,015.

**Daftar periksa selesai:**

- [x] Tiga run jitter ada dan `"aug"`/`"jitter"` tercatat di JSON.
      `r_jit_tanpa` 0,7814 · `r_jit_ringan` 0,8116 (+ seed 43/44: 0,8240 / 0,7794).
      Jitter p=0,3 di preset `sedang` menaikkan rata-rata +0,0188 vs baseline.
- [x] Hasil masuk `eksperimen_aug.md` (sub-bagian jitter + tabel seed).
- [ ] Commit + push.

Bukti: `outputs/reports/run_r_jit_*.json`, `eval_val_r_jit_*.json`.

---

### A5. Tahap *decoupled*

**Kondisi awal (terverifikasi):** tidak ada kode decoupled. Skema `head`
(`model.py:63-77`) membekukan backbone tetapi `train.py:139-140` tetap memakai sampler
penuh 3553 sampel — itu **bukan** decoupled.

**Yang harus dibuat (draf desain):**

1. Tahap 1: latih seperti `r5_sampler` (backbone + head, sampler), simpan checkpoint.
2. Tahap 2: muat bobot tahap 1, **bekukan seluruh backbone**, latih ulang **head saja**
   (atau head + norm terakhir — tulis yang dipilih) dengan `CrossEntropyLoss(weight=...)`
   pada **subset seimbang** dari train.
3. Subset seimbang: dibatasi `min(Healthy 2925, Smallish 582, Yellowish 40, Dead 6)` = **6 per kelas** (24 sampel, 4 kelas). Konsekuensi: head terlatih dari ~24 sampel → **dugaan: berisiko underfit** dan sangat berisik. Alternatif: oversample Dead dengan penggantian (subset ~40–100 per kelas), atau pertahankan class weight di subset. Laporkan hasil apa pun.
4. Evaluasi: val macro-F1 dan F1 per kelas, dibandingkan dengan `r5_sampler`; keputusan
   hanya dari val. Test hanya dilaporkan setelah keputusan.
5. Modul: fungsi baru di `src/train.py` (mis. `latih_decoupled`) atau modul terpisah
   `src/decoupled.py`; dokumentasikan di docstring modul dan Lampiran A laporan.

**Daftar periksa selesai:**

- [x] Kode tahap 1→2 ada dengan docstring bahasa Indonesia.
      `latih_decoupled()` + `subset_seimbang()` di `src/train.py`, CLI
      `--decoupled-dari`, `--per-kelas`, `--lr-head`.
- [x] Minimal satu run decoupled tersimpan (`run_*`, checkpoint, hist).
      Dua run: `r_decoupled` (aug sedang) 0,7793 dan `r_decoupled_tanpa` 0,7784.
- [x] Penanganan Dead (6 sampel) dijelaskan tertulis: docstring `latih_decoupled`
      menyatakan subset dibatasi 6/kelas (24 sampel) dan berisiko underfit.
      **Terbukti underfit:** identik dengan tahap 1 sampai 4 desimal.
- [x] Hasil (positif atau negatif) masuk `outputs/reports/`.
      `outputs/reports/eksperimen_decoupled.md` + LAPORAN §8.5.
- [ ] Commit + push.

Bukti: `src/train.py` (`subset_seimbang`, `latih_decoupled`);
`outputs/reports/run_r_decoupled{,_tanpa}.json`, `hist_r_decoupled*.csv`,
`eval_val_r_decoupled*.json`. Loss train 0,0857 → 0,0357 dengan loss val datar 0,11.

---

### A6. Notebook dan dokumentasi

- [x] `notebooks/00_alur_lengkap_colab.ipynb`: sel markdown + kode **"10b. Ablasi
      augmentasi"** (id `c10b-m`, `c10b-c`) dengan pola sama Langkah 10: daftar
      `ABLASI`, lewati run yang `run_*.json`-nya sudah ada, cetak tabel dari JSON.
- [x] Estimasi runtime di Daftar Isi diperbarui: 5 run ablasi ≈ 38 menit → total
      ±90–105 menit bila ablasi dijalankan, kembali 50–65 menit bila dilewati.
- [x] Tabel augmentasi di Bagian 7 memuat ketiga preset.
- [x] README bagian Augmentasi + contoh CLI diperbarui.
- [x] `LAPORAN.md` §4.3 diperbarui (tabel tiga preset + `--jitter`).
- [ ] Commit + push.

Bukti: notebook 00 (46 sel; `c10b-m`, `c10b-c` sebelum `c33`), `README.md` bagian
Model + Cara menjalankan, `laporan/LAPORAN.md` §4.3.

---

### A7. Push ke `origin/main`

- [ ] `git status --short --branch` menampilkan `main...origin/main` tanpa `ahead`.
- [ ] `git ls-tree -r origin/main --name-only | grep aug` (atau file terkait) menemukan
      hasil perubahan.
- [ ] Buka ulang notebook Colab dari badge README, pastikan clone mengambil versi baru.

Bukti: `______`

---

## Bagian B — Kepatuhan PDF

### B9. Dokumentasi strategi pelatihan

**Kondisi awal:** optimizer/scheduler/WD/epoch hanya di README dan
`eksperimen_perbandingan.md:3`; `LAPORAN.md` §8.1 (321-326) tidak menyebut AdamW,
cosine, WD, maupun epoch terbaik. LR head dan backbone tidak dipisah (`train.py:153`).

**Yang harus ditulis di `LAPORAN.md` §8.1:**

- [x] AdamW, LR 1e-4 (backbone dan head sama), cosine annealing (`T_max = epoch maks`),
      weight decay 0,05, batch 32, maks 20 epoch, patience 5.
- [x] Epoch terbaik per run: R1 8/13, R2 9/14, R3 6/11, R4 15/20, R5 6/11.
      R6/R7 tidak masuk tabel §8.1 karena hanya pengulangan seed; angkanya di §10.5.
- [x] Backbone dibekukan di fase awal: hanya pada skema `head` dan `stage4`; skema final
      melatih semua layer — ditulis sebagai pilihan, bukan kelalaian.
- [x] Justifikasi LR: R3 (5e-5) menggabungkan efek skema dan LR; **belum ada**
      sweep LR terpisah → ditulis sebagai keterbatasan.
- [x] Bila A5 dikerjakan: LR head/backbone terpisah di tahap decoupled (1e-3 vs 1e-4).

Bukti: `laporan/LAPORAN.md` §8.1 (tabel konfigurasi, tabel pembekuan, paragraf
justifikasi LR dan keterbatasannya).

### B13. Luaran dokumen

- [ ] Laporan `.docx`/`.pdf`: cover + identitas kelompok, daftar isi, Cambria 12,
      spasi 1,5, A4, margin normal, maks 20 halaman isi, kode Courier New 10.
- [x] Slide presentasi (±15 menit) + bahan tanya jawab (±10 menit).
      `laporan/SLIDE.md`: 15 slide + 6 pertanyaan tanya jawab. Belum diekspor ke
      `.pptx` (butuh aplikasi presentasi; konversi manual atau Marp).
- [ ] Simpan di `laporan/` dan sebutkan di README bagian Luaran.
      **Sebagian:** `laporan/SLIDE.md` sudah ada; README belum menyebutnya.

Bukti: `laporan/SLIDE.md` (15 slide). Laporan `.docx` belum dibuat.

---

## Bagian C — Konsistensi angka

- [x] **R4 akurasi val:** `run_r4_wloss.json` = 0,9659, sedangkan
      `eksperimen_perbandingan.md:12` dan `LAPORAN.md:352` = 0,9593. Tetapkan satu
      angka kanonik (cek `hist_r4_wloss.csv`) dan samakan di semua dokumen.
      **Selesai:** angka kanonik 0,9659 (dari `run_r4_wloss.json`; `hist_r4_wloss.csv`
      epoch 15 acc 0,9593 tetapi itu akurasi di epoch terbaik, sedangkan
      `acc_val_terbaik` = maksimum sepanjang run). Diperbaiki di
      `eksperimen_perbandingan.md:12`, `LAPORAN.md:352`, `notebooks/02_pelatihan.ipynb`
      (output sel tabel).
- [x] **TTA val:** `LAPORAN.md:389`, `src/inference.py:9-10`, `notebooks/03_evaluasi.ipynb:63`
      = 0,8240; `eksperimen_ensemble.md:20` = 0,8329. Tetapkan satu angka dan perbarui
      semua tempat. **Selesai:** 0,8329 dipakai (TTA sebagaimana diimplementasikan
      `src/inference.py`). Diperbarui di `LAPORAN.md` §9, `src/inference.py`,
      `notebooks/03_evaluasi.ipynb`.
- [x] Cek ulang trajektori val r5 yang dikutip di `eksperimen_ensemble.md:9` terhadap
      `hist_r5_sampler.csv`. **Selesai:** cocok (epoch 3 = 0,7784 dan epoch 6 = 0,7793;
      selisih 0,0009). Tidak ada perubahan.

Bukti: commit lokal 2026-11-30 (belum di-commit saat dokumen ini ditulis; lihat `git status`).

---

## Bagian K — Aturan keras yang terbuka

### K1. Pemilihan TTA pada noise val

`r5` naik +0,054 dengan TTA, tetapi `r7` turun -0,010 dan `r6` tetap, sementara
σ antar-seed = 0,0074. Pilihan TTA flip-H diambil dari val yang sama setelah seed
43/44 dilatih. **Tindakan:** laporkan r5 dengan/tanpa TTA di ketiga seed sebagai
rentang di laporan, dan tulis justifikasi eksplisit bila tetap memakai TTA-H.
Jangan mengubah interpretasi setelah melihat test.

- [x] Paragraf justifikasi/studi sensitivitas TTA ada di `LAPORAN.md` §9.
      **Selesai 2026-11-30.** `outputs/reports/eksperimen_tta.md` baru berisi:
      - angka val seed 42 **dihitung ulang** dari checkpoint (0,7793 tanpa TTA,
        0,8329 dengan TTA; test 0,8750 vs 0,8844) — cocok persis dengan laporan;
      - dekomposisi per kelas: **96% kenaikan (+0,0516 dari +0,0536) berasal dari
        kelas Yellowish** (recall 5/8 → 8/8). Healthy +0,0002, Smallish +0,0018,
        Dead 0,0000;
      - tabel tiga seed (+0,0536 / 0,0000 / −0,0104; rata-rata +0,0144 ± 0,0343);
      - peringatan bahwa checkpoint = epoch 6 yang dipilih dari val yang sama,
        jadi 0,7793/0,8329 sedikit optimistis.
      Laporan: Tabel 5b di §9 + §10.4 (dekomposisi, justifikasi, keputusan).
      Kode: `src/evaluate.py` dapat `--split {val,test}` untuk reproduksi.

### K2. Test dipakai lebih dari sekali

`outputs/reports/eval_test_r1..r4` + R5 tanpa TTA + `eval_final` = 6 evaluasi test,
sedangkan `LAPORAN.md:384` dan `README.md:94` menulis "sekali". **Tindakan:** samakan
bahasa klaim dengan `eksperimen_test.md:3-8` (test dipakai untuk membandingkan atas
permintaan tim; pemilihan tetap di val).

- [x] **Selesai (2026-11-30).** Klaim "dipakai sekali" diganti kalimat akurat di:
      `laporan/LAPORAN.md` (Abstrak + §9), `README.md` (tabel alur, kamus, perintah,
      FAQ), `notebooks/00_alur_lengkap_colab.ipynb` (Daftar Isi, Bagian 10, Bagian 11),
      `notebooks/03_evaluasi.ipynb` (judul + keterbatasan), template
      `src/evaluate.py` (docstring + teks `eval_*.md`), dan lima berkas
      `outputs/reports/eval_*.md`.
      `AUDIT_PROGRESS.md` sengaja dibiarkan karena itu catatan historis audit.

---

## Catatan risiko (untuk laporan, bukan untuk diperbaiki diam-diam)

1. Val memuat **Dead 2** dan **Yellowish 8** → macro-F1 val sangat berisik; satu
   sampel Dead ≈ 0,25 poin macro-F1.
2. Kelas Dead hanya **6 sampel latih**; setiap klaim performa Dead harus ditulis
   "tidak terukur (n=6 latih, n=2 uji)".
3. Crop tetangga berbagi median ~21% luas piksel — sifat dataset, bukan kebocoran split.
4. Normalisasi tetap ImageNet (tidak dihitung dari data) → tidak ada kebocoran.
5. Augmentasi tidak pernah aktif di val/test.

---

## Riwayat pembaruan

| Tanggal | Perubahan | Oleh |
|---|---|---|
| 2026-11-30 | Dokumen dibuat dari audit read-only (A1–A6 BELUM, B9 SEBAGIAN, B13 BELUM, K1/K2 terbuka, C 2 ketidakcocokan) | Audit |
| 2026-11-30 | Tahap 1 dikerjakan: C selesai (R4 0,9593→0,9659; TTA 0,8240→0,8329 di `LAPORAN.md`, `src/inference.py`, notebook 03); K2 selesai (klaim "sekali" diganti di 10 berkas). Belum di-commit. | Asisten |
| 2026-11-30 | Tahap 2 dikerjakan: A1, A2, A5 (kode), A6 selesai. Ablasi (A3/A4) dan run decoupled belum dijalankan. Smoke test: preset/total transform OK, `latih_decoupled` 1 epoch OK. | Asisten |
| 2026-11-30 | Tahap 3 dikerjakan: K1 selesai. Angka val TTA dihitung ulang dari checkpoint, dekomposisi per kelas dibuat (96% kenaikan dari 3 citra Yellowish), `src/evaluate.py` dapat `--split val`. | Asisten |
| 2026-11-30 | Tahap 4 (A3/A4) dikerjakan: 5 run ablasi seed 42 + 4 run seed 43/44 untuk `kuat` dan `jit_ringan`. Hasil: `kuat` ≥ baseline di semua seed (+0,0488 rata-rata). `eksperimen_aug.md` dibuat. Run decoupled belum dijalankan. | Asisten |
| 2026-11-30 | A5 decoupled dijalankan: 2 run, hasil negatif (0,7793 / 0,7784, identik dengan tahap 1 per kelas). `eksperimen_decoupled.md` + LAPORAN §8.5 dibuat. | Asisten |
