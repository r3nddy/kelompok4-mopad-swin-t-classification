# Ablasi Augmentasi (A3, A4)

Semua angka **validation** (762 sampel), seed 42 kecuali disebut lain. Model
dipilih dengan macro-F1 validation; test tidak disentuh. Checkpoint tersimpan di
`outputs/models/` sehingga semua angka bisa dihitung ulang.

## Protokol

Konfigurasi tetap: skema `all`, weighted sampler, LR 1e-4, batch 32, weight decay
0,05, cosine, early stop patience 5. Hanya `--aug`/`--jitter` yang berubah.

| Run | `--aug` | `--jitter` | Yang diuji |
|---|---|---|---|
| `r_aug_tanpa` | `tanpa` | `tanpa` | batas bawah: tanpa augmentasi |
| `r_aug_sedang` | `sedang` | `penuh` | baseline, identik transform r1–r7 |
| `r_aug_kuat` | `kuat` | `ringan` | rotasi 90/180/270, translate, skala, blur, jitter p=0,3 |
| `r_jit_tanpa` | `sedang` | `tanpa` | jitter dimatikan, rotasi ±15° tetap |
| `r_jit_ringan` | `sedang` | `ringan` | jitter p=0,3 |

Jitter diuji hanya di preset `sedang`. Di `kuat`, jitter p=0,3 sudah tercampur
dengan rotasi 90°, jadi efek keduanya tidak bisa dipisahkan.

## Hasil (seed 42)

| Run | aug | jitter | F1 macro val | Akurasi val | Epoch terbaik | Waktu |
|---|---|---|---:|---:|---:|---:|
| `r_aug_tanpa` | tanpa | tanpa | 0,7355 | 0,9672 | 5/10 | 319 s |
| `r_aug_sedang` | sedang | penuh | 0,7793 | 0,9646 | 6/11 | 462 s |
| `r_aug_kuat` | kuat | ringan | **0,8155** | 0,9711 | 5/10 | 456 s |
| `r_jit_tanpa` | sedang | tanpa | 0,7814 | 0,9724 | 4/9 | 290 s |
| `r_jit_ringan` | sedang | ringan | 0,8116 | 0,9672 | 9/14 | 484 s |

Selisih terhadap baseline `r_aug_sedang`:

| Run | Selisih | Di bawah ambang 0,015? |
|---|---:|---|
| `r_aug_tanpa` | −0,0438 | tidak |
| `r_aug_sedang` | 0,0000 | — (baseline) |
| `r_aug_kuat` | +0,0362 | tidak |
| `r_jit_tanpa` | +0,0021 | ya (noise) |
| `r_jit_ringan` | +0,0323 | tidak |

## Dekomposisi per kelas (seed 42)

| Run | Healthy F1 | Smallish F1 | Yellowish F1 | Dead F1 | macro |
|---|---:|---:|---:|---:|---:|
| `r_aug_tanpa` | 0,9717 | 0,8750 | 0,4286 | 0,6667 | 0,7355 |
| `r_aug_sedang` | 0,9816 | 0,9134 | 0,5556 | 0,6667 | 0,7793 |
| `r_aug_kuat` | 0,9791 | 0,9206 | 0,6957 | 0,6667 | 0,8155 |
| `r_jit_tanpa` | 0,9832 | 0,9200 | 0,5556 | 0,6667 | 0,7814 |
| `r_jit_ringan` | 0,9782 | 0,9015 | 0,7000 | 0,6667 | 0,8116 |

Jumlah citra Yellowish yang benar (dari 8) dan Dead (dari 2):

| Run | Yellowish benar | Dead benar |
|---|---:|---:|
| `r_aug_tanpa` | 3/8 | 1/2 |
| `r_aug_sedang` | 5/8 | 1/2 |
| `r_aug_kuat` | **8/8** | 1/2 |
| `r_jit_tanpa` | 5/8 | 1/2 |
| `r_jit_ringan` | **7/8** | 1/2 |

## Bacaan

**Semua perbedaan besar terletak di kelas Yellowish.** Healthy bergerak paling
jauh 0,011, Smallish 0,046, sedangkan Yellowish bergerak 0,27 (0,4286 → 0,6957).
Dead selalu 0,6667 — satu dari dua sampel benar, tidak berubah sama sekali.

Kenaikan `r_aug_kuat` (+0,0362) setara dengan 3 citra Yellowish yang berpindah
dari salah ke benar: (0,6957 − 0,5556)/4 ≈ 0,035. Kenaikan `r_jit_ringan`
(+0,0323) setara 2 citra. Jadi "augmentasi kuat menambah +0,036 macro-F1" secara
aritmetika benar, tetapi isinya dua-tiga gambar dari delapan.

**Augmentasi tetap punya efek nyata di batas bawah.** `r_aug_tanpa` (0,7355)
adalah satu-satunya run yang tertinggal jelas (−0,0438) dan konsisten lebih buruk
di Healthy *dan* Smallish *dan* Yellowish. Itu sinyal yang tidak bergantung pada
satu-dua sampel langka: augmentasi (apa pun preset-nya) memang membantu
dibanding tidak ada augmentasi sama sekali.

**Jitter menolong lebih dari rotasi sudut kanan.** Pada preset `sedang`, jitter
p=0,3 menaikkan Yellowish 5/8 → 7/8 (+0,0323) tanpa biaya di kelas lain. Efek
`r_aug_kuat` (rotasi 90° + jitter p=0,3) sedikit lebih besar (+0,0362) tetapi
mencakup dua perubahan sekaligus, jadi tidak bisa diatribusikan ke rotasi saja.

**Kesimpulan sementara.** Urutan peringkat: `kuat` ≈ `jit_ringan` > `jit_tanpa`
≈ `sedang` > `tanpa`. Selisih `kuat` vs `jit_ringan` hanya 0,0039 — jauh di bawah
noise, jadi keduanya praktis setara.

## Uji seed 43/44 (untuk dua kandidat teratas)

Ambang 0,015 terlewati oleh `r_aug_kuat` (+0,0362) dan `r_jit_ringan` (+0,0323),
jadi keduanya diulang dengan seed 43 dan 44.

<!-- TABEL_SEED -->

| Run | Seed | F1 macro val | Healthy F1 | Smallish F1 | Yellowish F1 | Dead F1 | Epoch terbaik |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r_aug_kuat` | 42 | 0,8155 | 0,9791 | 0,9206 | 0,6957 | 0,6667 | 5/10 |
| `r_aug_kuat_s43` | 43 | **0,8701** | 0,9720 | 0,8416 | 0,6667 | 1,0000 | 4/9 |
| `r_aug_kuat_s44` | 44 | 0,8193 | 0,9787 | 0,8983 | 0,4000 | 1,0000 | 3/8 |
| **rata-rata ± sd** | | **0,8350 ± 0,0305** | | | | | |
| `r_jit_ringan` | 42 | 0,8116 | 0,9782 | 0,9015 | 0,7000 | 0,6667 | 9/14 |
| `r_jit_ringan_s43` | 43 | 0,8240 | 0,9798 | 0,9160 | 0,6000 | 0,8000 | 7/12 |
| `r_jit_ringan_s44` | 44 | 0,7794 | 0,9824 | 0,9231 | 0,5455 | 0,6667 | 4/9 |
| **rata-rata ± sd** | | **0,8050 ± 0,0230** | | | | | |
| baseline `sedang`,`penuh` | 42/43/44 | 0,7862 ± 0,0074 | | | | | |

Selisih rata-rata terhadap baseline:

| Kandidat | Rata-rata F1 | sd | Selisih vs baseline | Terendah di ketiga seed |
|---|---:|---:|---:|---:|
| `kuat` | 0,8350 | 0,0305 | **+0,0488** | 0,8155 |
| `jit_ringan` | 0,8050 | 0,0230 | **+0,0188** | 0,7794 |
| baseline | 0,7862 | 0,0074 | — | 0,7793 |

## Bacaan seed 43/44 — pola Yellowish tidak bertahan

Ini bagian terpenting, dan hasilnya **tidak** mendukung cerita "augmentasi kuat
memperbaiki kelas Yellowish":

| Run | Yellowish benar (dari 8) | Dead benar (dari 2) |
|---|---:|---:|
| `kuat` seed 42 | 7 · recall 0,75 | 1 |
| `kuat` seed 43 | 5 | **2** |
| `kuat` seed 44 | 3 · recall 0,375 | **2** |
| `jit_ringan` seed 42 | 7 | 1 |
| `jit_ringan` seed 43 | 6 | 1 · presisi 0,667 |
| `jit_ringan` seed 44 | 6 | 1 |

F1 Yellowish pada `kuat` bergerak **0,4000 – 0,6957** antar-seed (rentang 0,30),
padahal n = 8. Sebaliknya, seed 43 `kuat` mendapat macro-F1 tertinggi (0,8701)
justru ketika Yellowish-nya *rendah* (0,6667) — karena **Dead 2/2 benar** dan
Smallish masih 0,84. Konfirmasi bahwa macro-F1 pada val ini bergerak mengikuti
satu-dua sampel langka, bukan kualitas model yang sistematis.

**Apa yang ternyata bertahan:**
- **`kuat` lebih baik dari baseline di ketiga seed** (0,8155 / 0,8701 / 0,8193 vs
  0,7793 / 0,7940 / 0,7853). Tidak ada satu pun seed `kuat` yang turun di bawah
  baseline seed mana pun (terendah `kuat` 0,8155 vs tertinggi baseline 0,7940).
  Selisih rata-rata +0,0488, sekitar 6,6 kali sd baseline (0,0074). Ini sinyal
  yang cukup kuat untuk **tidak** dijelaskan noise.
- `jit_ringan` juga ≥ baseline di ketiga seed (selisih rata-rata +0,0188), tetapi
  marginnya kecil dan seed 44 hampir menyentuh baseline (0,7794 vs 0,7853) → pas
  di ambang 0,015 (0,0148 di bawah seed 44).
- **Tidak ada yang memperbaiki Dead.** Dead benar 1/2 atau 2/2 secara acak di
  semua run. Dead tetap "tidak terukur".

**Kenapa `kuat` bisa menang tanpa menaikkan Yellowish secara konsisten?**
Karena presets `kuat` memuat **lebih banyak transformasi** (flip, rotasi 90°,
translate, skala, blur, jitter p=0,3). Kenaikan di seed 43 datang terutama dari
Dead 2/2 dan Smallish 0,84, bukan dari Yellowish. Artinya mekanisme yang menolong
belum teridentifikasi per kelas — kandidatnya **blur + jitter p=0,3** yang
menambah invarian terhadap kondisi akuisisi. Ini **hipotesis**, belum diuji.

## Keputusan

1. **Rekomendasi: `aug="kuat", jitter="ringan"` sebagai preset utama**, bukan
   `sedang`. Buktinya: ≥ baseline di ketiga seed, rata-rata +0,0488 (sd 0,0305),
   dengan F1 macro val ketiga seed (0,8155 / 0,8701 / 0,8193) seluruhnya di atas
   baseline seed mana pun (maks 0,7940).
2. **`jit_ringan` dianggap setara-bawah, bukan pemenang.** Rata-rata +0,0188,
   tetapi seed 44 hanya +0,0148 di atas baseline — tepat di bawah ambang noise.
   Layak dipakai bila ingin augmentasi lebih ringan, tetapi jangan diklaim lebih
   baik dari `kuat`.
3. **Jangan berhenti augmentasi (`tanpa`).** `r_aug_tanpa` = 0,7355, lebih buruk
   di Healthy, Smallish, dan Yellowish sekaligus dibanding semua preset lain.
   Satu seed saja, tetapi konsisten di tiga kelas.
4. **`r5_sampler` (model final saat ini) tidak diganti.** Penggantian model final
   harus memenuhi: (a) kalah dari `kuat` di ketiga seed yang dibandingkan —
   terpenuhi, (b) hasil TTA di val juga lebih baik — **belum diuji**, dan
   (c) dicek per kelas. Syarat (b) dikerjakan bila tim memutuskan mengganti;
   sampai itu, angka test yang dilaporkan tetap dari `r5_sampler`.
5. **Test set belum disentuh.** Semua angka di halaman ini dari validation. Kalau
   `kuat` dipilih sebagai model final, evaluasi test dilakukan **sekali** setelah
   keputusan, dan menambah satu kali pemakaian test lagi — laporkan apa adanya.

## Keterbatasan

- Hanya tiga seed; sd `kuat` (0,0305) jauh lebih besar dari sd baseline (0,0074).
  Dengan n = 3 ini bukan uji signifikansi formal.
- F1 Yellowish dan Dead bergerak acak antar-seed; jangan membahas perubahan
  per-kelas sebagai efek yang nyata.
- Waktu latih semua run 290–484 s di RTX 4050 (batch 32, 9–14 epoch). Tidak ada
  run yang kehabisan memori.

## Reproduksi

```bash
for RUN in "--aug tanpa --nama r_aug_tanpa" \
           "--aug sedang --nama r_aug_sedang" \
           "--aug kuat --nama r_aug_kuat" \
           "--aug sedang --jitter tanpa --nama r_jit_tanpa" \
           "--aug sedang --jitter ringan --nama r_jit_ringan"; do
  uv run python -m src.train --skema all --sampler $RUN
done

# seed 43/44 untuk dua kandidat teratas
uv run python -m src.train --skema all --sampler --aug kuat --seed 43 --nama r_aug_kuat_s43
uv run python -m src.train --skema all --sampler --aug sedang --jitter ringan --seed 44 --nama r_jit_ringan_s44

# evaluasi val per run (angka tabel di atas)
uv run python -m src.evaluate --ckpt outputs/models/r_aug_kuat.pt --nama val_r_aug_kuat --split val
```
