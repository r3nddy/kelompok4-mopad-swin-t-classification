# Ringkasan Split per Pohon

Total pohon unik: **5104**, seed `42`.

| Split | Dead | Healthy | Mismanaged | Smallish | Yellowish | Total | Rasio imbalance |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 6 | 2925 | 19 | 582 | 40 | 3572 | 487.5 |
| val | 2 | 627 | 4 | 125 | 8 | 766 | 313.5 |
| test | 2 | 627 | 4 | 125 | 8 | 766 | 313.5 |

## Catatan metodologi

- Unit split adalah **pohon unik**, bukan tile. Val resmi MOPAD tidak
  dipakai apa adanya: 99,4% pohonnya juga muncul di train, jadi val dan
  test dibentuk ulang dari gabungan anotasi train + val.
- Satu pohon tidak pernah masuk dua split, sehingga tidak ada citra yang
  sama (atau nyaris sama) di train dan test.
- Pohon tetangga berjarak ~110 px sedangkan crop 224 px, jadi crop dua
  pohon berbeda selalu berbagi sebagian piksel (median ~21% luas crop).
  Ini sifat dataset; menghapusnya berarti membuang sebagian besar data.
- Kelas `Dead` hanya belasan pohon; F1 per kelasnya harus dibaca bersama
  jumlah sampel dan dilaporkan sebagai keterbatasan.