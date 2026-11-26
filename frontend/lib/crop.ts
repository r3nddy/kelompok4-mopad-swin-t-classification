/** Memotong satu pohon dari gambar yang diunggah, di browser. */

/** Kotak potong persegi dalam piksel citra asli. */
export type Kotak = { x: number; y: number; sisi: number };

/**
 * Ukuran kotak relatif sisi terpendek citra. Bounding box pohon di MOPAD
 * berukuran sekitar 100 px pada tile 1024 px, jadi 13% sudah mencakup satu
 * tajuk beserta sedikit konteks — sama seperti data latih.
 */
export const SISI_RELATIF = 0.13;

/** Batas slider ukuran kotak, relatif sisi terpendek citra. */
export const SISI_MIN = 0.05;
export const SISI_MAKS = 0.6;

/**
 * Kotak awal di tengah citra. Citra kecil (≤ 320 px) kemungkinan sudah berupa
 * satu crop pohon, jadi kotak memakai hampir seluruh citra.
 */
export function kotakAwal(lebar: number, tinggi: number): Kotak {
  const pendek = Math.min(lebar, tinggi);
  const sisi = Math.max(1, Math.round(pendek <= 320 ? pendek * 0.9 : pendek * SISI_RELATIF));
  return {
    x: Math.round((lebar - sisi) / 2),
    y: Math.round((tinggi - sisi) / 2),
    sisi,
  };
}

/** Menggeser kotak sejauh (dx, dy) piksel, lalu menjepitnya di dalam citra. */
export function geserKotak(lebar: number, tinggi: number, kotak: Kotak, dx: number, dy: number): Kotak {
  return {
    ...kotak,
    x: Math.round(Math.min(Math.max(kotak.x + dx, 0), lebar - kotak.sisi)),
    y: Math.round(Math.min(Math.max(kotak.y + dy, 0), tinggi - kotak.sisi)),
  };
}

/** Batas slider ukuran kotak dalam piksel citra. */
export function batasSisi(lebar: number, tinggi: number): { min: number; maks: number } {
  const pendek = Math.min(lebar, tinggi);
  return { min: Math.max(1, Math.round(pendek * SISI_MIN)), maks: Math.max(1, Math.round(pendek * SISI_MAKS)) };
}

/** Mengubah ukuran kotak dari titik tengahnya, lalu menjepitnya di dalam citra. */
export function ubahUkuranKotak(
  lebar: number,
  tinggi: number,
  kotak: Kotak,
  sisiBaru: number,
): Kotak {
  const { min, maks } = batasSisi(lebar, tinggi);
  const sisi = Math.round(Math.min(Math.max(sisiBaru, min), maks));
  const cx = kotak.x + kotak.sisi / 2;
  const cy = kotak.y + kotak.sisi / 2;
  return {
    sisi,
    x: Math.round(Math.min(Math.max(cx - sisi / 2, 0), lebar - sisi)),
    y: Math.round(Math.min(Math.max(cy - sisi / 2, 0), tinggi - sisi)),
  };
}

/** Memotong `file` sesuai `kotak`, hasil JPEG 224x224 siap kirim ke API. */
export async function potongGambar(file: File, kotak: Kotak): Promise<File> {
  const bitmap = await createImageBitmap(file);
  const kanvas = document.createElement("canvas");
  kanvas.width = 224;
  kanvas.height = 224;
  const ctx = kanvas.getContext("2d");
  if (!ctx) throw new Error("Kanvas tidak tersedia di peramban ini.");
  ctx.drawImage(bitmap, kotak.x, kotak.y, kotak.sisi, kotak.sisi, 0, 0, 224, 224);
  bitmap.close();

  const blob = await new Promise<Blob | null>((selesai) =>
    kanvas.toBlob(selesai, "image/jpeg", 0.95),
  );
  if (!blob) throw new Error("Gagal memotong gambar.");
  return new File([blob], "crop.jpg", { type: "image/jpeg" });
}
