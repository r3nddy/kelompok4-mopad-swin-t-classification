/** Memotong satu pohon dari gambar yang diunggah, di browser. */

/** Kotak potong persegi dalam piksel citra asli. */
export type Kotak = { x: number; y: number; sisi: number };

/** Kotak awal: persegi di tengah, 60% sisi terpendek. */
export function kotakAwal(lebar: number, tinggi: number): Kotak {
  const sisi = Math.max(1, Math.round(Math.min(lebar, tinggi) * 0.6));
  return {
    x: Math.round((lebar - sisi) / 2),
    y: Math.round((tinggi - sisi) / 2),
    sisi,
  };
}

/**
 * Kotak persegi dari dua titik seret (piksel citra asli).
 * Sisi mengikuti jarak terbesar, jadi hasil potong selalu persegi seperti
 * data latih. Kotak dijepit agar tetap di dalam gambar.
 */
export function kotakDariSeret(
  lebar: number,
  tinggi: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): Kotak {
  const maks = Math.min(lebar, tinggi);
  const dx = bx - ax;
  const dy = by - ay;
  const sisi = Math.min(Math.max(Math.abs(dx), Math.abs(dy), 8), maks);
  const x = Math.min(Math.max(dx >= 0 ? ax : ax - sisi, 0), lebar - sisi);
  const y = Math.min(Math.max(dy >= 0 ? ay : ay - sisi, 0), tinggi - sisi);
  return { x: Math.round(x), y: Math.round(y), sisi: Math.round(sisi) };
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
