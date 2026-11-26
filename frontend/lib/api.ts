/** Klien tipis untuk API backend FastAPI. */

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export type KelasProbabilitas = {
  kelas: string;
  probabilitas: number;
};

export type Prediksi = {
  kelas: string;
  probabilitas: number;
  semua_kelas: KelasProbabilitas[];
  checkpoint: string;
  peringatan: string | null;
};

export type Health = {
  status: string;
  checkpoint_aktif: string | null;
  perangkat: string;
  jumlah_kelas: number;
  kelas: string[];
};

export type ModelInfo = {
  nama: string;
  aktif: boolean;
  ukuran_mb: number;
};

/** Pesan galat dari FastAPI: {detail: string} atau {detail: [...]}. */
async function pesanGalat(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    return `Permintaan gagal (${res.status})`;
  } catch {
    return `Permintaan gagal (${res.status})`;
  }
}

export async function ambilHealth(): Promise<Health> {
  const res = await fetch(`${BASE}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await pesanGalat(res));
  return res.json();
}

export async function ambilModels(): Promise<ModelInfo[]> {
  const res = await fetch(`${BASE}/api/models`, { cache: "no-store" });
  if (!res.ok) throw new Error(await pesanGalat(res));
  return res.json();
}

export async function gantiModel(nama: string): Promise<Health> {
  const res = await fetch(`${BASE}/api/models/aktif`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nama }),
  });
  if (!res.ok) throw new Error(await pesanGalat(res));
  return res.json();
}

export async function prediksi(file: File): Promise<Prediksi> {
  const form = new FormData();
  form.append("gambar", file);

  const res = await fetch(`${BASE}/api/predict`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await pesanGalat(res));
  return res.json();
}
