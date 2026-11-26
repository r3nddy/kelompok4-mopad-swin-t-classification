"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  ambilHealth,
  ambilModels,
  gantiModel,
  prediksi,
  type Health,
  type ModelInfo,
  type Prediksi,
} from "@/lib/api";
import CropBox from "./crop-box";
import { kotakAwal, potongGambar, type Kotak } from "@/lib/crop";

const WARNA_KELAS: Record<string, string> = {
  Healthy: "bg-emerald-600",
  Smallish: "bg-amber-500",
  Yellowish: "bg-yellow-400",
  Dead: "bg-red-600",
};

const LABEL_KELAS: Record<string, string> = {
  Healthy: "Sehat",
  Smallish: "Tajuk kecil",
  Yellowish: "Daun menguning",
  Dead: "Mati",
};

function persen(n: number) {
  return `${(n * 100).toFixed(1)}%`;
}

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [galatServer, setGalatServer] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [pratinjau, setPratinjau] = useState<string | null>(null);
  const [ukuran, setUkuran] = useState<{ lebar: number; tinggi: number } | null>(null);
  const [kotak, setKotak] = useState<Kotak | null>(null);
  const [hasil, setHasil] = useState<Prediksi | null>(null);
  const [memuat, setMemuat] = useState(false);
  const [galat, setGalat] = useState<string | null>(null);
  const [seret, setSeret] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  // URL objek gambar aktif; dilepas saat gambar diganti atau halaman ditutup.
  const urlAktif = useRef<string | null>(null);

  const segarkan = useCallback(async () => {
    try {
      const [h, m] = await Promise.all([ambilHealth(), ambilModels()]);
      setHealth(h);
      setModels(m);
      setGalatServer(null);
    } catch (e) {
      setGalatServer(e instanceof Error ? e.message : "Tidak bisa menghubungi API");
    }
  }, []);

  useEffect(() => {
    // segarkan menunggu fetch sebelum setState, jadi tidak ada render berantai;
    // aturan ini hanya melihat pemanggilan fungsi yang berisi setState.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void segarkan();
  }, [segarkan]);

  useEffect(
    () => () => {
      if (urlAktif.current) URL.revokeObjectURL(urlAktif.current);
    },
    [],
  );

  async function pilihFile(f: File | null) {
    setGalat(null);
    setHasil(null);
    if (f && !f.type.startsWith("image/")) {
      setGalat("File harus berupa gambar (JPG atau PNG).");
      return;
    }
    if (f && f.size > 10 * 1024 * 1024) {
      setGalat("Ukuran gambar melebihi 10 MB.");
      return;
    }

    if (urlAktif.current) URL.revokeObjectURL(urlAktif.current);
    urlAktif.current = null;
    setFile(f);
    setPratinjau(null);
    setUkuran(null);
    setKotak(null);
    if (!f) return;

    const url = URL.createObjectURL(f);
    urlAktif.current = url;
    setPratinjau(url);
    try {
      // Ukuran asli dibutuhkan agar kotak potong memakai piksel citra, bukan layar.
      const bitmap = await createImageBitmap(f);
      setUkuran({ lebar: bitmap.width, tinggi: bitmap.height });
      setKotak(kotakAwal(bitmap.width, bitmap.height));
      bitmap.close();
    } catch {
      setGalat("Gagal membaca gambar. Coba file JPG atau PNG lain.");
    }
  }

  async function jalankanPrediksi() {
    if (!file || !kotak) return;
    setMemuat(true);
    setGalat(null);
    try {
      // Model dilatih pada crop 224x224 satu pohon; potong di sini agar
      // tile penuh tidak dikirim dan diprediksi Healthy.
      setHasil(await prediksi(await potongGambar(file, kotak)));
    } catch (e) {
      setGalat(e instanceof Error ? e.message : "Prediksi gagal");
    } finally {
      setMemuat(false);
    }
  }

  async function pilihModel(nama: string) {
    setMemuat(true);
    setGalat(null);
    setHasil(null);
    try {
      setHealth(await gantiModel(nama));
      await segarkan();
    } catch (e) {
      setGalat(e instanceof Error ? e.message : "Gagal mengganti model");
    } finally {
      setMemuat(false);
    }
  }

  return (
    <main className="mx-auto w-full max-w-5xl px-4 py-10 sm:px-6 lg:px-8">
      <header className="mb-8">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
          Klasifikasi Kesehatan Pohon Sawit
        </h1>
        <p className="mt-2 max-w-2xl text-sm text-zinc-600 dark:text-zinc-400">
          Unggah citra UAV, lalu tandai satu pohon pada kotak potong. Model Swin
          Transformer Tiny (pra-latih ImageNet) memberi empat kelas kondisi:
          Sehat, Tajuk kecil, Daun menguning, dan Mati.
        </p>
      </header>

      {galatServer && (
        <div
          role="alert"
          className="mb-6 rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200"
        >
          <p className="font-medium">API belum tersedia</p>
          <p className="mt-1">{galatServer}</p>
          <p className="mt-2 font-mono text-xs">
            uv run uvicorn backend.main:app --reload --port 8000
          </p>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Panel unggah */}
        <section className="rounded-xl border border-zinc-200 p-5 dark:border-zinc-800">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-zinc-500">
            1. Pilih citra
          </h2>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setSeret(true);
            }}
            onDragLeave={() => setSeret(false)}
            onDrop={(e) => {
              e.preventDefault();
              setSeret(false);
              pilihFile(e.dataTransfer.files?.[0] ?? null);
            }}
            className={`flex min-h-52 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-8 text-center transition ${
              seret
                ? "border-emerald-500 bg-emerald-50 dark:bg-emerald-950/30"
                : "border-zinc-300 dark:border-zinc-700"
            }`}
            onClick={() => inputRef.current?.click()}
          >
            {pratinjau && ukuran && kotak ? (
              <div className="w-full" onClick={(e) => e.stopPropagation()}>
                <CropBox
                  src={pratinjau}
                  lebar={ukuran.lebar}
                  tinggi={ukuran.tinggi}
                  kotak={kotak}
                  onUbah={setKotak}
                />
                <p className="mt-2 text-xs text-zinc-500">
                  Seret untuk memilih satu pohon, klik dua kali untuk mengatur ulang.
                </p>
              </div>
            ) : pratinjau ? (
              <p className="text-sm text-zinc-500">Membaca gambar…</p>
            ) : (
              <>
                <p className="text-sm text-zinc-600 dark:text-zinc-400">
                  Tarik gambar ke sini, atau klik untuk memilih
                </p>
                <p className="mt-1 text-xs text-zinc-500">
                  JPG atau PNG, maks. 10 MB — satu pohon, atau tile penuh
                </p>
              </>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                void pilihFile(e.target.files?.[0] ?? null);
                e.target.value = ""; // agar file yang sama bisa dipilih lagi
              }}
            />
          </div>

          <button
            type="button"
            onClick={jalankanPrediksi}
            disabled={!file || !kotak || memuat || !health?.checkpoint_aktif}
            className="mt-4 w-full rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-zinc-300 dark:disabled:bg-zinc-700"
          >
            {memuat ? "Memproses…" : "Klasifikasikan"}
          </button>

          {galat && (
            <p role="alert" className="mt-3 text-sm text-red-600 dark:text-red-400">
              {galat}
            </p>
          )}
        </section>

        {/* Panel hasil */}
        <section className="rounded-xl border border-zinc-200 p-5 dark:border-zinc-800">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-zinc-500">
            2. Hasil
          </h2>

          {!hasil ? (
            <p className="text-sm text-zinc-500">
              Hasil klasifikasi akan muncul di sini setelah citra diproses.
            </p>
          ) : (
            <div>
              <div className="mb-5">
                <p className="text-xs uppercase tracking-wide text-zinc-500">Prediksi</p>
                <p className="mt-1 text-2xl font-semibold">
                  {LABEL_KELAS[hasil.kelas] ?? hasil.kelas}{" "}
                  <span className="text-base font-normal text-zinc-500">
                    ({persen(hasil.probabilitas)})
                  </span>
                </p>
              </div>

              <ul className="space-y-2.5">
                {hasil.semua_kelas.map((k) => (
                  <li key={k.kelas}>
                    <div className="mb-1 flex justify-between text-sm">
                      <span>{LABEL_KELAS[k.kelas] ?? k.kelas}</span>
                      <span className="tabular-nums text-zinc-500">
                        {persen(k.probabilitas)}
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                      <div
                        className={`h-full rounded-full ${WARNA_KELAS[k.kelas] ?? "bg-zinc-400"}`}
                        style={{ width: `${Math.max(k.probabilitas * 100, 0.5)}%` }}
                      />
                    </div>
                  </li>
                ))}
              </ul>

              {hasil.peringatan && (
                <p className="mt-5 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
                  {hasil.peringatan}
                </p>
              )}

              <p className="mt-4 font-mono text-xs text-zinc-500">
                checkpoint: {hasil.checkpoint}
              </p>
            </div>
          )}
        </section>
      </div>

      {/* Pemilihan model */}
      <section className="mt-6 rounded-xl border border-zinc-200 p-5 dark:border-zinc-800">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
            3. Checkpoint model
          </h2>
          {health && (
            <p className="text-xs text-zinc-500">
              perangkat <span className="font-mono">{health.perangkat}</span> ·{" "}
              {health.jumlah_kelas} kelas
            </p>
          )}
        </div>

        {models.length === 0 ? (
          <p className="text-sm text-zinc-500">
            Belum ada checkpoint. Latih model dengan{" "}
            <code className="font-mono text-xs">uv run python -m src.train</code>.
          </p>
        ) : (
          <div className="flex flex-wrap gap-2">
            {models.map((m) => (
              <button
                key={m.nama}
                type="button"
                onClick={() => pilihModel(m.nama)}
                disabled={memuat || m.aktif}
                className={`rounded-lg border px-3 py-2 text-left text-xs transition ${
                  m.aktif
                    ? "border-emerald-500 bg-emerald-50 font-medium dark:bg-emerald-950/40"
                    : "border-zinc-300 hover:border-zinc-400 dark:border-zinc-700"
                } disabled:cursor-default`}
              >
                <span className="block font-mono">{m.nama}</span>
                <span className="text-zinc-500">{m.ukuran_mb} MB</span>
              </button>
            ))}
          </div>
        )}
      </section>

      <footer className="mt-8 text-xs leading-relaxed text-zinc-500">
        <p>
          Model dilatih pada crop 224×224 dari tiga ortomosaik MOPAD. Kelas
          Daun menguning dan Mati memiliki sangat sedikit sampel uji, sehingga
          hasilnya tidak stabil. Gunakan sebagai indikasi, bukan diagnosis.
        </p>
      </footer>
    </main>
  );
}
