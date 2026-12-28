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
import Bukit from "./bukit";
import CropBox from "./crop-box";
import {
  batasSisi,
  kotakAwal,
  potongGambar,
  ubahUkuranKotak,
  type Kotak,
} from "@/lib/crop";

/** Warna tanda kelas; juga dipakai untuk batang probabilitas. */
const WARNA_KELAS: Record<string, string> = {
  Healthy: "var(--color-beri-sehat)",
  Smallish: "var(--color-beri-kecil)",
  Yellowish: "var(--color-beri-kuning)",
  Dead: "var(--color-beri-mati)",
  Mismanaged: "var(--color-beri-terbengkalai)",
};

/** Ciri singkat tiap kelas, dipakai sebagai penjelas di bawah hasil. */
const CIRI_KELAS: Record<string, string> = {
  Healthy: "Tajuk penuh, pelepah hijau gelap, seragam di seluruh pohon.",
  Smallish: "Tajuk lebih kecil dari pohon sekitarnya, pertumbuhan terhambat.",
  Yellowish: "Daun pucat atau menguning, biasanya tanda kekurangan hara.",
  Dead: "Tajuk gundul atau cokelat, pohon tidak lagi tumbuh.",
  Mismanaged: "Pohon kurang terawat, dikelilingi atau tertutup gulma dan rumput lebat.",
};

const LABEL_KELAS: Record<string, string> = {
  Healthy: "Sehat",
  Smallish: "Tajuk kecil",
  Yellowish: "Daun menguning",
  Dead: "Mati",
  Mismanaged: "Kurang terawat",
};

const LANGKAH = ["Pilih citra", "Lihat hasil", "Checkpoint"];

function persen(n: number) {
  return `${(n * 100).toFixed(1)}%`;
}

function label(kelas: string) {
  return LABEL_KELAS[kelas] ?? kelas;
}

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [galatServer, setGalatServer] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [pratinjau, setPratinjau] = useState<string | null>(null);
  const [ukuran, setUkuran] = useState<{
    lebar: number;
    tinggi: number;
  } | null>(null);
  const [kotak, setKotak] = useState<Kotak | null>(null);
  /** Bagian citra yang terlihat di pratinjau; dipakai untuk zoom dan geser citra. */
  const [hasil, setHasil] = useState<Prediksi | null>(null);
  const [memuat, setMemuat] = useState(false);
  const [galat, setGalat] = useState<string | null>(null);
  const [seret, setSeret] = useState(false);
  const [bukaModel, setBukaModel] = useState(false);
  const [lanjutkan, setLanjutkan] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const hasilRef = useRef<HTMLElement>(null);
  // URL objek gambar aktif; dilepas saat gambar diganti atau halaman ditutup.
  const urlAktif = useRef<string | null>(null);

  const segarkan = useCallback(async () => {
    try {
      const [h, m] = await Promise.all([ambilHealth(), ambilModels()]);
      setHealth(h);
      setModels(m);
      setGalatServer(null);
    } catch (e) {
      setGalatServer(
        e instanceof Error ? e.message : "Tidak bisa menghubungi API",
      );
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
    setLanjutkan(null);
    if (f && !f.type.startsWith("image/")) {
      setGalat(
        "File harus berupa gambar JPG atau PNG. Coba format lain atau simpan ulang gambarnya.",
      );
      return;
    }
    if (f && f.size > 10 * 1024 * 1024) {
      setGalat(
        "Gambar lebih dari 10 MB. Kecilkan ke bawah 10 MB, atau potong dulu hanya bagian kebun yang ingin diperiksa.",
      );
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
      setGalat(
        "Gambar ini tidak bisa dibaca peramban. Coba simpan ulang sebagai JPG atau PNG.",
      );
    }
  }

  /** Mengembalikan kotak ke tengah dengan ukuran awal. */
  function tengahkanKotak() {
    if (!ukuran) return;
    setKotak(kotakAwal(ukuran.lebar, ukuran.tinggi));
  }

  async function jalankanPrediksi() {
    if (!file || !kotak) return;
    setMemuat(true);
    setGalat(null);
    try {
      // Model dilatih pada crop 224x224 satu pohon; potong di sini agar
      // tile penuh tidak dikirim dan diprediksi Healthy.
      const p = await prediksi(await potongGambar(file, kotak));
      setHasil(p);
      setLanjutkan(p.probabilitas < 0.6 ? p.kelas : null);
      if (window.matchMedia("(max-width: 1023px)").matches) {
        requestAnimationFrame(() =>
          hasilRef.current?.scrollIntoView({
            behavior: "smooth",
            block: "start",
          }),
        );
      }
    } catch (e) {
      setGalat(e instanceof Error ? e.message : "Prediksi gagal. Coba lagi.");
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

  const siap = Boolean(file && kotak && health?.checkpoint_aktif);
  const kelasUtama = hasil ? label(hasil.kelas) : null;
  const batas = ukuran ? batasSisi(ukuran.lebar, ukuran.tinggi) : null;

  return (
    <main className="relative mx-auto w-full max-w-5xl px-4 pb-14 sm:px-6">
      {/* Kepala halaman */}
      <header className="-mx-4 relative isolate overflow-hidden px-4 pb-44 pt-6 sm:-mx-6 sm:px-6 sm:pb-52">
        {/* Lanskap membentang selebar layar, isi header tetap selebar wadah. */}
        <div
          aria-hidden
          className="absolute inset-0 -z-10"
          style={{
            background:
              "linear-gradient(to bottom, #eef3e4 0%, #e6efda 45%, #dcebd4 100%)",
          }}
        />
        <div aria-hidden className="absolute inset-0 -z-10 overflow-hidden">
          <Bukit />
        </div>
        <div className="mx-auto w-full max-w-5xl">
          <div className="muncul flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <svg
                aria-hidden
                viewBox="0 0 40 40"
                className="h-10 w-10 shrink-0 rounded-full bg-kebun-pelepah p-1.5 text-kebun-kabut"
              >
                <g
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                >
                  <path d="M20 33V21" />
                  <path d="M20 21C12 21 8 16 8 10c7 0 12 4 12 11Z" />
                  <path d="M20 21c8 0 12-5 12-11-7 0-12 4-12 11Z" />
                  <path d="M20 26c-5 0-8-3-8-7 5 0 8 2 8 7Z" />
                  <path d="M20 26c5 0 8-3 8-7-5 0-8 2-8 7Z" />
                </g>
              </svg>
              <p className="font-display text-lg font-semibold text-kebun-pelepah">
                Kebun Sawit
              </p>
            </div>

            <p
              className="flex items-center gap-2 rounded-full bg-kebun-kertas/80 px-3 py-1 text-xs text-kebun-daun"
              aria-live="polite"
            >
              <span
                aria-hidden
                className={`h-2 w-2 rounded-full ${
                  galatServer
                    ? "bg-kebun-kulit"
                    : "bg-kebun-rimbun shadow-[0_0_0_3px_rgba(63,122,78,0.18)]"
                }`}
              />
              {galatServer
                ? "API belum tersambung"
                : health
                  ? "API siap"
                  : "Menghubungi API"}
            </p>
          </div>

          <div className="muncul mt-16 max-w-2xl sm:mt-20">
            <h1 className="font-display text-[2.6rem] font-semibold leading-[1.04] tracking-tight text-balance text-kebun-arang sm:text-6xl">
              Membaca kesehatan pohon sawit, satu tajuk demi satu tajuk.
            </h1>
            <p className="mt-5 max-w-xl text-[1.05rem] leading-relaxed text-kebun-daun">
              Ambil satu citra dari drone, tandai satu pohon, dan biarkan model
              Swin&nbsp;T menyebut kondisinya dalam hitungan detik — dengan
              probabilitas untuk setiap kelas, bukan hanya satu jawaban.
            </p>
          </div>
        </div>
      </header>

      {galatServer && (
        <div
          role="alert"
          className="mb-6 rounded-2xl border border-kebun-kulit/60 bg-kebun-kertas px-5 py-4 text-sm"
        >
          <p className="font-semibold text-kebun-tanah">API belum tersedia</p>
          <p className="mt-1 text-kebun-daun">
            Klasifikasi butuh server backend. Jalankan dari folder proyek:
          </p>
          <code className="mt-2 block rounded-lg bg-kebun-pelepah/10 px-3 py-2 text-[0.8rem] text-kebun-pelepah">
            uv run uvicorn backend.main:app --reload --port 8000
          </code>
        </div>
      )}

      {/* Unggah dan hasil berdampingan; urutan DOM mengikuti langkah 1 lalu 2. */}
      <div className="grid items-start gap-5 lg:grid-cols-[1.25fr_1fr] lg:gap-6">
        <section
          aria-labelledby="judul-unggah"
          className="muncul-lambat rounded-[1.75rem] bg-kebun-kertas p-5 shadow-[0_1px_0_rgba(44,89,57,0.12),0_18px_40px_-28px_rgba(44,89,57,0.45)] sm:p-6"
        >
          <div className="flex items-baseline justify-between gap-3">
            <h2
              id="judul-unggah"
              className="font-display text-xl font-semibold text-kebun-pelepah"
            >
              {LANGKAH[0]}
            </h2>
            {file && (
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="text-sm font-medium text-kebun-rimbun underline-offset-4 hover:underline"
              >
                Ganti citra
              </button>
            )}
          </div>
          <p className="mt-1 text-sm text-kebun-daun">
            Citra UAV bisa berisi satu pohon atau tile penuh. Kotak potong
            memastikan model hanya melihat satu tajuk.
          </p>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setSeret(true);
            }}
            onDragLeave={() => setSeret(false)}
            onDrop={(e) => {
              e.preventDefault();
              setSeret(false);
              void pilihFile(e.dataTransfer.files?.[0] ?? null);
            }}
            onClick={() => {
              // Saat citra sudah ada, area ini dipakai untuk menggeser kotak,
              // jadi jangan buka dialog file. Tombol "Ganti citra" di atas.
              if (!pratinjau) inputRef.current?.click();
            }}
            onKeyDown={(e) => {
              if (!pratinjau && (e.key === "Enter" || e.key === " ")) {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            role={pratinjau ? undefined : "button"}
            tabIndex={pratinjau ? undefined : 0}
            aria-label={pratinjau ? undefined : "Pilih citra dari perangkat"}
            className={`area-unggah relative mt-4 flex min-h-60 flex-col items-center justify-center overflow-hidden rounded-2xl transition-colors ${
              pratinjau
                ? "bg-kebun-arang"
                : seret
                  ? "cursor-pointer bg-kebun-tunas/70 outline-2 -outline-offset-2 outline-dashed outline-kebun-rimbun"
                  : "cursor-pointer bg-kebun-kabut outline-2 -outline-offset-2 outline-dashed outline-kebun-tunas hover:bg-kebun-tunas/25"
            } ${pratinjau ? "" : "px-5 py-12 text-center"}`}
          >
            {pratinjau && ukuran && kotak ? (
              <div className="flex w-full flex-col bg-kebun-arang">
                <div className="flex justify-center">
                  <CropBox
                    src={pratinjau}
                    lebar={ukuran.lebar}
                    tinggi={ukuran.tinggi}
                    kotak={kotak}
                    onUbah={setKotak}
                    alt={
                      hasil
                        ? `Daerah potong pada citra; hasil model: ${kelasUtama}`
                        : "Pratinjau citra yang dipilih dengan kotak potong di tengah"
                    }
                  />
                </div>
                <div className="px-4 pt-3">
                  <label
                    htmlFor="ukuran-kotak"
                    className="flex items-baseline justify-between gap-3 text-xs text-kebun-kabut/85"
                  >
                    <span>Ukuran kotak</span>
                    <span className="tabular-nums">
                      {Math.round(kotak.sisi)} px
                    </span>
                  </label>
                  <input
                    id="ukuran-kotak"
                    type="range"
                    min={batas!.min}
                    max={batas!.maks}
                    step={1}
                    value={kotak.sisi}
                    onChange={(e) =>
                      setKotak(
                        ubahUkuranKotak(
                          ukuran.lebar,
                          ukuran.tinggi,
                          kotak,
                          Number(e.target.value),
                        ),
                      )
                    }
                    className="mt-1 w-full accent-kebun-tunas"
                  />
                </div>
                <div className="flex items-center justify-between gap-3 px-4 py-3 text-xs text-kebun-kabut/85">
                  <p>Seret kotak untuk memindahkan pohon yang diperiksa.</p>
                  <button
                    type="button"
                    onClick={tengahkanKotak}
                    className="shrink-0 rounded-full bg-kebun-kertas/15 px-3 py-1 font-medium text-kebun-kertas transition-colors hover:bg-kebun-kertas/25"
                  >
                    Ke tengah
                  </button>
                </div>
              </div>
            ) : pratinjau ? (
              <p className="text-sm text-kebun-daun">Membaca gambar…</p>
            ) : (
              <>
                <svg
                  aria-hidden
                  viewBox="0 0 48 48"
                  className={`h-11 w-11 text-kebun-rimbun transition-transform ${seret ? "-translate-y-1" : ""}`}
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M24 32V12M17 18l7-6 7 6" />
                  <path d="M9 29v6a4 4 0 0 0 4 4h22a4 4 0 0 0 4-4v-6" />
                </svg>
                <p className="mt-3 font-display text-lg font-semibold text-kebun-pelepah">
                  {seret
                    ? "Lepaskan untuk memuat gambar"
                    : "Tarik gambar ke sini"}
                </p>
                <p className="mt-1 text-sm text-kebun-daun">
                  atau klik untuk memilih dari perangkat
                </p>
                <p className="mt-3 text-xs text-kebun-daun/80">
                  JPG atau PNG · maks. 10 MB
                </p>
              </>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              className="sr-only"
              onChange={(e) => {
                void pilihFile(e.target.files?.[0] ?? null);
                e.target.value = ""; // agar file yang sama bisa dipilih lagi
              }}
            />
          </div>

          <button
            type="button"
            onClick={jalankanPrediksi}
            disabled={!siap || memuat}
            className="group mt-4 flex w-full items-center justify-center gap-2 rounded-full bg-kebun-pelepah px-6 py-3.5 font-medium text-kebun-kertas transition-colors hover:bg-kebun-rimbun disabled:cursor-not-allowed disabled:bg-kebun-tunas disabled:text-kebun-daun"
          >
            <span>{memuat ? "Membaca tajuk…" : "Klasifikasikan pohon"}</span>
            {!memuat && (
              <svg
                aria-hidden
                viewBox="0 0 20 20"
                className="h-4 w-4 transition-transform group-hover:translate-x-0.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M4 10h11M11 5l5 5-5 5" />
              </svg>
            )}
          </button>

          {!health?.checkpoint_aktif && !galatServer && health && (
            <p className="mt-3 text-sm text-kebun-tanah">
              Belum ada checkpoint aktif. Pilih salah satu di bagian bawah.
            </p>
          )}

          {galat && (
            <p
              role="alert"
              className="mt-3 text-sm font-medium text-kebun-mati"
            >
              {galat}
            </p>
          )}
        </section>

        <section
          ref={hasilRef}
          aria-labelledby="judul-hasil"
          aria-live="polite"
          className="rounded-[1.75rem] bg-kebun-kertas p-5 shadow-[0_1px_0_rgba(44,89,57,0.12),0_18px_40px_-28px_rgba(44,89,57,0.45)] sm:p-6 lg:sticky lg:top-6"
        >
          <div className="flex items-baseline justify-between gap-3">
            <h2
              id="judul-hasil"
              className="font-display text-xl font-semibold text-kebun-pelepah"
            >
              {LANGKAH[1]}
            </h2>
            {hasil && (
              <button
                type="button"
                onClick={jalankanPrediksi}
                disabled={memuat}
                className="text-sm font-medium text-kebun-rimbun underline-offset-4 hover:underline disabled:opacity-50"
              >
                Ulangi
              </button>
            )}
          </div>

          {!hasil ? (
            <div className="mt-1">
              <p className="text-sm text-kebun-daun">
                Hasil muncul di sini setelah citra diklasifikasikan.
              </p>
              <ul className="mt-5 space-y-3 border-t border-kebun-tunas pt-5">
                {(
                  [
                    "Healthy",
                    "Smallish",
                    "Yellowish",
                    "Dead",
                    "Mismanaged",
                  ] as const
                ).map(
                  (k) => (
                    <li key={k} className="flex items-start gap-3">
                      <span
                        aria-hidden
                        className="mt-2 h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: WARNA_KELAS[k] }}
                      />
                      <div>
                        <p className="text-sm font-medium text-kebun-arang">
                          {LABEL_KELAS[k]}
                        </p>
                        <p className="text-[0.8rem] leading-snug text-kebun-daun">
                          {CIRI_KELAS[k]}
                        </p>
                      </div>
                    </li>
                  ),
                )}
              </ul>
            </div>
          ) : (
            <div
              key={`${hasil.checkpoint}-${hasil.kelas}-${hasil.probabilitas}`}
              className="hasil-muncul mt-2"
            >
              <div className="flex items-start gap-3">
                <span
                  aria-hidden
                  className="mt-3 h-3 w-3 shrink-0 rounded-full"
                  style={{
                    backgroundColor:
                      WARNA_KELAS[hasil.kelas] ??
                      "var(--color-kebun-daun-muda)",
                  }}
                />
                <div>
                  <p className="font-display text-[2.1rem] font-semibold leading-tight text-kebun-pelepah">
                    {kelasUtama}
                  </p>
                  <p className="text-sm text-kebun-daun">
                    keyakinan {persen(hasil.probabilitas)}
                  </p>
                </div>
              </div>
              <p className="mt-2 text-sm text-kebun-daun">
                {CIRI_KELAS[hasil.kelas] ??
                  "Kondisi ditentukan dari tajuk pohon."}
              </p>

              <ul className="mt-6 space-y-3">
                {hasil.semua_kelas.map((k) => (
                  <li key={k.kelas}>
                    <div className="mb-1 flex items-baseline justify-between gap-3 text-sm">
                      <span
                        className={
                          k.kelas === hasil.kelas
                            ? "font-semibold text-kebun-arang"
                            : "text-kebun-daun"
                        }
                      >
                        {label(k.kelas)}
                      </span>
                      <span className="tabular-nums text-kebun-daun">
                        {persen(k.probabilitas)}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-kebun-kabut">
                      <div
                        className="bilah h-full rounded-full"
                        style={{
                          width: `${Math.max(k.probabilitas * 100, 0.8)}%`,
                          backgroundColor:
                            WARNA_KELAS[k.kelas] ??
                            "var(--color-kebun-daun-muda)",
                        }}
                      />
                    </div>
                  </li>
                ))}
              </ul>

              {lanjutkan && (
                <p className="mt-5 rounded-xl bg-kebun-kabut px-4 py-3 text-sm text-kebun-arang">
                  Model masih belum yakin antara {lanjutkan} dan kelas lain.
                  Bandingkan dengan tajuk lain di blok yang sama sebelum
                  mengambil keputusan.
                </p>
              )}

              {hasil.peringatan && (
                <p className="mt-4 rounded-xl border border-kebun-kuning/40 bg-kebun-kertas px-4 py-3 text-xs leading-relaxed text-kebun-tanah">
                  {hasil.peringatan}
                </p>
              )}

              <p className="mt-4 break-all text-[0.75rem] text-kebun-daun/80">
                Model aktif: {hasil.checkpoint}
              </p>
            </div>
          )}
        </section>
      </div>

      {/* Pemilihan checkpoint */}
      <section
        aria-labelledby="judul-model"
        className="mt-5 rounded-[1.75rem] bg-kebun-kertas p-5 shadow-[0_1px_0_rgba(44,89,57,0.08)] sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2
              id="judul-model"
              className="font-display text-xl font-semibold text-kebun-pelepah"
            >
              {LANGKAH[2]}
            </h2>
            <p className="mt-0.5 text-sm text-kebun-daun">
              {health
                ? `Berjalan di ${health.perangkat} dengan ${health.jumlah_kelas} kelas.`
                : "Membaca daftar checkpoint dari API."}
            </p>
          </div>
          {models.length > 1 && (
            <button
              type="button"
              onClick={() => setBukaModel((b) => !b)}
              aria-expanded={bukaModel}
              aria-controls="daftar-model"
              className="rounded-full bg-kebun-kabut px-4 py-2 text-sm font-medium text-kebun-pelepah transition-colors hover:bg-kebun-tunas"
            >
              {bukaModel ? "Tutup daftar" : `Ganti model (${models.length})`}
            </button>
          )}
        </div>

        {models.length === 0 ? (
          <p className="mt-4 text-sm text-kebun-daun">
            Belum ada checkpoint. Latih model dulu dengan{" "}
            <code className="rounded bg-kebun-kabut px-1.5 py-0.5 text-[0.8rem] text-kebun-pelepah">
              uv run python -m src.train
            </code>
            .
          </p>
        ) : (
          <>
            <p className="mt-4 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
              <span className="text-kebun-daun">Sedang dipakai</span>
              <span className="font-medium text-kebun-arang">
                {health?.checkpoint_aktif ?? "—"}
              </span>
              {health?.checkpoint_aktif &&
                models.find((m) => m.nama === health.checkpoint_aktif) && (
                  <span className="text-kebun-daun">
                    ·{" "}
                    {
                      models.find((m) => m.nama === health.checkpoint_aktif)
                        ?.ukuran_mb
                    }{" "}
                    MB
                  </span>
                )}
            </p>
            {bukaModel && (
              <ul id="daftar-model" className="mt-3 flex flex-wrap gap-2">
                {models.map((m) => (
                  <li key={m.nama}>
                    <button
                      type="button"
                      onClick={() => pilihModel(m.nama)}
                      disabled={memuat || m.aktif}
                      aria-pressed={m.aktif}
                      className={`rounded-xl px-3.5 py-2 text-left text-xs transition-colors ${
                        m.aktif
                          ? "bg-kebun-pelepah text-kebun-kertas"
                          : "bg-kebun-kabut text-kebun-arang hover:bg-kebun-tunas"
                      } disabled:cursor-default`}
                    >
                      <span className="block break-all font-medium">
                        {m.nama}
                      </span>
                      <span
                        className={
                          m.aktif ? "text-kebun-tunas" : "text-kebun-daun"
                        }
                      >
                        {m.aktif ? "aktif" : `${m.ukuran_mb} MB`}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </section>

      <footer className="mt-8 flex flex-col gap-2 px-2 text-xs leading-relaxed text-kebun-daun sm:flex-row sm:items-start sm:justify-between">
        <p className="max-w-2xl">
          Model dilatih pada crop 224×224 dari tiga ortomosaik MOPAD. Kelas Daun
          menguning dan Mati punya sangat sedikit sampel uji, jadi hasilnya
          tidak stabil. Anggap sebagai indikasi, bukan diagnosis.
        </p>
        <p className="shrink-0">Kelompok 4 · Kecerdasan Buatan</p>
      </footer>

      {/* Angka metode ditaruh di sini agar pengguna tahu batas kepercayaan hasil. */}
      <section
        aria-labelledby="judul-metode"
        className="mt-5 rounded-[1.75rem] border border-kebun-pelepah/10 bg-kebun-kertas/60 p-5 sm:p-6"
      >
        <h2
          id="judul-metode"
          className="font-display text-base font-semibold text-kebun-pelepah"
        >
          Catatan metode
        </h2>
        <dl className="mt-3 grid gap-x-6 gap-y-3 text-xs leading-relaxed text-kebun-daun sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <dt className="font-medium text-kebun-arang">Model final</dt>
            <dd>
              Swin-T 5 kelas, seluruh layer dilatih, weighted sampler, epoch 18.
              Dipilih dari validation (macro-F1 0,7947 tanpa TTA; 0,8065 dengan
              TTA flip-H), bukan dari test.
            </dd>
          </div>
          <div>
            <dt className="font-medium text-kebun-arang">
              Hasil test (766 pohon)
            </dt>
            <dd>
              Akurasi 0,9648 · F1 macro 0,7247 · F1 weighted 0,9642, dengan TTA
              flip horizontal (dievaluasi sekali setelah pemilihan di validation).
            </dd>
          </div>
          <div>
            <dt className="font-medium text-kebun-arang">Per kelas</dt>
            <dd>
              Healthy F1 0,9825 (n=627) · Smallish 0,9194 (n=125) · Yellowish
              0,5882 (n=8) · Dead tidak terukur (0,8000; n=2) · Mismanaged
              0,3333 (n=4, dipetakan dari label Grass). Kesalahan tersering
              Healthy ↔ Smallish.
            </dd>
          </div>
          <div>
            <dt className="font-medium text-kebun-arang">Augmentasi</dt>
            <dd>
              Model final memakai preset <code>sedang</code> (flip, rotasi ±15°,
              color jitter p=1).
            </dd>
          </div>
          <div>
            <dt className="font-medium text-kebun-arang">
              Input yang diharapkan
            </dt>
            <dd>
              Satu crop pohon hampir persegi, di-resize ke 224×224. Tile penuh
              berisi puluhan pohon akan hampir selalu diprediksi Healthy.
            </dd>
          </div>
          <div>
            <dt className="font-medium text-kebun-arang">Batas kepercayaan</dt>
            <dd>
              Split per pohon, tetapi 77% crop test berasal dari tile yang juga
              dipakai latih (overlap piksel median 20%). Angka test optimistis.
            </dd>
          </div>
        </dl>
      </section>
    </main>
  );
}
