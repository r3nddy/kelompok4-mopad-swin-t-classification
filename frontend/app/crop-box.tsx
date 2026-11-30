"use client";

import { useRef, useState } from "react";

import { geserKotak, type Kotak } from "@/lib/crop";

type Props = {
  src: string;
  lebar: number;
  tinggi: number;
  kotak: Kotak;
  onUbah: (kotak: Kotak) => void;
  /** Label aksesibel untuk citra; berubah saat hasil prediksi muncul. */
  alt: string;
};

/**
 * Pratinjau citra dengan kotak potong persegi.
 * Seret di mana saja untuk memindahkan kotak; ukuran diatur lewat slider
 * agar tidak berubah tak sengaja saat menggeser.
 */
export default function CropBox({
  src,
  lebar,
  tinggi,
  kotak,
  onUbah,
  alt,
}: Props) {
  const gambarRef = useRef<HTMLImageElement>(null);
  const seretRef = useRef<{ x: number; y: number; kotak: Kotak } | null>(null);
  const [menyeret, setMenyeret] = useState(false);

  /** Koordinat layar ke piksel citra asli. */
  function keCitra(clientX: number, clientY: number): { x: number; y: number } {
    const rect = gambarRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return {
      x: Math.min(
        Math.max(((clientX - rect.left) / rect.width) * lebar, 0),
        lebar,
      ),
      y: Math.min(
        Math.max(((clientY - rect.top) / rect.height) * tinggi, 0),
        tinggi,
      ),
    };
  }

  // Ketebalan garis ikut resolusi citra agar tetap sama tebal di layar.
  const tebal = Math.max(2, lebar / 260);
  const lengan = kotak.sisi * 0.14;
  const sudut = [
    [kotak.x, kotak.y, 1, 1],
    [kotak.x + kotak.sisi, kotak.y, -1, 1],
    [kotak.x, kotak.y + kotak.sisi, 1, -1],
    [kotak.x + kotak.sisi, kotak.y + kotak.sisi, -1, -1],
  ]
    .map(([x, y, sx, sy]) => `M${x} ${y + sy * lengan}V${y}H${x + sx * lengan}`)
    .join(" ");

  return (
    <div className="relative w-fit overflow-hidden rounded-lg">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        ref={gambarRef}
        src={src}
        alt={alt}
        draggable={false}
        className="block max-h-[min(70vh,42rem)] max-w-full"
      />
      <svg
        viewBox={`0 0 ${lebar} ${tinggi}`}
        role="application"
        tabIndex={0}
        aria-label={`Kotak potong ${Math.round(kotak.sisi)} kali ${Math.round(kotak.sisi)} piksel pada citra ${lebar} kali ${tinggi} piksel. Seret atau pakai tombol panah untuk memindahkan kotak.`}
        className={`absolute inset-0 h-full w-full touch-none select-none ${
          menyeret ? "cursor-grabbing" : "cursor-move"
        }`}
        onKeyDown={(e) => {
          // Geser 2% sisi per ketukan, 10% dengan Shift.
          const langkah = Math.max(
            1,
            Math.round(kotak.sisi * (e.shiftKey ? 0.1 : 0.02)),
          );
          const arah = {
            ArrowLeft: [-langkah, 0],
            ArrowRight: [langkah, 0],
            ArrowUp: [0, -langkah],
            ArrowDown: [0, langkah],
          }[e.key];
          if (!arah) return;
          e.preventDefault();
          onUbah(geserKotak(lebar, tinggi, kotak, arah[0], arah[1]));
        }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          const titik = keCitra(e.clientX, e.clientY);
          seretRef.current = { x: titik.x, y: titik.y, kotak };
          setMenyeret(true);
        }}
        onPointerMove={(e) => {
          const s = seretRef.current;
          if (!s) return;
          const titik = keCitra(e.clientX, e.clientY);
          onUbah(
            geserKotak(lebar, tinggi, s.kotak, titik.x - s.x, titik.y - s.y),
          );
        }}
        onPointerUp={() => {
          seretRef.current = null;
          setMenyeret(false);
        }}
        onPointerCancel={() => {
          seretRef.current = null;
          setMenyeret(false);
        }}
      >
        <path
          d={`M0 0H${lebar}V${tinggi}H0Z M${kotak.x} ${kotak.y}h${kotak.sisi}v${kotak.sisi}h${-kotak.sisi}Z`}
          fill="rgba(28, 38, 24, 0.58)"
          fillRule="evenodd"
        />
        <rect
          x={kotak.x}
          y={kotak.y}
          width={kotak.sisi}
          height={kotak.sisi}
          fill="none"
          stroke="#f8f9ef"
          strokeWidth={tebal * 0.8}
          strokeOpacity={0.9}
        />
        <path
          d={sudut}
          fill="none"
          stroke="#dcebd4"
          strokeWidth={tebal * 1.6}
          strokeLinecap="square"
        />
      </svg>
    </div>
  );
}
