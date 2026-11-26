"use client";

import { useRef, useState } from "react";

import { kotakAwal, kotakDariSeret, type Kotak } from "@/lib/crop";

type Props = {
  src: string;
  lebar: number;
  tinggi: number;
  kotak: Kotak;
  onUbah: (kotak: Kotak) => void;
};

/** Pratinjau gambar + kotak potong persegi yang dibuat dengan menyeret. */
export default function CropBox({ src, lebar, tinggi, kotak, onUbah }: Props) {
  const gambarRef = useRef<HTMLImageElement>(null);
  const [mulai, setMulai] = useState<{ x: number; y: number } | null>(null);

  /** Konversi koordinat layar ke piksel citra asli. */
  function keCitra(e: React.PointerEvent): { x: number; y: number } {
    const rect = gambarRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return {
      x: Math.min(Math.max(((e.clientX - rect.left) / rect.width) * lebar, 0), lebar),
      y: Math.min(Math.max(((e.clientY - rect.top) / rect.height) * tinggi, 0), tinggi),
    };
  }

  return (
    <div className="relative w-fit">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        ref={gambarRef}
        src={src}
        alt="Pratinjau citra yang dipilih"
        draggable={false}
        className="block max-h-72 max-w-full"
      />
      <svg
        viewBox={`0 0 ${lebar} ${tinggi}`}
        preserveAspectRatio="none"
        className="absolute inset-0 h-full w-full cursor-crosshair touch-none select-none"
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          const titik = keCitra(e);
          setMulai(titik);
          onUbah(kotakDariSeret(lebar, tinggi, titik.x, titik.y, titik.x, titik.y));
        }}
        onPointerMove={(e) => {
          if (!mulai) return;
          const titik = keCitra(e);
          onUbah(kotakDariSeret(lebar, tinggi, mulai.x, mulai.y, titik.x, titik.y));
        }}
        onPointerUp={() => setMulai(null)}
        onPointerCancel={() => setMulai(null)}
        onDoubleClick={() => onUbah(kotakAwal(lebar, tinggi))}
      >
        <path
          d={`M0 0H${lebar}V${tinggi}H0Z M${kotak.x} ${kotak.y}h${kotak.sisi}v${kotak.sisi}h${-kotak.sisi}Z`}
          fill="rgba(0,0,0,0.5)"
          fillRule="evenodd"
        />
        <rect
          x={kotak.x}
          y={kotak.y}
          width={kotak.sisi}
          height={kotak.sisi}
          fill="none"
          stroke="#10b981"
          strokeWidth={Math.max(2, lebar / 250)}
        />
      </svg>
    </div>
  );
}
