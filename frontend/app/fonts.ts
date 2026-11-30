import localFont from "next/font/local";

/** Fraunces (OFL) untuk judul — hangat, sedikit organik seperti huruf papan kebun. */
export const fraunces = localFont({
  src: "./fonts/fraunces-latin.woff2",
  weight: "500 700",
  display: "swap",
  variable: "--font-fraunces",
});

/** Jost (OFL) untuk teks antarmuka. Geometris, angka sejajar rapi. */
export const jost = localFont({
  src: [
    {
      path: "./fonts/jost-var-latin.woff2",
      weight: "400 600",
      style: "normal",
    },
    {
      path: "./fonts/jost-italic-var-latin.woff2",
      weight: "400 600",
      style: "italic",
    },
  ],
  display: "swap",
  variable: "--font-jost",
});
