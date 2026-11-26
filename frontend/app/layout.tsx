import type { Metadata } from "next";

import { fraunces, jost } from "./fonts";
import "./globals.css";

export const metadata: Metadata = {
  title: "Kebun Sawit — Klasifikasi Kesehatan Pohon",
  description:
    "Klasifikasi kondisi pohon sawit dari citra UAV dengan Swin Transformer Tiny (MOPAD).",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="id"
      className={`${fraunces.variable} ${jost.variable}`}
    >
      <body className="min-h-full">{children}</body>
    </html>
  );
}
