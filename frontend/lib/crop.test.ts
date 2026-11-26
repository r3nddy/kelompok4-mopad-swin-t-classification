import { describe, expect, test } from "bun:test";
import { kotakAwal, kotakDariSeret } from "./crop";

describe("kotakAwal", () => {
  test("persegi di tengah, 60% sisi terpendek", () => {
    expect(kotakAwal(1024, 1024)).toEqual({ x: 205, y: 205, sisi: 614 });
    expect(kotakAwal(800, 600)).toEqual({ x: 220, y: 120, sisi: 360 });
  });
});

describe("kotakDariSeret", () => {
  test("selalu persegi mengikuti sisi terpanjang", () => {
    expect(kotakDariSeret(1024, 1024, 100, 100, 300, 150)).toEqual({ x: 100, y: 100, sisi: 200 });
    expect(kotakDariSeret(1024, 1024, 300, 300, 100, 50)).toEqual({ x: 50, y: 50, sisi: 250 });
  });

  test("dijepit di dalam gambar", () => {
    // Seret jauh ke kanan-bawah: sisi mentok sisi terpendek, kotak masuk gambar.
    expect(kotakDariSeret(500, 400, 480, 380, 900, 900)).toEqual({ x: 100, y: 0, sisi: 400 });
  });

  test("klik tanpa seret tetap memberi kotak minimal", () => {
    expect(kotakDariSeret(100, 100, 50, 50, 50, 50).sisi).toBe(8);
  });

  test("hasil selalu di dalam batas gambar", () => {
    for (const [ax, ay, bx, by] of [
      [0, 0, 1000, 3],
      [1024, 1024, 0, 1024],
      [700, 20, 700, 900],
    ]) {
      const k = kotakDariSeret(1024, 1024, ax, ay, bx, by);
      expect(k.x).toBeGreaterThanOrEqual(0);
      expect(k.y).toBeGreaterThanOrEqual(0);
      expect(k.x + k.sisi).toBeLessThanOrEqual(1024);
      expect(k.y + k.sisi).toBeLessThanOrEqual(1024);
    }
  });
});
