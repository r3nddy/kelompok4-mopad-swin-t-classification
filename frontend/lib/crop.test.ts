import { describe, expect, test } from "bun:test";
import { batasSisi, geserKotak, kotakAwal, ubahUkuranKotak } from "./crop";

describe("kotakAwal", () => {
  test("tile 1024 px: satu tajuk, di tengah", () => {
    const k = kotakAwal(1024, 1024);
    expect(k.sisi).toBe(133); // ±13% sisi, seukuran bbox pohon + konteks
    expect(k.x + k.sisi / 2).toBeCloseTo(512, -1);
    expect(k.y + k.sisi / 2).toBeCloseTo(512, -1);
  });

  test("citra persegi panjang: kotak tetap persegi dan di tengah", () => {
    const k = kotakAwal(800, 600);
    expect(k.sisi).toBe(78);
    expect(k.x + k.sisi).toBeLessThanOrEqual(800);
    expect(k.y + k.sisi).toBeLessThanOrEqual(600);
  });

  test("citra kecil (sudah satu crop) memakai hampir seluruh citra", () => {
    expect(kotakAwal(224, 224)).toEqual({ x: 11, y: 11, sisi: 202 });
  });
});

describe("geserKotak", () => {
  test("menggeser sesuai selisih tanpa mengubah ukuran", () => {
    expect(geserKotak(1024, 1024, { x: 200, y: 200, sisi: 300 }, 40, -30)).toEqual({
      x: 240,
      y: 170,
      sisi: 300,
    });
  });

  test("dijepit di tepi citra", () => {
    expect(geserKotak(1024, 1024, { x: 10, y: 700, sisi: 300 }, -500, 500)).toEqual({
      x: 0,
      y: 724,
      sisi: 300,
    });
  });
});

describe("ubahUkuranKotak", () => {
  test("membesar dari titik tengah, tetap di dalam citra", () => {
    expect(ubahUkuranKotak(1024, 1024, { x: 462, y: 462, sisi: 100 }, 300)).toEqual({
      x: 362,
      y: 362,
      sisi: 300,
    });
  });

  test("dijepit ke batas slider", () => {
    const { min, maks } = batasSisi(1024, 1024);
    expect(batasSisi(1024, 1024)).toEqual({ min: 51, maks: 614 });
    expect(ubahUkuranKotak(1024, 1024, { x: 500, y: 500, sisi: 100 }, 5000).sisi).toBe(maks);
    expect(ubahUkuranKotak(1024, 1024, { x: 500, y: 500, sisi: 100 }, 1).sisi).toBe(min);
  });

  test("kotak di tepi tetap utuh setelah dibesarkan", () => {
    const k = ubahUkuranKotak(1024, 1024, { x: 0, y: 0, sisi: 100 }, 400);
    expect(k).toEqual({ x: 0, y: 0, sisi: 400 });
  });
});
