import { test } from "node:test";
import assert from "node:assert/strict";
import { gaussianKernel, accumulate, blur, normalise, colormap, densityGrid, toRGBA } from "../src/heatmap.js";

const sum = a => a.reduce((s, v) => s + v, 0);

test("Gaussian kernel is normalised and symmetric", () => {
  const k = gaussianKernel(2.5);
  assert.ok(Math.abs(sum(k) - 1) < 1e-12);
  for (let i = 0; i < k.length; i++) assert.ok(Math.abs(k[i] - k[k.length - 1 - i]) < 1e-15);
});

test("accumulate bins points and ignores off-page gaze", () => {
  const g = accumulate([{ x: 5, y: 5 }, { x: 6, y: 7, w: 2 }, { x: 25, y: 5 }, { x: -1, y: 0 }, { x: 999, y: 0 }], 40, 20, 10);
  assert.equal(g.cols, 4);
  assert.equal(g.rows, 2);
  assert.equal(g.grid[0], 3);
  assert.equal(g.grid[2], 1);
  assert.equal(sum(g.grid), 4);
});

test("blur preserves total mass for an interior point", () => {
  const g = accumulate([{ x: 250, y: 250 }], 500, 500, 10);
  assert.ok(Math.abs(sum(blur(g, 2).grid) - 1) < 1e-5);
});

test("blurred peak stays at the point", () => {
  const g = normalise(blur(accumulate([{ x: 105, y: 55 }], 200, 100, 10), 1.5));
  let best = 0;
  g.grid.forEach((v, i) => { if (v > g.grid[best]) best = i; });
  assert.equal(best, 5 * g.cols + 10);
  assert.equal(g.grid[best], 1);
});

test("normalise leaves an empty grid alone", () => {
  const g = normalise({ grid: new Float32Array(4), cols: 2, rows: 2 });
  assert.equal(sum(g.grid), 0);
});

test("colormap: transparent at 0, opaque red at 1, alpha never decreases", () => {
  assert.equal(colormap(0)[3], 0);
  assert.deepEqual(colormap(1), [255, 40, 0, 185]);
  let prev = -1;
  for (let t = 0; t <= 1; t += 0.01) {
    const a = colormap(t)[3];
    assert.ok(a >= prev);
    prev = a;
  }
  assert.deepEqual(colormap(-5), colormap(0));
});

test("densityGrid + toRGBA produce the right number of bytes", () => {
  const d = densityGrid([{ x: 50, y: 50 }], 160, 80, { cell: 8, sigmaPx: 16 });
  assert.equal(toRGBA(d).length, d.cols * d.rows * 4);
});
