import { test } from "node:test";
import assert from "node:assert/strict";
import { OneEuroFilter, smoothingFactor, PointFilter } from "../src/filters.js";

test("smoothing factor is in (0,1) and grows with cutoff", () => {
  const a = smoothingFactor(1, 1 / 30), b = smoothingFactor(10, 1 / 30);
  assert.ok(a > 0 && a < 1 && b > a && b < 1);
});

test("a constant signal passes through unchanged", () => {
  const f = new OneEuroFilter();
  for (let i = 0; i < 50; i++) assert.equal(f.filter(5, i / 30), 5);
});

test("jitter is reduced", () => {
  const f = new OneEuroFilter({ minCutoff: 0.5, beta: 0 });
  let seed = 42;
  const r = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  const raw = [], out = [];
  for (let i = 0; i < 300; i++) {
    const v = 100 + 20 * r();
    raw.push(v);
    out.push(f.filter(v, i / 30));
  }
  const sd = a => { const m = a.reduce((s, v) => s + v, 0) / a.length; return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };
  assert.ok(sd(out.slice(50)) < sd(raw.slice(50)) / 3);
});

test("higher beta means less lag after a jump (the 'one euro' trade-off)", () => {
  const lagAfterStep = beta => {
    const f = new OneEuroFilter({ minCutoff: 0.5, beta });
    for (let i = 0; i < 30; i++) f.filter(0, i / 30);
    let y = 0;
    for (let i = 30; i < 35; i++) y = f.filter(500, i / 30);
    return 500 - y;
  };
  assert.ok(lagAfterStep(0.05) < lagAfterStep(0));
});

test("PointFilter filters both coordinates and resets", () => {
  const pf = new PointFilter();
  assert.deepEqual(pf.filter({ x: 1, y: 2 }, 0), { x: 1, y: 2 });
  pf.reset();
  assert.deepEqual(pf.filter({ x: 7, y: 8 }, 1), { x: 7, y: 8 });
});
