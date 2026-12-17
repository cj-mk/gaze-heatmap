import { test } from "node:test";
import assert from "node:assert/strict";
import {
  calibrationTargets, expand, fitRidge, predict, trimOutliers, crossValidate,
  groupByTarget, calibrate, pxToDegrees,
} from "../src/calibration.js";

// Deterministic pseudo-random numbers so tests never flake.
function rng(seed = 1) {
  return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}
function gauss(r) {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
}

// A made-up "true" eye model: screen position -> features (non-linear, like a real eye).
const W = 1200, H = 800;
function eyeFeatures({ x, y }, r, noise = 0) {
  const a = (x / W - 0.5), b = (y / H - 0.5);
  const u = 0.3 * Math.sin(a) + noise * gauss(r);
  const v = 0.2 * Math.sin(b) + 0.02 * a * b + noise * gauss(r);
  const open = 0.25 - 0.05 * b + noise * gauss(r);
  return [u, v, open, 0.5 + 0.001 * gauss(r), 0.4 + 0.001 * gauss(r), 0, 0, 0.2];
}
function collect(targets, perTarget, noise, seed = 7) {
  const r = rng(seed);
  const out = [];
  targets.forEach((target, targetIndex) => {
    for (let k = 0; k < perTarget; k++) out.push({ targetIndex, target, features: eyeFeatures(target, r, noise) });
  });
  return out;
}

test("calibration targets form an inset 3x3 grid", () => {
  const t = calibrationTargets(1000, 500);
  assert.equal(t.length, 9);
  assert.deepEqual(t[0], { x: 100, y: 50 });
  assert.deepEqual(t[4], { x: 500, y: 250 });
  assert.deepEqual(t[8], { x: 900, y: 450 });
});

test("expand adds quadratic eye terms and keeps head terms", () => {
  assert.deepEqual(expand([2, 3, 4, 5, 6, 7, 8, 9]), [2, 3, 4, 4, 9, 6, 5, 6, 7, 8, 9]);
});

test("ridge with tiny lambda recovers an exact linear model", () => {
  const r = rng(3);
  const X = Array.from({ length: 50 }, () => [r(), r(), r()]);
  const Y = X.map(([a, b, c]) => [10 + 2 * a - 3 * b + c, -5 + b + 4 * c]);
  const m = fitRidge(X, Y, 1e-10);
  X.forEach((row, i) => {
    const z = row.map((v, j) => (v - m.mu[j]) / m.sd[j]);
    const px = m.outputs[0].b + z.reduce((s, v, j) => s + v * m.outputs[0].w[j], 0);
    assert.ok(Math.abs(px - Y[i][0]) < 1e-6);
  });
});

test("larger lambda shrinks the weights", () => {
  const r = rng(5);
  const X = Array.from({ length: 40 }, () => [r(), r()]);
  const Y = X.map(([a, b]) => [a + b + 0.1 * gauss(r), a - b]);
  const norm = m => Math.hypot(...m.outputs[0].w);
  assert.ok(norm(fitRidge(X, Y, 10)) < norm(fitRidge(X, Y, 1e-6)));
});

test("constant feature columns don't break the fit", () => {
  const X = [[1, 5], [2, 5], [3, 5], [4, 5]];
  const Y = X.map(([a]) => [2 * a, a]);
  const m = fitRidge(X, Y, 1e-9);
  assert.ok(Number.isFinite(m.outputs[0].w[1]));
});

test("trimOutliers removes a blink sample", () => {
  const base = Array.from({ length: 20 }, (_, i) => ({ features: [0.1 + 0.001 * (i % 3), 0.05, 0, 0, 0, 0, 0, 0] }));
  base.push({ features: [0.9, 0.5, 0, 0, 0, 0, 0, 0] });
  assert.equal(trimOutliers(base).length, 20);
});

test("calibration on clean data is pixel-accurate at the calibration points", () => {
  const targets = calibrationTargets(W, H);
  const { model } = calibrate(collect(targets, 20, 0));
  for (const t of targets) {
    const p = predict(model, eyeFeatures(t, rng(1), 0));
    assert.ok(Math.hypot(p.x - t.x, p.y - t.y) < 15, `error at ${t.x},${t.y}`);
  }
});

test("calibration generalises to unseen points with noisy data", () => {
  const targets = calibrationTargets(W, H);
  const { model, cv, lambda } = calibrate(collect(targets, 30, 0.004));
  assert.ok(lambda > 0);
  assert.ok(cv.meanError < 200, `CV error ${cv.meanError}`);
  // Off-grid test points (inside the calibrated region).
  const r = rng(11);
  let total = 0;
  const tests = [{ x: 400, y: 300 }, { x: 800, y: 500 }, { x: 300, y: 600 }, { x: 900, y: 200 }];
  for (const t of tests) {
    const feats = Array.from({ length: 30 }, () => eyeFeatures(t, r, 0.004));
    const ps = feats.map(f => predict(model, f));
    const mx = ps.reduce((a, p) => a + p.x, 0) / ps.length, my = ps.reduce((a, p) => a + p.y, 0) / ps.length;
    total += Math.hypot(mx - t.x, my - t.y);
  }
  assert.ok(total / tests.length < 60, `test error ${total / tests.length}`);
});

test("cross-validation reports one entry per target", () => {
  const groups = groupByTarget(collect(calibrationTargets(W, H), 10, 0.002));
  const cv = crossValidate(groups, 1e-2);
  assert.equal(cv.perTarget.length, 9);
  assert.ok(cv.meanError >= 0);
});

test("calibrate refuses too few targets", () => {
  assert.throws(() => calibrate(collect(calibrationTargets(W, H).slice(0, 3), 5, 0)));
});

test("pxToDegrees: one degree at 60 cm", () => {
  const px = Math.tan(Math.PI / 180) * 60 * (96 / 2.54);
  assert.ok(Math.abs(pxToDegrees(px) - 1) < 1e-9);
});
