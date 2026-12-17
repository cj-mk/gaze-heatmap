import { test } from "node:test";
import assert from "node:assert/strict";
import {
  calibrationTargets, validationTargets, expand, fitRidge, predictRow, trimOutliers,
  groupByTarget, crossValidate, selectLambda, pxToDegrees, median,
} from "../src/calibration.js";

function rng(seed = 1) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32); }
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

test("13-point layout: 3x3 grid plus 4 inner points, centre first", () => {
  const t = calibrationTargets(1000, 500);
  assert.equal(t.length, 13);
  assert.deepEqual(t[0], { x: 500, y: 250 });
  assert.equal(calibrationTargets(1000, 500, 9).length, 9);
  for (const p of t) assert.ok(p.x > 0 && p.x < 1000 && p.y > 0 && p.y < 500);
});

test("validation points don't coincide with calibration points", () => {
  const cal = calibrationTargets(1200, 800), val = validationTargets(1200, 800);
  for (const v of val) for (const c of cal) assert.ok(Math.hypot(v.x - c.x, v.y - c.y) > 40);
});

test("expand adds quadratic eye terms", () => {
  assert.deepEqual(expand([2, 3, 4]), [2, 3, 4, 4, 9, 6]);
});

test("ridge with tiny lambda recovers an exact linear model (two outputs)", () => {
  const r = rng(3);
  const X = Array.from({ length: 50 }, () => [r(), r(), r()]);
  const Y = X.map(([a, b, c]) => [10 + 2 * a - 3 * b + c, -5 + b + 4 * c]);
  const m = fitRidge(X, Y, 1e-10);
  X.forEach((row, i) => predictRow(m, row).forEach((v, k) => assert.ok(Math.abs(v - Y[i][k]) < 1e-6)));
});

test("weights: a heavily weighted row is fitted (almost) exactly", () => {
  const X = [[0], [1], [2], [3]], Y = [[0], [1], [2], [10]];
  const m = fitRidge(X, Y, 1e-9, [1, 1, 1, 1000]);
  assert.ok(Math.abs(predictRow(m, [3])[0] - 10) < 0.05);
});

test("larger lambda shrinks the weights", () => {
  const r = rng(5);
  const X = Array.from({ length: 40 }, () => [r(), r()]);
  const Y = X.map(([a, b]) => [a + b + 0.1 * gauss(r)]);
  const n = m => Math.hypot(...m.outputs[0].w);
  assert.ok(n(fitRidge(X, Y, 10)) < n(fitRidge(X, Y, 1e-6)));
});

test("constant columns don't break the fit", () => {
  const m = fitRidge([[1, 5], [2, 5], [3, 5], [4, 5]], [[2], [4], [6], [8]], 1e-9);
  assert.ok(Number.isFinite(m.outputs[0].w[1]));
});

test("median", () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
});

test("trimOutliers removes a blink sample", () => {
  const base = Array.from({ length: 20 }, (_, i) => ({ features: [0.1 + 0.001 * (i % 3), 0.05, 0] }));
  base.push({ features: [0.9, 0.5, 0] });
  assert.equal(trimOutliers(base).length, 20);
});

test("cross-validation + lambda selection on a noisy linear problem", () => {
  const r = rng(9);
  const targets = calibrationTargets(1000, 600);
  const samples = [];
  targets.forEach((target, targetIndex) => {
    for (let k = 0; k < 20; k++) samples.push({ targetIndex, target, x: [target.x / 1000 + 0.01 * gauss(r), target.y / 600 + 0.01 * gauss(r)] });
  });
  const groups = groupByTarget(samples);
  assert.equal(groups.length, 13);
  const fit = (s, lambda) => fitRidge(s.map(q => q.x), s.map(q => [q.target.x, q.target.y]), lambda);
  const predictXY = (m, s) => { const [x, y] = predictRow(m, s.x); return { x, y }; };
  const cv = crossValidate(groups, 1e-3, fit, predictXY);
  assert.equal(cv.perTarget.length, 13);
  const best = selectLambda(groups, fit, predictXY);
  assert.ok(best.cv.meanError <= cv.meanError + 1e-9);
  assert.ok(best.cv.meanError < 15, `cv error ${best.cv.meanError}`);
});

test("pxToDegrees: one degree at 60 cm", () => {
  const px = Math.tan(Math.PI / 180) * 60 * (96 / 2.54);
  assert.ok(Math.abs(pxToDegrees(px) - 1) < 1e-9);
});
