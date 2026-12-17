// Generic calibration maths: target layouts, ridge regression, robust outlier trimming,
// and leave-one-target-out cross-validation for choosing the ridge penalty.
// The gaze-specific geometry lives in gazemodel.js.

import { gram, atv, solveSPD, dot } from "./linalg.js";

/**
 * Calibration dots, in page pixels. Layout 9 = 3×3 grid. Layout 13 adds the four points
 * halfway between the centre and the corners, where people look most (text, buttons).
 * The centre comes first; the rest are shuffled by the caller.
 */
export function calibrationTargets(width, height, layout = 13, margin = 0.08) {
  const at = (fx, fy) => ({ x: fx * width, y: fy * height });
  const a = margin, b = 1 - margin;
  const grid = [at(0.5, 0.5), at(a, a), at(0.5, a), at(b, a), at(a, 0.5), at(b, 0.5), at(a, b), at(0.5, b), at(b, b)];
  if (layout === 9) return grid;
  const q = (a + 0.5) / 2, r = (b + 0.5) / 2;
  return [...grid, at(q, q), at(r, q), at(q, r), at(r, r)];
}

/** Points NOT used for calibration, to measure accuracy honestly afterwards. */
export function validationTargets(width, height) {
  return [[0.3, 0.2], [0.72, 0.38], [0.18, 0.62], [0.6, 0.78], [0.86, 0.15]].map(([fx, fy]) => ({ x: fx * width, y: fy * height }));
}

/** Expand eye features [u, v, open] with quadratic terms (the eye is a sphere, so the map is mildly non-linear). */
export function expand([u, v, open]) {
  return [u, v, open, u * u, v * v, u * v];
}

/**
 * Ridge regression with standardised inputs and an unpenalised intercept:
 *   minimise  Σ wᵢ (yᵢ - b - w·zᵢ)² + λ n ||w||²,   z = standardised x.
 * @param X  rows of inputs
 * @param Y  rows of outputs (any number of columns, fitted independently)
 * @param weights optional per-row weights
 */
export function fitRidge(X, Y, lambda = 1e-3, weights = null) {
  const n = X.length, p = X[0].length, k = Y[0].length;
  const wts = weights ?? new Array(n).fill(1);
  const W = wts.reduce((s, v) => s + v, 0);
  const mu = new Array(p).fill(0), sd = new Array(p).fill(0);
  X.forEach((row, i) => row.forEach((v, j) => (mu[j] += (wts[i] * v) / W)));
  X.forEach((row, i) => row.forEach((v, j) => (sd[j] += (wts[i] * (v - mu[j]) ** 2) / W)));
  for (let j = 0; j < p; j++) sd[j] = Math.sqrt(sd[j]) || 1;

  const sw = wts.map(Math.sqrt); // weighted least squares = ordinary LS on √w-scaled rows
  const Z = X.map((row, i) => row.map((v, j) => (sw[i] * (v - mu[j])) / sd[j]));
  const G = gram(Z);
  for (let j = 0; j < p; j++) G[j][j] += lambda * n;
  const outputs = Array.from({ length: k }, (_, c) => {
    const b = Y.reduce((s, y, i) => s + wts[i] * y[c], 0) / W;
    const w = solveSPD(G, atv(Z, Y.map((y, i) => sw[i] * (y[c] - b))));
    return { b, w };
  });
  return { mu, sd, lambda, outputs };
}

/** Predict all outputs for one input row. */
export function predictRow(model, row) {
  const z = row.map((v, j) => (v - model.mu[j]) / model.sd[j]);
  return model.outputs.map(o => o.b + dot(o.w, z));
}

export const median = a => {
  const s = [...a].sort((p, q) => p - q);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/**
 * Drop blink/saccade outliers from the samples of ONE target, using the median absolute
 * deviation (MAD) of the chosen feature columns. 1.4826·MAD estimates σ for normal data.
 */
export function trimOutliers(samples, k = 3, columns = [0, 1], get = s => s.features) {
  if (samples.length < 5) return samples;
  const keep = new Array(samples.length).fill(true);
  for (const j of columns) {
    const vals = samples.map(s => get(s)[j]);
    const m = median(vals);
    const mad = median(vals.map(v => Math.abs(v - m))) || 1e-12;
    vals.forEach((v, i) => { if (Math.abs(v - m) / (1.4826 * mad) > k) keep[i] = false; });
  }
  return samples.filter((_, i) => keep[i]);
}

/** Group samples by targetIndex. */
export function groupByTarget(samples) {
  const groups = new Map();
  for (const s of samples) {
    if (!groups.has(s.targetIndex)) groups.set(s.targetIndex, []);
    groups.get(s.targetIndex).push(s);
  }
  return [...groups.values()];
}

/**
 * Leave-one-target-out cross-validation. For each target, fit on all OTHER targets and
 * measure the error of the mean prediction for the held-out one.
 * @param fit      (trainSamples, lambda) -> model
 * @param predictXY (model, sample) -> {x, y} in page px (or null to skip)
 */
export function crossValidate(groups, lambda, fit, predictXY) {
  const perTarget = [];
  groups.forEach((held, i) => {
    const model = fit(groups.filter((_, j) => j !== i).flat(), lambda);
    const preds = held.map(s => predictXY(model, s)).filter(Boolean);
    if (!preds.length) return;
    const x = preds.reduce((a, p) => a + p.x, 0) / preds.length;
    const y = preds.reduce((a, p) => a + p.y, 0) / preds.length;
    const t = held[0].target;
    perTarget.push({ target: t, predicted: { x, y }, error: Math.hypot(x - t.x, y - t.y) });
  });
  const meanError = perTarget.reduce((a, r) => a + r.error, 0) / perTarget.length;
  return { perTarget, meanError };
}

export const LAMBDA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1];

/** Choose λ by cross-validation, then refit on everything. */
export function selectLambda(groups, fit, predictXY, grid = LAMBDA_GRID) {
  let best = null;
  for (const lambda of grid) {
    const cv = crossValidate(groups, lambda, fit, predictXY);
    if (!best || cv.meanError < best.cv.meanError) best = { lambda, cv };
  }
  return { ...best, model: fit(groups.flat(), best.lambda) };
}

/**
 * On-screen error in CSS px -> degrees of visual angle.
 * @param distanceCm viewing distance; @param cmPerPx physical size of a CSS pixel
 */
export function pxToDegrees(px, distanceCm = 60, cmPerPx = 2.54 / 96) {
  return (Math.atan((px * cmPerPx) / distanceCm) * 180) / Math.PI;
}
