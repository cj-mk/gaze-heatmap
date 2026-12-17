// FROZEN COPY of version 1 (2-D features + head terms + ridge), kept only for the benchmark.
// Calibration: learn a map  features -> screen (x, y)  from samples collected while
// the user looks at known dots. We use ridge regression on a quadratic expansion of
// the eye features plus linear head-pose terms, and pick the ridge penalty by
// leave-one-target-out cross-validation.

import { gram, atv, solveSPD, dot } from "../../src/linalg.js";

/** n×n grid of calibration targets, inset by `margin` (fraction of the screen). */
export function calibrationTargets(width, height, n = 3, margin = 0.1) {
  const pts = [];
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const fx = n === 1 ? 0.5 : margin + (c * (1 - 2 * margin)) / (n - 1);
      const fy = n === 1 ? 0.5 : margin + (r * (1 - 2 * margin)) / (n - 1);
      pts.push({ x: fx * width, y: fy * height });
    }
  }
  return pts;
}

/**
 * Expand a raw feature vector [u, v, open, headX, headY, yaw, pitch, scale]
 * into regression inputs. The eye terms get a quadratic expansion because the
 * iris moves on a sphere, so its image position is a non-linear function of gaze angle.
 */
export function expand(f) {
  const [u, v, open, ...head] = f;
  return [u, v, open, u * u, v * v, u * v, ...head];
}

/**
 * Ridge regression with standardised inputs and an unpenalised intercept.
 * Minimises  Σ (y_i - b - w·z_i)^2 + λ n ||w||^2   where z are standardised features.
 * @param X  rows of (already expanded) inputs
 * @param Y  rows of [x, y] screen targets
 */
export function fitRidge(X, Y, lambda = 1e-3) {
  const n = X.length, p = X[0].length;
  const mu = new Array(p).fill(0), sd = new Array(p).fill(0);
  for (const row of X) row.forEach((v, j) => (mu[j] += v / n));
  for (const row of X) row.forEach((v, j) => (sd[j] += (v - mu[j]) ** 2 / n));
  for (let j = 0; j < p; j++) sd[j] = Math.sqrt(sd[j]) || 1; // constant column -> leave unscaled

  const Z = X.map(row => row.map((v, j) => (v - mu[j]) / sd[j]));
  const G = gram(Z);
  for (let j = 0; j < p; j++) G[j][j] += lambda * n;

  const outputs = [0, 1].map(k => {
    const y = Y.map(t => t[k]);
    const b = y.reduce((s, v) => s + v, 0) / n; // intercept = mean, since Z is centred
    const w = solveSPD(G, atv(Z, y.map(v => v - b)));
    return { b, w };
  });
  return { mu, sd, lambda, outputs };
}

/** Predict screen [x, y] from one expanded input row. */
export function predictRow(model, row) {
  const z = row.map((v, j) => (v - model.mu[j]) / model.sd[j]);
  return model.outputs.map(o => o.b + dot(o.w, z));
}

/** Predict screen {x, y} from a raw feature vector. */
export function predict(model, features) {
  const [x, y] = predictRow(model, expand(features));
  return { x, y };
}

const median = a => {
  const s = [...a].sort((p, q) => p - q);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/**
 * Remove blink/saccade outliers from the samples of ONE target using the median
 * absolute deviation of the eye features u and v (robust to the outliers themselves).
 */
export function trimOutliers(samples, k = 3) {
  if (samples.length < 5) return samples;
  const keep = new Array(samples.length).fill(true);
  for (const j of [0, 1]) {
    const vals = samples.map(s => s.features[j]);
    const m = median(vals);
    const mad = median(vals.map(v => Math.abs(v - m))) || 1e-12;
    vals.forEach((v, i) => {
      if (Math.abs(v - m) / (1.4826 * mad) > k) keep[i] = false;
    });
  }
  return samples.filter((_, i) => keep[i]);
}

/** Group samples [{targetIndex, target:{x,y}, features}] by target, trimming outliers per target. */
export function groupByTarget(samples) {
  const groups = new Map();
  for (const s of samples) {
    if (!groups.has(s.targetIndex)) groups.set(s.targetIndex, []);
    groups.get(s.targetIndex).push(s);
  }
  return [...groups.values()].map(g => trimOutliers(g));
}

function fitSamples(samples, lambda) {
  return fitRidge(
    samples.map(s => expand(s.features)),
    samples.map(s => [s.target.x, s.target.y]),
    lambda,
  );
}

/**
 * Leave-one-target-out cross-validation: for each target, fit on all OTHER targets
 * and measure how far the mean prediction for the held-out target lands from it.
 * This is an honest estimate of accuracy at places we didn't calibrate on.
 */
export function crossValidate(groups, lambda) {
  const perTarget = groups.map((held, i) => {
    const train = groups.filter((_, j) => j !== i).flat();
    const model = fitSamples(train, lambda);
    const preds = held.map(s => predict(model, s.features));
    const mx = preds.reduce((a, p) => a + p.x, 0) / preds.length;
    const my = preds.reduce((a, p) => a + p.y, 0) / preds.length;
    const t = held[0].target;
    return { target: t, predicted: { x: mx, y: my }, error: Math.hypot(mx - t.x, my - t.y) };
  });
  const meanError = perTarget.reduce((a, r) => a + r.error, 0) / perTarget.length;
  return { perTarget, meanError };
}

export const LAMBDA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1];

/**
 * Full calibration: trim outliers, choose λ by cross-validation, then refit on everything.
 * Returns { model, lambda, cv } where cv is the cross-validation report for the chosen λ.
 */
export function calibrate(samples, lambdaGrid = LAMBDA_GRID) {
  const groups = groupByTarget(samples);
  if (groups.length < 4) throw new Error("Need samples from at least 4 targets");
  let best = null;
  for (const lambda of lambdaGrid) {
    const cv = crossValidate(groups, lambda);
    if (!best || cv.meanError < best.cv.meanError) best = { lambda, cv };
  }
  const model = fitSamples(groups.flat(), best.lambda);
  return { model, lambda: best.lambda, cv: best.cv };
}

/**
 * Convert an on-screen error in CSS pixels to degrees of visual angle.
 * CSS pixels are defined as 1/96 inch, so 1 cm ≈ 37.8 px (real screens vary a little).
 */
export function pxToDegrees(px, distanceCm = 60, pxPerCm = 96 / 2.54) {
  return (Math.atan(px / pxPerCm / distanceCm) * 180) / Math.PI;
}
