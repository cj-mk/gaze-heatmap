// Fixation detection with the I-DT (dispersion-threshold) algorithm
// (Salvucci & Goldberg, 2000), plus a few simple reading statistics.
//
// Eyes don't glide across text: they jump (saccades, ~20-40 ms) between short
// pauses (fixations, ~200-250 ms) where the actual reading happens. I-DT finds the
// pauses: a run of samples that stays within a small area for long enough.

/** Dispersion of a set of points: (max x - min x) + (max y - min y). */
export function dispersion(points) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  return maxX - minX + (maxY - minY);
}

/**
 * I-DT fixation detection.
 * @param samples       [{x, y, t}] sorted by t (t in milliseconds)
 * @param maxDispersion px; how spread out a fixation is allowed to be
 * @param minDuration   ms; shortest pause that counts as a fixation
 * @returns [{x, y, start, end, duration, count}] with (x, y) the centroid
 */
export function detectFixations(samples, { maxDispersion = 80, minDuration = 100 } = {}) {
  const fixations = [];
  let i = 0;
  const n = samples.length;
  while (i < n) {
    // Smallest window starting at i that covers minDuration.
    let j = i;
    while (j < n && samples[j].t - samples[i].t < minDuration) j++;
    if (j >= n) break;
    if (dispersion(samples.slice(i, j + 1)) <= maxDispersion) {
      // Grow the window while it stays compact.
      while (j + 1 < n && dispersion(samples.slice(i, j + 2)) <= maxDispersion) j++;
      const win = samples.slice(i, j + 1);
      const x = win.reduce((a, p) => a + p.x, 0) / win.length;
      const y = win.reduce((a, p) => a + p.y, 0) / win.length;
      fixations.push({ x, y, start: win[0].t, end: win[win.length - 1].t, duration: win[win.length - 1].t - win[0].t, count: win.length });
      i = j + 1;
    } else {
      i++; // the first point is part of a saccade; drop it
    }
  }
  return fixations;
}

/**
 * Reading statistics from a fixation sequence.
 * A "regression" is a backwards jump along the same line (re-reading).
 * A "return sweep" is the long jump from the end of one line to the start of the next.
 * @param lineHeight px; vertical jumps smaller than half of this count as "same line"
 */
export function readingStats(fixations, { lineHeight = 32, minBackJump = 40 } = {}) {
  let regressions = 0, returnSweeps = 0, forward = 0;
  for (let k = 1; k < fixations.length; k++) {
    const dx = fixations[k].x - fixations[k - 1].x;
    const dy = fixations[k].y - fixations[k - 1].y;
    if (Math.abs(dy) < lineHeight / 2) {
      if (dx < -minBackJump) regressions++;
      else if (dx > 0) forward++;
    } else if (dy > 0 && dx < -minBackJump) {
      returnSweeps++;
    }
  }
  const total = fixations.reduce((a, f) => a + f.duration, 0);
  return {
    fixations: fixations.length,
    meanFixationMs: fixations.length ? total / fixations.length : 0,
    regressions,
    returnSweeps,
    forwardSaccades: forward,
    regressionRate: fixations.length > 1 ? regressions / (fixations.length - 1) : 0,
  };
}
