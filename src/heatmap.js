// Heatmap maths: bin gaze points into a coarse grid, blur with a Gaussian
// (a kernel density estimate), normalise, and map values to colours.

/** Normalised 1-D Gaussian kernel with standard deviation sigma (in cells), radius 3σ. */
export function gaussianKernel(sigma) {
  const r = Math.max(1, Math.ceil(3 * sigma));
  const k = [];
  for (let i = -r; i <= r; i++) k.push(Math.exp(-(i * i) / (2 * sigma * sigma)));
  const s = k.reduce((a, b) => a + b, 0);
  return k.map(v => v / s);
}

/**
 * Accumulate weighted points into a cols×rows grid (Float32Array, row-major).
 * points: [{x, y, w?}] in pixels; cell: cell size in pixels.
 */
export function accumulate(points, width, height, cell) {
  const cols = Math.ceil(width / cell), rows = Math.ceil(height / cell);
  const grid = new Float32Array(cols * rows);
  for (const p of points) {
    const c = Math.floor(p.x / cell), r = Math.floor(p.y / cell);
    if (c < 0 || r < 0 || c >= cols || r >= rows) continue; // off-page gaze is ignored
    grid[r * cols + c] += p.w ?? 1;
  }
  return { grid, cols, rows };
}

/**
 * Separable Gaussian blur: a 2-D Gaussian is the product of two 1-D Gaussians,
 * so blur rows then columns. Cost O(cells × k) instead of O(cells × k²).
 * Edges are handled by dropping out-of-range taps (mass leaks off the edge, which is fine
 * for a visualisation).
 */
export function blur({ grid, cols, rows }, sigma) {
  const k = gaussianKernel(sigma), r = (k.length - 1) / 2;
  const tmp = new Float32Array(grid.length), out = new Float32Array(grid.length);
  for (let y = 0; y < rows; y++)
    for (let x = 0; x < cols; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) {
        const xx = x + i;
        if (xx >= 0 && xx < cols) s += grid[y * cols + xx] * k[i + r];
      }
      tmp[y * cols + x] = s;
    }
  for (let y = 0; y < rows; y++)
    for (let x = 0; x < cols; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) {
        const yy = y + i;
        if (yy >= 0 && yy < rows) s += tmp[yy * cols + x] * k[i + r];
      }
      out[y * cols + x] = s;
    }
  return { grid: out, cols, rows };
}

/** Scale so the maximum is 1 (no-op on an all-zero grid). */
export function normalise({ grid, cols, rows }) {
  let m = 0;
  for (const v of grid) if (v > m) m = v;
  const out = m > 0 ? grid.map(v => v / m) : grid.slice();
  return { grid: out, cols, rows };
}

// Colour stops for t in [0,1]: transparent blue -> cyan -> green -> yellow -> red.
const STOPS = [
  [0.0, [0, 0, 255, 0]],
  [0.2, [0, 120, 255, 25]],
  [0.4, [0, 210, 190, 65]],
  [0.6, [90, 220, 60, 110]],
  [0.8, [255, 210, 0, 150]],
  [1.0, [255, 40, 0, 185]],
];

/** Map t in [0,1] to [r, g, b, a] (0-255) by linear interpolation between colour stops. */
export function colormap(t) {
  t = Math.min(1, Math.max(0, t));
  for (let i = 1; i < STOPS.length; i++) {
    const [t1, c1] = STOPS[i];
    if (t <= t1) {
      const [t0, c0] = STOPS[i - 1];
      const f = (t - t0) / (t1 - t0);
      return c0.map((v, j) => Math.round(v + f * (c1[j] - v)));
    }
  }
  return STOPS[STOPS.length - 1][1].slice();
}

/** Full pipeline: points -> normalised, blurred grid. */
export function densityGrid(points, width, height, { cell = 8, sigmaPx = 40 } = {}) {
  return normalise(blur(accumulate(points, width, height, cell), sigmaPx / cell));
}

/** RGBA bytes (row-major, cols×rows) for a normalised grid; feed into ImageData. */
export function toRGBA({ grid, cols, rows }) {
  const px = new Uint8ClampedArray(cols * rows * 4);
  grid.forEach((v, i) => px.set(colormap(v), i * 4));
  return px;
}
