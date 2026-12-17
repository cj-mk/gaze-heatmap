// The One Euro filter (Casiez, Roussel & Vogel, CHI 2012): an adaptive low-pass filter.
// When the signal is still, it smooths heavily (removes jitter). When the signal moves
// fast, it raises its cutoff frequency (reduces lag). That's exactly what gaze needs:
// steady during fixations, responsive during saccades.

/** First-order exponential smoothing factor for a given cutoff frequency (Hz) and time step (s). */
export function smoothingFactor(cutoff, dt) {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
}

export class OneEuroFilter {
  /**
   * @param minCutoff Hz; lower = smoother when still
   * @param beta      how fast the cutoff rises with speed; higher = less lag when moving
   * @param dCutoff   Hz; cutoff used to smooth the speed estimate itself
   */
  constructor({ minCutoff = 1.0, beta = 0.01, dCutoff = 1.0 } = {}) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.reset();
  }

  reset() {
    this.x = null;   // last filtered value
    this.dx = 0;     // last filtered derivative
    this.t = null;   // last timestamp (seconds)
  }

  /** Filter one scalar sample taken at time t (seconds). */
  filter(value, t) {
    if (this.x === null) {
      this.x = value;
      this.t = t;
      return value;
    }
    const dt = Math.max(t - this.t, 1e-6);
    const rawDx = (value - this.x) / dt;
    this.dx += smoothingFactor(this.dCutoff, dt) * (rawDx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += smoothingFactor(cutoff, dt) * (value - this.x);
    this.t = t;
    return this.x;
  }
}

/** Convenience: a pair of One Euro filters for 2-D points. */
export class PointFilter {
  constructor(opts) {
    this.fx = new OneEuroFilter(opts);
    this.fy = new OneEuroFilter(opts);
  }
  reset() {
    this.fx.reset();
    this.fy.reset();
  }
  filter(p, t) {
    return { x: this.fx.filter(p.x, t), y: this.fy.filter(p.y, t) };
  }
}
