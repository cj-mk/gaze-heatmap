// A synthetic face for testing the eye tracker with KNOWN ground truth.
//
// It takes a real 478-point face (face-template.js), puts it at a chosen head pose in front of
// a pinhole camera, rotates each eyeball so it looks at a chosen point on the screen,
// moves the eyelids with the eyes, projects everything to the image, and adds landmark jitter
// and blinks. The output has exactly the shape MediaPipe gives us, so the whole tracking
// pipeline can be tested — and stress-tested with head movements — without a webcam.
//
// Coordinates: camera at the origin, x right, y down, z forward (towards the user), in cm.
// The screen lies in the plane z = 0, below the camera (screen.js).

import { FACE_TEMPLATE } from "./face-template.js";
import { add, sub, scale, normalize, matVec, transpose3, eulerToMatrix, rotationBetween, axisAngle, matMul } from "./geometry.js";

export const EYES = {
  // "imageLeft" = the eye on the left of the camera image = the subject's right eye.
  imageLeft: { iris: [468, 469, 470, 471, 472], upper: [246, 161, 160, 159, 158, 157, 173], lower: [7, 163, 144, 145, 153, 154, 155], temporal: -1 },
  imageRight: { iris: [473, 474, 475, 476, 477], upper: [466, 388, 387, 386, 385, 384, 398], lower: [249, 390, 373, 374, 380, 381, 382], temporal: 1 },
};

const DEG = Math.PI / 180;

/** Small seeded PRNG so simulations are reproducible. */
export function makeRng(seed = 1) {
  let s = seed >>> 0;
  const uniform = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  const gauss = () => Math.sqrt(-2 * Math.log(uniform() + 1e-12)) * Math.cos(2 * Math.PI * uniform());
  return { uniform, gauss };
}

export class FaceSimulator {
  /**
   * @param opts.width,height   camera resolution in px
   * @param opts.hfovDeg        camera horizontal field of view
   * @param opts.eyeRadius      cm from eyeball rotation centre to iris centre
   * @param opts.kappaDeg       [horizontal, vertical] angle between visual and optical axis
   * @param opts.noisePx        landmark jitter (px) for face points
   * @param opts.irisNoisePx    landmark jitter (px) for iris points
   * @param opts.noiseCorr      frame-to-frame correlation of the jitter (0 = white noise)
   * @param opts.blinkRate      blinks per second
   */
  constructor(opts = {}) {
    Object.assign(this, {
      width: 1280, height: 720, hfovDeg: 62, eyeRadius: 1.0, kappaDeg: [5, 1.5],
      noisePx: 0.5, irisNoisePx: 0.35, noiseCorr: 0.6, blinkRate: 0.25, seed: 1,
    }, opts);
    this.f = this.width / 2 / Math.tan((this.hfovDeg / 2) * DEG);
    this.rng = makeRng(this.seed);
    this.noise = FACE_TEMPLATE.map(() => [0, 0, 0]);
    this.blinkUntil = -1;
    // Eyeball centres in the head frame: behind the resting iris along +z.
    this.eyeCentres = {};
    for (const [k, e] of Object.entries(EYES)) this.eyeCentres[k] = add(FACE_TEMPLATE[e.iris[0]], [0, 0, this.eyeRadius]);
  }

  /**
   * Render one frame.
   * @param head  { yaw, pitch, roll (degrees), x, y, z (cm, position of the head origin) }
   * @param gaze  [x, y, z] point the eyes look at, camera coordinates in cm
   * @param t     time in seconds (for blinks)
   * @returns landmarks [{x, y, z}] normalised like MediaPipe, plus `truth` for tests
   */
  render(head, gaze, t = 0) {
    const R = eulerToMatrix(head.yaw * DEG, head.pitch * DEG, head.roll * DEG);
    const T = [head.x, head.y, head.z];
    const pts = FACE_TEMPLATE.map(p => p.slice());
    const blinking = this.updateBlink(t);

    for (const [k, eye] of Object.entries(EYES)) {
      const C = this.eyeCentres[k];
      const Ccam = add(matVec(R, C), T);
      // Visual axis: eyeball centre -> target. Convert to the head frame, then add kappa
      // (the optical axis is rotated temporally and slightly up from the visual axis).
      const visHead = matVec(transpose3(R), normalize(sub(gaze, Ccam)));
      const kap = matMul(axisAngle([0, 1, 0], -eye.temporal * this.kappaDeg[0] * DEG), axisAngle([1, 0, 0], this.kappaDeg[1] * DEG));
      const optHead = matVec(kap, visHead);
      const Q = rotationBetween([0, 0, -1], optHead);
      for (const i of eye.iris) pts[i] = add(C, matVec(Q, sub(FACE_TEMPLATE[i], C)));
      // Lids follow vertical eye movement; during a blink the upper lid drops to the lower.
      const dy = pts[eye.iris[0]][1] - FACE_TEMPLATE[eye.iris[0]][1];
      eye.upper.forEach((i, j) => {
        pts[i] = add(FACE_TEMPLATE[i], [0, 0.8 * dy, 0]);
        if (blinking) pts[i] = add(FACE_TEMPLATE[eye.lower[j]], [0, 0.8 * dy - 0.05, -0.05]);
      });
      for (const i of eye.lower) pts[i] = add(FACE_TEMPLATE[i], [0, 0.35 * dy, 0]);
    }

    // Head pose + perspective projection.
    const Zc = T[2];
    const out = pts.map((p, i) => {
      const P = add(matVec(R, p), T);
      const u = (this.f * P[0]) / P[2] + this.width / 2;
      const v = (this.f * P[1]) / P[2] + this.height / 2;
      const zImg = ((P[2] - Zc) * this.f) / Zc; // MediaPipe-style relative depth, in px
      // Temporally correlated jitter (AR(1)), larger for the irises and for depth.
      const sd = i >= 468 ? this.irisNoisePx : this.noisePx;
      const n = this.noise[i], rho = this.noiseCorr, k = Math.sqrt(1 - rho * rho);
      n[0] = rho * n[0] + k * sd * this.rng.gauss();
      n[1] = rho * n[1] + k * sd * this.rng.gauss();
      n[2] = rho * n[2] + k * 3 * sd * this.rng.gauss();
      let du = n[0], dv = n[1];
      if (blinking && i >= 468) { du += 3 * this.rng.gauss(); dv += 3 + 2 * this.rng.gauss(); }
      return { x: (u + du) / this.width, y: (v + dv) / this.height, z: (zImg + n[2]) / this.width };
    });
    out.truth = { R, T, blinking };
    return out;
  }

  updateBlink(t) {
    if (t < this.blinkUntil) return true;
    if (this.blinkRate > 0 && this.rng.uniform() < this.blinkRate / 30) {
      this.blinkUntil = t + 0.15;
      return true;
    }
    return false;
  }
}
