// Head pose from face landmarks by Perspective-n-Point (PnP).
//
// During calibration we average many frames to build a 3-D model of the user's own face
// (in cm, in the camera frame at that moment). For every later frame we find the rotation R
// and translation T that best explain the observed 2-D landmarks when that model is projected
// through a pinhole camera:  minimise  Σ || project(R·Mᵢ + T) − observedᵢ ||².
// That is a small non-linear least-squares problem (6 unknowns), solved with Gauss–Newton.
//
// Why not just align the landmark clouds directly? Under perspective, a head that only SLIDES
// sideways looks slightly TURNED to the camera; a perspective model separates the two.

import { add, sub, scale, matVec, matMul, axisAngle, norm, IDENTITY, matrixToEuler } from "./geometry.js";
import { solveSPD } from "./linalg.js";

/** Landmarks that move with the skull but not with expressions, blinks or eye movements. */
export const RIGID = [
  1, 2, 4, 5, 6, 8, 9, 10, 19, 94, 151, 168, 195, 197, // midline: forehead, nose bridge, nose
  33, 133, 263, 362,                                     // eye corners
  21, 54, 67, 103, 109, 251, 284, 297, 332, 338,         // upper forehead / temples
  93, 116, 127, 139, 162, 234, 323, 345, 356, 368, 389, 454, // cheekbones / face sides
  50, 280, 98, 327, 129, 358,                            // cheeks beside the nose
];
const EYE_CORNERS = [33, 133, 362, 263];
const DEG = 180 / Math.PI;

const skew = ([x, y, z]) => [[0, -z, y], [z, 0, -x], [-y, x, 0]];

export class HeadPose {
  /**
   * @param width,height  video size in px
   * @param hfovDeg       assumed horizontal field of view (laptop webcams are ~55–75°;
   *                      errors here mostly cancel out, see README)
   * @param eyeSpanCm     assumed distance between the two eye centres (adult average ~6.3 cm)
   */
  constructor({ width, height, hfovDeg = 60, eyeSpanCm = 6.3 }) {
    Object.assign(this, { width, height, eyeSpanCm });
    this.f = width / 2 / Math.tan(((hfovDeg / 2) * Math.PI) / 180);
    this.model = null;
  }

  /** Landmarks -> pixel coordinates [u, v, zPx]. */
  pixels(landmarks) {
    return landmarks.map(p => [p.x * this.width, p.y * this.height, p.z * this.width]);
  }

  /**
   * Build the face model from frames where the head was roughly still (e.g. calibration).
   * Depth comes from the eye span: Z = f · eyeSpanCm / eyeSpanPx.
   */
  setReference(frames) {
    const n = frames.length, L = frames[0].length;
    const mean = Array.from({ length: L }, () => [0, 0, 0]);
    for (const lm of frames) this.pixels(lm).forEach((p, i) => { mean[i][0] += p[0] / n; mean[i][1] += p[1] / n; mean[i][2] += p[2] / n; });
    const mid = idx => idx.reduce((a, i) => add(a, scale(mean[i], 1 / idx.length)), [0, 0, 0]);
    const spanPx = norm(sub(mid([33, 133]), mid([362, 263])));
    const Z0 = (this.f * this.eyeSpanCm) / spanPx;
    const cx = this.width / 2, cy = this.height / 2;
    // Back-project every landmark: MediaPipe's z is depth relative to the face, in px.
    const pts = mean.map(([u, v, z]) => {
      const Z = Z0 + (z * Z0) / this.f;
      return [((u - cx) * Z) / this.f, ((v - cy) * Z) / this.f, Z];
    });
    const centroid = RIGID.reduce((a, i) => add(a, scale(pts[i], 1 / RIGID.length)), [0, 0, 0]);
    this.model = pts.map(p => sub(p, centroid));                  // model frame: centred on the face
    this.eyeMidModel = EYE_CORNERS.reduce((a, i) => add(a, scale(this.model[i], 1 / 4)), [0, 0, 0]);
    this.refPose = { R: IDENTITY, T: centroid };
    this.last = { R: IDENTITY, T: centroid };
    return this.refPose;
  }

  /** Project a camera-space point to pixels. */
  project(P) {
    return [(this.f * P[0]) / P[2] + this.width / 2, (this.f * P[1]) / P[2] + this.height / 2];
  }

  /**
   * Estimate pose for one frame. Returns { R, T, eye, yaw, pitch, roll, rmsPx } where
   * R, T map model -> camera (R is relative to the calibration pose), and `eye` is the
   * midpoint between the eyes in camera space (cm).
   */
  estimate(landmarks, iterations = 6) {
    if (!this.model) throw new Error("setReference first");
    const obs = landmarks.map(p => [p.x * this.width, p.y * this.height]);
    let { R, T } = this.last;
    let rms = 0;
    for (let it = 0; it < iterations; it++) {
      const JTJ = Array.from({ length: 6 }, () => new Array(6).fill(0));
      const JTr = new Array(6).fill(0);
      let sq = 0;
      for (const i of RIGID) {
        const RM = matVec(R, this.model[i]);
        const P = add(RM, T);
        const iz = 1 / P[2];
        const r = [(this.f * P[0]) * iz + this.width / 2 - obs[i][0], (this.f * P[1]) * iz + this.height / 2 - obs[i][1]];
        sq += r[0] * r[0] + r[1] * r[1];
        // d(projection)/dP
        const dU = [this.f * iz, 0, -this.f * P[0] * iz * iz];
        const dV = [0, this.f * iz, -this.f * P[1] * iz * iz];
        // dP/d(rotation perturbation δ) = -[RM]×,  dP/dT = I
        const S = skew(RM);
        const rows = [dU, dV].map(d => [
          -(d[0] * S[0][0] + d[1] * S[1][0] + d[2] * S[2][0]),
          -(d[0] * S[0][1] + d[1] * S[1][1] + d[2] * S[2][1]),
          -(d[0] * S[0][2] + d[1] * S[1][2] + d[2] * S[2][2]),
          d[0], d[1], d[2],
        ]);
        rows.forEach((J, k) => {
          for (let a = 0; a < 6; a++) {
            JTr[a] += J[a] * r[k];
            for (let b = 0; b < 6; b++) JTJ[a][b] += J[a] * J[b];
          }
        });
      }
      rms = Math.sqrt(sq / RIGID.length);
      for (let a = 0; a < 6; a++) JTJ[a][a] *= 1 + 1e-6; // tiny damping (Levenberg) for safety
      const delta = solveSPD(JTJ, JTr.map(v => -v));
      const dRot = delta.slice(0, 3), dT = delta.slice(3);
      const ang = norm(dRot);
      if (ang > 1e-12) R = matMul(axisAngle(dRot, ang), R);
      T = add(T, dT);
      if (ang < 1e-7 && norm(dT) < 1e-6) break;
    }
    if (!isFinite(T[2]) || T[2] <= 0) ({ R, T } = this.refPose); // diverged: reset
    this.last = { R, T };
    const e = matrixToEuler(R);
    return {
      R, T, rmsPx: rms,
      eye: add(matVec(R, this.eyeMidModel), T),
      yaw: e.yaw * DEG, pitch: e.pitch * DEG, roll: e.roll * DEG,
    };
  }

  /** Reset tracking to the calibration pose (e.g. after the face was lost). */
  resetTracking() {
    if (this.refPose) this.last = { ...this.refPose };
  }
}
