// The gaze model: landmarks -> point on the page, robust to head movement.
//
//  1. Head pose (headpose.js): rotation R and the 3-D position E of the point between the eyes.
//  2. Eye-in-head features (features.js): where the irises sit in the eye openings.
//  3. A calibrated linear map from those features to a gaze DIRECTION in the head's frame:
//        d_head = (s_x, s_y, -1),   (s_x, s_y) = M · φ(u, v, open)        [ridge regression]
//  4. Geometry: rotate into camera space, d = R·d_head, and cast a ray from E until it hits the
//     screen plane z = 0:   P = E + (E_z / -d_z) · d.   Convert P (cm) to page pixels.
//
// Version 1 regressed screen pixels directly on eye AND head features. With the head still
// during calibration the head features barely varied, so standardising them divided by a tiny
// spread — any later head movement became a huge, meaningless input. Here head movement is
// handled by geometry, and the regression only ever sees eye features.

import { HeadPose } from "./headpose.js";
import { eyeFeatures3D } from "./features.js";
import { expand, fitRidge, predictRow, trimOutliers, groupByTarget, selectLambda, median } from "./calibration.js";
import { sub, matVec, transpose3 } from "./geometry.js";

export class GazeTracker {
  /**
   * @param video   { width, height } of the camera frames
   * @param screen  a Screen (screen.js) describing the physical display
   * @param offset  () => {x, y}: where the page viewport sits on the screen, in px
   */
  constructor({ video, screen, offset = () => ({ x: 0, y: 0 }), hfovDeg = 60 }) {
    Object.assign(this, { video, screen, offset });
    this.head = new HeadPose({ ...video, hfovDeg });
    this.samples = [];
    this.model = null;
    this.last = null;
  }

  /** Page px -> camera-space point (cm) on the screen plane. */
  pageToCamera(p) {
    const o = this.offset();
    return this.screen.toCamera({ x: p.x + o.x, y: p.y + o.y });
  }

  /** Camera-space point on the screen plane -> page px. */
  cameraToPage(P) {
    const s = this.screen.toScreen(P), o = this.offset();
    return { x: s.x - o.x, y: s.y - o.y };
  }

  /** Record one calibration frame. `target` is in page px. */
  addCalibrationFrame(landmarks, target, targetIndex) {
    if (landmarks) this.samples.push({ landmarks, target, targetIndex, weight: 1 });
  }

  /** Turn a raw sample into regression data: eye features + the gaze slopes that hit the target. */
  prepare(s) {
    const pose = this.head.estimate(s.landmarks);
    const eye = eyeFeatures3D(s.landmarks, this.head, pose);
    const G = this.pageToCamera(s.target);
    const dHead = matVec(transpose3(pose.R), sub(G, pose.eye)); // target direction in the head frame
    return { ...s, features: eye.f, slopes: [dHead[0] / -dHead[2], dHead[1] / -dHead[2]], pose };
  }

  /** Fit slopes = M·φ(features) by weighted ridge regression. */
  static fit(samples, lambda) {
    return fitRidge(samples.map(s => expand(s.features)), samples.map(s => s.slopes), lambda, samples.map(s => s.weight ?? 1));
  }

  /** Gaze point in page px from features + head pose, for a fitted model. */
  project(model, features, pose) {
    const [sx, sy] = predictRow(model, expand(features));
    const d = matVec(pose.R, [sx, sy, -1]);
    if (d[2] >= -1e-6) return null; // looking away from the screen plane
    const k = pose.eye[2] / -d[2];
    return this.cameraToPage([pose.eye[0] + k * d[0], pose.eye[1] + k * d[1]]);
  }

  /**
   * Fit everything from the recorded calibration frames.
   * Returns { lambda, cv: { meanError, perTarget }, samplesUsed }.
   */
  calibrate() {
    if (new Set(this.samples.map(s => s.targetIndex)).size < 5) throw new Error("Need samples from at least 5 dots");
    this.head.setReference(this.samples.map(s => s.landmarks));
    let prepared = this.samples.map(s => this.prepare(s));
    this.openThreshold = 0.5 * median(prepared.map(s => s.features[2]));
    prepared = prepared.filter(s => s.features[2] > this.openThreshold);                  // blinks
    const groups = groupByTarget(prepared).map(g => trimOutliers(g, 3, [0, 1]));          // saccades
    const fit = GazeTracker.fit;
    const predictXY = (m, s) => this.project(m, s.features, s.pose);
    const { model, lambda, cv } = selectLambda(groups, fit, predictXY);
    Object.assign(this, { model, lambda, cv, prepared: groups.flat() });
    this.reference = { eye: medianPoint(this.prepared.map(s => s.pose.eye)) };
    this.head.resetTracking();
    return { lambda, cv, samplesUsed: this.prepared.length };
  }

  /**
   * Add a known (landmarks, page point) pair after calibration — e.g. the user clicked where
   * they were looking — and refit. Recent corrections get a higher weight.
   */
  addCorrection(landmarks, target, weight = 3) {
    if (!this.model || !landmarks) return false;
    const s = this.prepare({ landmarks, target, targetIndex: -1, weight });
    if (s.features[2] <= this.openThreshold) return false;
    this.prepared.push(s);
    this.model = GazeTracker.fit(this.prepared, this.lambda);
    return true;
  }

  /**
   * Shift-only drift correction: the user looks at one known point; we nudge the model's
   * intercepts so that point comes out right (fixes small head shifts / slipping glasses).
   */
  correctDrift(frames, target) {
    const G = this.pageToCamera(target);
    const diffs = [];
    for (const lm of frames) {
      const pose = this.head.estimate(lm);
      if (pose.rmsPx > 6) continue;
      const eye = eyeFeatures3D(lm, this.head, pose);
      if (eye.f[2] <= this.openThreshold) continue;                 // skip blinks
      const dHead = matVec(transpose3(pose.R), sub(G, pose.eye));
      const want = [dHead[0] / -dHead[2], dHead[1] / -dHead[2]];
      const have = predictRow(this.model, expand(eye.f));
      diffs.push([want[0] - have[0], want[1] - have[1]]);
    }
    if (diffs.length < 5) return false;
    // Median, so a stray frame (saccade, half-blink) can't drag the correction around.
    const shift = [0, 1].map(k => median(diffs.map(d => d[k])));
    if (Math.hypot(shift[0], shift[1]) > 0.12) return false;         // > ~7°: they probably weren't looking at the dot
    this.model.outputs.forEach((o, k) => (o.b += shift[k]));
    this.driftShift = shift;
    return true;
  }

  /**
   * Predict for one frame. Returns { x, y, valid, reason, pose, features }.
   * Invalid frames (blink, face lost) repeat the last good point with valid = false.
   */
  predict(landmarks) {
    if (!landmarks) {
      this.head.resetTracking();
      return { ...(this.last ?? { x: NaN, y: NaN }), valid: false, reason: "no face" };
    }
    const pose = this.head.estimate(landmarks);
    const eye = eyeFeatures3D(landmarks, this.head, pose);
    if (eye.f[2] <= this.openThreshold) return { ...(this.last ?? { x: NaN, y: NaN }), valid: false, reason: "blink", pose };
    if (pose.rmsPx > 6) { this.head.resetTracking(); return { ...(this.last ?? { x: NaN, y: NaN }), valid: false, reason: "tracking", pose }; }
    const p = this.project(this.model, eye.f, pose);
    if (!p) return { ...(this.last ?? { x: NaN, y: NaN }), valid: false, reason: "away", pose };
    this.last = p;
    return { ...p, valid: true, pose, features: eye.f };
  }

  /**
   * How far the head has moved from where it was during calibration.
   * level: 0 = fine, 1 = getting far (accuracy will drop), 2 = too far.
   */
  headStatus(pose) {
    const ref = this.reference.eye;
    const dx = pose.eye[0] - ref[0], dy = pose.eye[1] - ref[1];
    const dz = (pose.eye[2] - ref[2]) / ref[2];          // fraction closer/further
    const score = Math.max(Math.abs(dx) / 6, Math.abs(dy) / 5, Math.abs(dz) / 0.2, Math.abs(pose.yaw) / 18, Math.abs(pose.pitch) / 14);
    return { dx, dy, dz, yaw: pose.yaw, pitch: pose.pitch, score, level: score < 1 ? 0 : score < 1.6 ? 1 : 2 };
  }
}

function medianPoint(pts) {
  return [0, 1, 2].map(k => median(pts.map(p => p[k])));
}
