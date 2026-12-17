import { test } from "node:test";
import assert from "node:assert/strict";
import { FaceSimulator } from "../src/simulator.js";
import { Screen } from "../src/screen.js";
import { GazeTracker } from "../src/gazemodel.js";
import { calibrationTargets } from "../src/calibration.js";

// End-to-end on the simulator: calibrate like the app does, then test new points.
const screen = new Screen({ cssWidth: 1440, cssHeight: 900, diagonalInches: 13.3 });
const rest = { yaw: 0, pitch: 0, roll: 0, x: 0, y: 7, z: 60 };

function calibrated(seed = 2, simOpts = {}) {
  const sim = new FaceSimulator({ seed, blinkRate: 0.3, hfovDeg: 64, ...simOpts });
  const tracker = new GazeTracker({ video: { width: sim.width, height: sim.height }, screen });
  let t = 0;
  const look = (head, target) => sim.render(head, screen.toCamera(target), (t += 1 / 30));
  const targets = calibrationTargets(1440, 900);
  targets.forEach((target, i) => {
    for (let k = 0; k < 15; k++) look(rest, target);
    for (let k = 0; k < 36; k++) tracker.addCalibrationFrame(look(rest, target), target, i);
  });
  const report = tracker.calibrate();
  /** Mean predicted point over ~1 s of looking at `target` with head pose `head`. */
  const fixate = (target, head = rest) => {
    const ps = [];
    for (let k = 0; k < 30; k++) { const p = tracker.predict(look(head, target)); if (p.valid) ps.push(p); }
    return { x: ps.reduce((a, p) => a + p.x, 0) / ps.length, y: ps.reduce((a, p) => a + p.y, 0) / ps.length, n: ps.length };
  };
  return { tracker, report, fixate, look };
}

const err = (p, t) => Math.hypot(p.x - t.x, p.y - t.y);
const tests = [{ x: 300, y: 200 }, { x: 1100, y: 650 }, { x: 700, y: 450 }, { x: 200, y: 800 }];

test("calibration reports a sensible cross-validated error", () => {
  const { report } = calibrated();
  assert.ok(report.cv.meanError < 60, `CV ${report.cv.meanError}`);
  assert.ok(report.samplesUsed > 300);
});

test("accurate at new points with the head where it was", () => {
  const { fixate } = calibrated();
  const e = tests.map(t => err(fixate(t), t));
  assert.ok(Math.max(...e) < 70, `errors ${e.map(Math.round)}`);
});

test("robust to leaning back, sliding and turning (the v1 failure)", () => {
  const { fixate } = calibrated();
  for (const move of [{ z: 10 }, { z: -8 }, { x: 5 }, { yaw: 10 }, { pitch: -8 }]) {
    const head = { ...rest };
    for (const [k, v] of Object.entries(move)) head[k] += v; // offsets from the calibration pose
    const e = tests.map(t => err(fixate(t, head), t));
    const mean = e.reduce((a, b) => a + b, 0) / e.length;
    assert.ok(mean < 90, `${JSON.stringify(move)}: mean error ${Math.round(mean)}px`);
  }
});

test("blinks are rejected instead of producing wild points", () => {
  const { tracker, look } = calibrated(3, { blinkRate: 0 });
  const sim2 = new FaceSimulator({ seed: 3, blinkRate: 0 });
  sim2.blinkUntil = 1e9; // permanently mid-blink
  const lm = sim2.render(rest, screen.toCamera({ x: 700, y: 450 }), 0);
  look(rest, { x: 700, y: 450 });
  const p = tracker.predict(lm);
  assert.equal(p.valid, false);
  assert.equal(p.reason, "blink");
});

test("no face -> invalid, and tracking recovers afterwards", () => {
  const { tracker, fixate } = calibrated();
  assert.equal(tracker.predict(null).valid, false);
  const t = { x: 700, y: 450 };
  assert.ok(err(fixate(t), t) < 70);
});

test("a click correction moves predictions towards the clicked point", () => {
  const { tracker, look } = calibrated(4);
  const target = { x: 1300, y: 120 };
  const before = tracker.predict(look(rest, target));
  for (let k = 0; k < 10; k++) tracker.addCorrection(look(rest, target), target);
  const ps = Array.from({ length: 20 }, () => tracker.predict(look(rest, target))).filter(p => p.valid);
  const after = { x: ps.reduce((a, p) => a + p.x, 0) / ps.length, y: ps.reduce((a, p) => a + p.y, 0) / ps.length };
  assert.ok(err(after, target) <= err(before, target) + 10);
});

test("head status flags large movements", () => {
  const { tracker, look } = calibrated();
  const near = tracker.predict(look(rest, { x: 700, y: 400 }));
  assert.equal(tracker.headStatus(near.pose).level, 0);
  let far;
  for (let k = 0; k < 5; k++) far = tracker.predict(look({ ...rest, z: 90, x: 12 }, { x: 700, y: 400 }));
  assert.equal(tracker.headStatus(far.pose).level, 2);
});

test("drift correction fixes a shift and ignores blink frames", () => {
  const { tracker, look, fixate } = calibrated(5);
  const target = { x: 720, y: 450 };
  // Simulate drift: nudge the model's intercepts (≈ 3° to the right).
  tracker.model.outputs[0].b += 0.05;
  const drifted = err(fixate(target), target);
  const frames = Array.from({ length: 25 }, () => look(rest, target));
  const blink = new FaceSimulator({ seed: 9, blinkRate: 0 });
  blink.blinkUntil = 1e9;
  frames.push(blink.render(rest, screen.toCamera(target), 0)); // last frame is a blink
  assert.equal(tracker.correctDrift(frames, target), true);
  const fixed = err(fixate(target), target);
  assert.ok(drifted > 80 && fixed < 40, `drifted ${Math.round(drifted)} -> fixed ${Math.round(fixed)}`);
});

test("drift correction refuses an implausibly large shift", () => {
  const { tracker, look } = calibrated(6);
  const frames = Array.from({ length: 25 }, () => look(rest, { x: 100, y: 100 }));
  assert.equal(tracker.correctDrift(frames, { x: 1400, y: 880 }), false); // looked far from the dot
});
