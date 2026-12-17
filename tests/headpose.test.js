import { test } from "node:test";
import assert from "node:assert/strict";
import { FaceSimulator } from "../src/simulator.js";
import { HeadPose } from "../src/headpose.js";

const rest = { yaw: 0, pitch: 0, roll: 0, x: 0, y: 7, z: 60 };
function setup(noise = 0) {
  const sim = new FaceSimulator({ noisePx: noise, irisNoisePx: noise, blinkRate: 0, hfovDeg: 62 });
  const hp = new HeadPose({ width: sim.width, height: sim.height, hfovDeg: 60 }); // deliberately wrong FOV
  hp.setReference(Array.from({ length: 20 }, (_, k) => sim.render(rest, [0, 7, 0], k / 30)));
  const est = h => { let e; for (let k = 0; k < 4; k++) e = hp.estimate(sim.render(h, [0, 7, 0], k / 30)); return e; };
  return { est };
}

test("PnP recovers head rotation to a fraction of a degree", () => {
  const { est } = setup();
  for (const h of [{ yaw: 15 }, { pitch: -10 }, { roll: 8 }, { yaw: -10, pitch: 6, roll: -4 }]) {
    const e = est({ ...rest, ...h });
    for (const k of ["yaw", "pitch", "roll"]) assert.ok(Math.abs(e[k] - (h[k] ?? 0)) < 0.5, `${k}: ${e[k]} vs ${h[k] ?? 0}`);
  }
});

test("sliding sideways is NOT mistaken for turning (perspective handled)", () => {
  const { est } = setup();
  const e = est({ ...rest, x: 10 });
  assert.ok(Math.abs(e.yaw) < 0.5, `phantom yaw ${e.yaw}`);
});

test("depth changes are tracked proportionally", () => {
  const { est } = setup();
  const near = est({ ...rest, z: 50 }).eye[2], far = est({ ...rest, z: 75 }).eye[2], mid = est(rest).eye[2];
  // The absolute scale depends on the assumed eye span / FOV, but ratios are right.
  assert.ok(Math.abs(far / mid - (75 / 60)) < 0.02);
  assert.ok(Math.abs(near / mid - (50 / 60)) < 0.02);
});

test("PnP stays accurate with landmark jitter", () => {
  const { est } = setup(0.8);
  const e = est({ ...rest, yaw: 10 });
  assert.ok(Math.abs(e.yaw - 10) < 1.5);
});
