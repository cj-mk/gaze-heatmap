import { test } from "node:test";
import assert from "node:assert/strict";
import { eyeFeatures, eyeCoords, eyeFeatures3D, LM, FEATURE_NAMES } from "../src/features.js";
import { FaceSimulator } from "../src/simulator.js";
import { HeadPose } from "../src/headpose.js";

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

// A flat synthetic face: two horizontal eyes, irises (all 5 points) centred.
function face({ irisDx = 0, irisDy = 0 } = {}) {
  const P = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  const set = (i, x, y) => (P[i] = { x, y, z: 0 });
  const eye = (e, cx) => {
    set(e.corner1, cx - 0.05, 0.4);
    set(e.corner2, cx + 0.05, 0.4);
    set(e.top, cx, 0.39);
    set(e.bottom, cx, 0.41);
    const [c, ...rim] = e.iris;
    set(c, cx + irisDx, 0.4 + irisDy);
    rim.forEach((i, k) => set(i, cx + irisDx + 0.01 * Math.cos((k * Math.PI) / 2), 0.4 + irisDy + 0.01 * Math.sin((k * Math.PI) / 2)));
  };
  eye(LM.imageLeftEye, 0.4);
  eye(LM.imageRightEye, 0.6);
  return P;
}

test("2-D features: centred irises give u = v = 0, and a feature per name", () => {
  const r = eyeFeatures(face(), 1, 1);
  assert.equal(r.f.length, FEATURE_NAMES.length);
  close(r.f[0], 0);
  close(r.f[1], 0);
});

test("2-D features: both eyes agree on the sign of horizontal gaze", () => {
  const P = face({ irisDx: 0.01 }).map(p => ({ x: p.x, y: p.y }));
  close(eyeCoords(P, LM.imageLeftEye).u, 0.1);
  close(eyeCoords(P, LM.imageRightEye).u, 0.1);
});

test("2-D features: looking down gives positive v; lid aperture in eye widths", () => {
  const r = eyeFeatures(face({ irisDy: 0.005 }), 1, 1);
  close(r.f[1], 0.05);
  close(r.f[2], 0.2);
});

test("missing landmarks give null", () => {
  assert.equal(eyeFeatures([], 1, 1), null);
  assert.equal(eyeFeatures(undefined, 1, 1), null);
});

// The key property: if the eyes keep pointing the same way RELATIVE TO THE HEAD, the 3-D
// features shouldn't change when the head turns or moves — but the 2-D ones do (parallax).
test("3-D features are invariant to head movement; 2-D features are not", () => {
  const sim = new FaceSimulator({ noisePx: 0, irisNoisePx: 0, blinkRate: 0 });
  const hp = new HeadPose({ width: sim.width, height: sim.height });
  const rest = { yaw: 0, pitch: 0, roll: 0, x: 0, y: 7, z: 60 };
  hp.setReference(Array.from({ length: 10 }, () => sim.render(rest, [0, 7, 0])));
  // Eyes look straight ahead out of the head: target = a point fixed in the head's frame.
  const lookAhead = h => {
    const r = Math.PI / 180, yaw = h.yaw * r;
    return [h.x - 60 * Math.sin(yaw), h.y, h.z - 60 * Math.cos(yaw)];
  };
  const feats = h => {
    const lm = sim.render(h, lookAhead(h));
    for (let k = 0; k < 3; k++) hp.estimate(lm);
    return { f3: eyeFeatures3D(lm, hp, hp.estimate(lm)).f, f2: eyeFeatures(lm, sim.width, sim.height).f };
  };
  const a = feats(rest), b = feats({ ...rest, yaw: 12, x: 4 });
  assert.ok(Math.abs(a.f3[0] - b.f3[0]) < 0.004, `3-D u moved by ${a.f3[0] - b.f3[0]}`);
  assert.ok(Math.abs(a.f2[0] - b.f2[0]) > 0.01, `2-D u only moved by ${a.f2[0] - b.f2[0]}`);
});
