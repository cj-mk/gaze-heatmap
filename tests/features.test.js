import { test } from "node:test";
import assert from "node:assert/strict";
import { extractFeatures, eyeCoords, LM, FEATURE_NAMES } from "../src/features.js";

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

// A synthetic face: two horizontal eyes, irises centred, nose below the eye midpoint.
function face({ irisDx = 0, irisDy = 0, noseDx = 0 } = {}) {
  const P = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  const set = (i, x, y) => (P[i] = { x, y, z: 0 });
  const eye = (e, cx) => {
    set(e.corner1, cx - 0.05, 0.4);
    set(e.corner2, cx + 0.05, 0.4);
    set(e.top, cx, 0.39);
    set(e.bottom, cx, 0.41);
    set(e.iris, cx + irisDx, 0.4 + irisDy);
  };
  eye(LM.imageLeftEye, 0.4);
  eye(LM.imageRightEye, 0.6);
  set(LM.noseTip, 0.5 + noseDx, 0.5);
  return P;
}

test("feature vector has the documented length", () => {
  assert.equal(extractFeatures(face(), 1).length, FEATURE_NAMES.length);
});

test("centred irises give u = v = 0", () => {
  const [u, v] = extractFeatures(face(), 1);
  close(u, 0);
  close(v, 0);
});

test("both eyes agree on the sign of horizontal gaze", () => {
  const P = face({ irisDx: 0.01 });
  const L = eyeCoords(P, LM.imageLeftEye), R = eyeCoords(P, LM.imageRightEye);
  close(L.u, 0.1); // 0.01 shift / 0.1 eye width
  close(R.u, 0.1);
});

test("looking down gives positive v", () => {
  const [, v] = extractFeatures(face({ irisDy: 0.005 }), 1);
  close(v, 0.05);
});

test("lid aperture and scale are measured in eye widths / image units", () => {
  const f = extractFeatures(face(), 1);
  close(f[2], 0.2); // 0.02 lid gap / 0.1 width
  close(f[7], 0.2); // inter-ocular distance
});

test("aspect ratio rescales x so distances are isotropic", () => {
  const f1 = extractFeatures(face(), 1), f2 = extractFeatures(face(), 2);
  close(f2[7], 2 * f1[7]);
  close(f2[1], f1[1]); // eye-relative features don't change... u,v are ratios
});

test("turning the head moves the yaw proxy", () => {
  const yaw = extractFeatures(face({ noseDx: 0.02 }), 1)[5];
  close(yaw, 0.1);
});

test("missing landmarks give null", () => {
  assert.equal(extractFeatures([], 1), null);
  assert.equal(extractFeatures(undefined, 1), null);
});
