import { test } from "node:test";
import assert from "node:assert/strict";
import {
  absoluteOrientation, eulerToMatrix, matrixToEuler, matVec, rotationBetween, normalize, jacobiEigen,
  rotationAngle, axisAngle, add, scale, transpose3, matMul,
} from "../src/geometry.js";

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test("Euler angles round-trip", () => {
  const e = matrixToEuler(eulerToMatrix(0.3, -0.2, 0.1));
  close(e.yaw, 0.3); close(e.pitch, -0.2); close(e.roll, 0.1);
});

test("rotation matrices are orthonormal", () => {
  const R = eulerToMatrix(0.4, 0.3, -0.7);
  const I = matMul(R, transpose3(R));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) close(I[i][j], i === j ? 1 : 0);
});

test("rotationBetween maps a onto b", () => {
  const a = normalize([0.2, -0.5, 1]), b = normalize([-0.7, 0.1, 0.3]);
  const v = matVec(rotationBetween(a, b), a);
  v.forEach((x, i) => close(x, b[i]));
  // antiparallel edge case
  const w = matVec(rotationBetween([0, 0, 1], [0, 0, -1]), [0, 0, 1]);
  close(w[2], -1);
});

test("Jacobi finds the eigenvalues of a symmetric matrix", () => {
  const { values } = jacobiEigen([[2, 1, 0], [1, 2, 0], [0, 0, 5]]);
  const s = values.sort((a, b) => a - b);
  close(s[0], 1, 1e-9); close(s[1], 3, 1e-9); close(s[2], 5, 1e-9);
});

test("Horn's method recovers a known similarity transform exactly", () => {
  const A = [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 1], [-2, 0.5, 1]];
  const R = eulerToMatrix(0.5, -0.3, 0.2), s = 1.7, t = [3, -1, 10];
  const B = A.map(p => add(scale(matVec(R, p), s), t));
  const fit = absoluteOrientation(A, B);
  close(fit.s, s, 1e-9);
  fit.t.forEach((v, i) => close(v, t[i], 1e-9));
  assert.ok(rotationAngle(matMul(fit.R, transpose3(R))) < 1e-7);
  assert.ok(fit.rms < 1e-9);
});

test("axisAngle: a quarter turn about z", () => {
  const v = matVec(axisAngle([0, 0, 1], Math.PI / 2), [1, 0, 0]);
  close(v[0], 0); close(v[1], 1);
});
