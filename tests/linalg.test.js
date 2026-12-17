import { test } from "node:test";
import assert from "node:assert/strict";
import { cholesky, solveSPD, gram, atv, transpose } from "../src/linalg.js";

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test("cholesky reconstructs the matrix", () => {
  const M = [[4, 2, 0.4], [2, 5, 1], [0.4, 1, 3]];
  const L = cholesky(M);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += L[i][k] * L[j][k];
      close(s, M[i][j]);
    }
});

test("solveSPD solves a hand-checked system", () => {
  // [[2,1],[1,3]] x = [3,5]  ->  x = [0.8, 1.4]
  const x = solveSPD([[2, 1], [1, 3]], [3, 5]);
  close(x[0], 0.8);
  close(x[1], 1.4);
});

test("cholesky rejects non-positive-definite matrices", () => {
  assert.throws(() => cholesky([[1, 2], [2, 1]]));
});

test("gram and atv agree with explicit transpose products", () => {
  const A = [[1, 2], [3, 4], [5, 6]];
  const At = transpose(A);
  assert.deepEqual(gram(A), [[35, 44], [44, 56]]);
  assert.deepEqual(atv(A, [1, 0, -1]), [At[0][0] - At[0][2], At[1][0] - At[1][2]]);
});
