// Small dense linear-algebra helpers. Matrices are arrays of rows (number[][]).
// Everything here is pure and has no DOM dependencies, so it runs in Node tests.

/** Transpose of A. */
export function transpose(A) {
  return A[0].map((_, j) => A.map(row => row[j]));
}

/** A^T A (Gram matrix) without forming A^T explicitly. */
export function gram(A) {
  const p = A[0].length;
  const G = Array.from({ length: p }, () => new Array(p).fill(0));
  for (const row of A) {
    for (let i = 0; i < p; i++) {
      const ri = row[i];
      for (let j = i; j < p; j++) G[i][j] += ri * row[j];
    }
  }
  for (let i = 0; i < p; i++) for (let j = 0; j < i; j++) G[i][j] = G[j][i];
  return G;
}

/** A^T y. */
export function atv(A, y) {
  const p = A[0].length;
  const out = new Array(p).fill(0);
  A.forEach((row, n) => {
    for (let i = 0; i < p; i++) out[i] += row[i] * y[n];
  });
  return out;
}

/** Dot product. */
export function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Cholesky factorisation of a symmetric positive-definite matrix M = L L^T.
 * Returns the lower-triangular L. Throws if M is not positive definite.
 */
export function cholesky(M) {
  const n = M.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = M[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (s <= 0) throw new Error("Matrix is not positive definite");
        L[i][i] = Math.sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  return L;
}

/** Solve M x = b for symmetric positive-definite M via Cholesky (forward then back substitution). */
export function solveSPD(M, b) {
  const L = cholesky(M);
  const n = b.length;
  const z = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * z[k];
    z[i] = s / L[i][i];
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = z[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}
