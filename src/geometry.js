// 3-D geometry helpers: vectors, 3×3 rotation matrices, quaternions, and
// Horn's closed-form absolute orientation (the "Procrustes" problem with scale).
// Vectors are plain [x, y, z] arrays; matrices are arrays of 3 rows.

export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = a => Math.hypot(a[0], a[1], a[2]);
export const normalize = a => scale(a, 1 / norm(a));

export const matVec = (M, v) => [dot3(M[0], v), dot3(M[1], v), dot3(M[2], v)];
export const transpose3 = M => [[M[0][0], M[1][0], M[2][0]], [M[0][1], M[1][1], M[2][1]], [M[0][2], M[1][2], M[2][2]]];
export const matMul = (A, B) => A.map(row => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
export const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/** Rotation matrix from a unit quaternion [w, x, y, z]. */
export function quatToMatrix([w, x, y, z]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

/** Rotation by `angle` radians about unit `axis` (Rodrigues' formula). */
export function axisAngle(axis, angle) {
  const [x, y, z] = normalize(axis), c = Math.cos(angle), s = Math.sin(angle), C = 1 - c;
  return [
    [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
    [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
    [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
  ];
}

/**
 * Rotation from yaw (about y), pitch (about x), roll (about z), in radians, applied as
 * R = Ry(yaw) · Rx(pitch) · Rz(roll). Camera convention: x right, y down, z forward.
 */
export function eulerToMatrix(yaw, pitch, roll) {
  return matMul(matMul(axisAngle([0, 1, 0], yaw), axisAngle([1, 0, 0], pitch)), axisAngle([0, 0, 1], roll));
}

/** Inverse of eulerToMatrix (valid away from pitch = ±90°). Returns { yaw, pitch, roll } in radians. */
export function matrixToEuler(R) {
  const pitch = Math.asin(Math.max(-1, Math.min(1, -R[1][2])));
  const yaw = Math.atan2(R[0][2], R[2][2]);
  const roll = Math.atan2(R[1][0], R[1][1]);
  return { yaw, pitch, roll };
}

/** The smallest rotation taking unit vector a onto unit vector b. */
export function rotationBetween(a, b) {
  a = normalize(a); b = normalize(b);
  const axis = cross(a, b), s = norm(axis), c = dot3(a, b);
  if (s < 1e-12) return c > 0 ? IDENTITY : axisAngle(Math.abs(a[0]) < 0.9 ? cross(a, [1, 0, 0]) : cross(a, [0, 1, 0]), Math.PI);
  return axisAngle(axis, Math.atan2(s, c));
}

/**
 * Eigen-decomposition of a symmetric matrix by the cyclic Jacobi method.
 * Returns { values, vectors } with vectors[k] the eigenvector for values[k].
 */
export function jacobiEigen(S, sweeps = 50) {
  const n = S.length;
  const A = S.map(r => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  return { values: A.map((r, i) => r[i]), vectors: Array.from({ length: n }, (_, k) => V.map(r => r[k])) };
}

/**
 * Similarity transform that best maps point set A onto B in the least-squares sense:
 *     B_i ≈ s · R · A_i + t
 * Horn (1987): the optimal rotation is the top eigenvector (as a quaternion) of a 4×4
 * matrix built from the cross-covariance of the centred point sets.
 * @param w optional per-point weights
 * @returns { R, s, t, rms }
 */
export function absoluteOrientation(A, B, w = null) {
  const n = A.length;
  const W = w ?? new Array(n).fill(1);
  const wsum = W.reduce((x, y) => x + y, 0);
  const ca = [0, 0, 0], cb = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { ca[k] += (W[i] * A[i][k]) / wsum; cb[k] += (W[i] * B[i][k]) / wsum; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let aa = 0;
  for (let i = 0; i < n; i++) {
    const a = sub(A[i], ca), b = sub(B[i], cb);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += W[i] * a[r] * b[c];
    aa += W[i] * dot3(a, a);
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const { values, vectors } = jacobiEigen(N);
  let best = 0;
  for (let k = 1; k < 4; k++) if (values[k] > values[best]) best = k;
  const R = quatToMatrix(normalize4(vectors[best]));
  let ab = 0;
  for (let i = 0; i < n; i++) ab += W[i] * dot3(sub(B[i], cb), matVec(R, sub(A[i], ca)));
  const s = ab / aa;
  const t = sub(cb, scale(matVec(R, ca), s));
  let err = 0;
  for (let i = 0; i < n; i++) {
    const r = sub(B[i], add(scale(matVec(R, A[i]), s), t));
    err += W[i] * dot3(r, r);
  }
  return { R, s, t, rms: Math.sqrt(err / wsum) };
}

function normalize4(q) {
  const l = Math.hypot(...q);
  return q.map(v => v / l);
}

/** Angle in radians of a rotation matrix (distance from the identity). */
export function rotationAngle(R) {
  return Math.acos(Math.max(-1, Math.min(1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)));
}
