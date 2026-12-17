// Eye-in-head features from MediaPipe's 478 face landmarks.
//
// Where the iris sits inside the eye opening tells us how the eye is rotated relative to the
// head. Measuring it in the eye's own frame (along the line between the eye corners) and in
// units of eye width makes it unaffected by distance to the camera and by head roll. Head
// position and orientation are handled separately, geometrically (headpose.js, gazemodel.js).

export const LM = {
  imageLeftEye: { corner1: 33, corner2: 133, top: 159, bottom: 145, iris: [468, 469, 470, 471, 472] },
  imageRightEye: { corner1: 362, corner2: 263, top: 386, bottom: 374, iris: [473, 474, 475, 476, 477] },
  noseTip: 1,
};

export const FEATURE_NAMES = ["u", "v", "open"];

const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
const dot2 = (a, b) => a.x * b.x + a.y * b.y;
const len = a => Math.hypot(a.x, a.y);
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

/** Iris centre: the mean of MediaPipe's 5 iris points (centre + 4 on the rim) — less jitter than one point. */
export function irisCentre(P, idx) {
  let x = 0, y = 0;
  for (const i of idx) { x += P[i].x; y += P[i].y; }
  return { x: x / idx.length, y: y / idx.length };
}

/**
 * Iris position inside one eye, in the eye's own frame. corner1 -> corner2 runs left-to-right
 * in the image for BOTH eyes, so u has the same sign convention for each eye.
 *   u    : iris offset along the eye axis, in eye widths (≈ -0.2..0.2)
 *   v    : iris offset perpendicular to the axis (down is positive), in eye widths
 *   open : lid aperture / eye width — drops when you look down, collapses when you blink
 *   width: eye width in px
 */
export function eyeCoords(P, eye) {
  const c1 = P[eye.corner1], c2 = P[eye.corner2];
  const axis = sub(c2, c1);
  const w = len(axis);
  const ex = { x: axis.x / w, y: axis.y / w };
  const ey = { x: -ex.y, y: ex.x };
  const d = sub(irisCentre(P, eye.iris), mid(c1, c2));
  const lid = sub(P[eye.bottom], P[eye.top]);
  return { u: dot2(d, ex) / w, v: dot2(d, ey) / w, open: dot2(lid, ey) / w, width: w };
}

/**
 * Eye features measured in 3-D, in the head's own frame (needs a head pose).
 *
 * The iris sits ~1 cm in front of the eye corners, so in the 2-D image it APPEARS to slide
 * relative to the corners whenever the head turns or moves sideways (parallax) — even if the
 * eye itself doesn't move. To remove that, cast the camera ray through the observed iris pixel,
 * intersect it with the plane (in the face model) where the iris normally sits, and measure the
 * iris position there, relative to the model's (rigid, de-noised) eye corners.
 *
 * @param headPose a HeadPose with a model (headpose.js); @param pose its estimate for this frame
 */
export function eyeFeatures3D(landmarks, headPose, pose) {
  if (!landmarks || landmarks.length < 478) return null;
  const { f, width, height, model } = headPose;
  const { R, T } = pose;
  const Rt = [[R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]];
  const mul = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2], M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2], M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2]];
  const RtT = mul(Rt, T);
  /** Ray through pixel (u, v), intersected with the model-frame plane z = zPlane; returns model coords. */
  const toModel = (u, v, zPlane) => {
    const dir = mul(Rt, [(u - width / 2) / f, (v - height / 2) / f, 1]); // ray direction, model frame
    const lam = (zPlane + RtT[2]) / dir[2];
    return [lam * dir[0] - RtT[0], lam * dir[1] - RtT[1]];
  };
  const eyes = [LM.imageLeftEye, LM.imageRightEye].map(eye => {
    const c1 = model[eye.corner1], c2 = model[eye.corner2];
    const irisRef = eye.iris.reduce((a, i) => [a[0] + model[i][0] / 5, a[1] + model[i][1] / 5, a[2] + model[i][2] / 5], [0, 0, 0]);
    const zPlane = irisRef[2];
    const px = irisCentre(landmarks.map(p => ({ x: p.x * width, y: p.y * height })), eye.iris);
    const I = toModel(px.x, px.y, zPlane);
    const top = toModel(landmarks[eye.top].x * width, landmarks[eye.top].y * height, zPlane);
    const bot = toModel(landmarks[eye.bottom].x * width, landmarks[eye.bottom].y * height, zPlane);
    const ax = { x: c2[0] - c1[0], y: c2[1] - c1[1] };
    const w = Math.hypot(ax.x, ax.y);
    const ex = { x: ax.x / w, y: ax.y / w }, ey = { x: -ex.y, y: ex.x };
    const d = { x: I[0] - (c1[0] + c2[0]) / 2, y: I[1] - (c1[1] + c2[1]) / 2 };
    const lid = { x: bot[0] - top[0], y: bot[1] - top[1] };
    return { u: dot2(d, ex) / w, v: dot2(d, ey) / w, open: dot2(lid, ey) / w, width: w };
  });
  const [left, right] = eyes;
  return { f: [(left.u + right.u) / 2, (left.v + right.v) / 2, (left.open + right.open) / 2], left, right };
}

/**
 * Eye features for one frame, measured directly in the 2-D image (no head pose needed).
 * @param landmarks [{x, y, z}] normalised to [0, 1] by the video width / height
 * @param width,height video size in px (puts x and y in the same units)
 * @returns { f: [u, v, open] (both eyes averaged), left, right } or null if no face
 */
export function eyeFeatures(landmarks, width, height) {
  if (!landmarks || landmarks.length < 478) return null;
  const P = landmarks.map(p => ({ x: p.x * width, y: p.y * height }));
  const left = eyeCoords(P, LM.imageLeftEye);
  const right = eyeCoords(P, LM.imageRightEye);
  return {
    f: [(left.u + right.u) / 2, (left.v + right.v) / 2, (left.open + right.open) / 2],
    left,
    right,
  };
}
