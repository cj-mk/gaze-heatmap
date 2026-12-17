// FROZEN COPY of version 1 (2-D features + head terms + ridge), kept only for the benchmark.
// Turn MediaPipe's 478 face landmarks into a small gaze feature vector.
//
// The idea: where the iris sits inside the eye opening tells us (roughly) which
// direction the eye is pointing, and where the head is / how it's turned tells us
// where that direction lands on the screen. The calibration step (calibration.js)
// learns the mapping from these features to screen pixels.

// Landmark indices for MediaPipe FaceLandmarker (478-point model with irises).
// "Image-left" means the eye that appears on the left of the (un-mirrored) camera image,
// i.e. the subject's right eye.
export const LM = {
  imageLeftEye: { corner1: 33, corner2: 133, top: 159, bottom: 145, iris: 468 },
  imageRightEye: { corner1: 362, corner2: 263, top: 386, bottom: 374, iris: 473 },
  noseTip: 1,
};

export const FEATURE_NAMES = ["u", "v", "open", "headX", "headY", "yaw", "pitch", "scale"];

const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
const dot2 = (a, b) => a.x * b.x + a.y * b.y;
const len = a => Math.hypot(a.x, a.y);
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

/**
 * Iris position inside one eye, in the eye's own coordinate frame.
 * corner1 -> corner2 runs left-to-right in the image for BOTH eyes, so the
 * horizontal coordinate u has the same sign convention for each eye.
 *
 * Returns { u, v, open }:
 *   u    : iris offset along the eye axis, as a fraction of eye width (≈ -0.5..0.5)
 *   v    : iris offset perpendicular to the axis (down is positive), fraction of eye width
 *   open : lid aperture (bottom - top) / eye width — this changes when you look up/down
 */
export function eyeCoords(P, eye) {
  const c1 = P[eye.corner1], c2 = P[eye.corner2];
  const axis = sub(c2, c1);
  const w = len(axis);
  const ex = { x: axis.x / w, y: axis.y / w };
  const ey = { x: -ex.y, y: ex.x }; // ex rotated 90°, points "down" when ex points right
  const d = sub(P[eye.iris], mid(c1, c2));
  const lid = sub(P[eye.bottom], P[eye.top]);
  return { u: dot2(d, ex) / w, v: dot2(d, ey) / w, open: dot2(lid, ey) / w };
}

/**
 * Feature vector from one frame of landmarks.
 * @param landmarks array of {x, y, z} normalised to [0,1] by image width/height
 * @param aspect    video width / height, used to put x and y in the same units
 * @returns number[] in the order of FEATURE_NAMES, or null if landmarks are missing
 */
export function extractFeatures(landmarks, aspect = 4 / 3) {
  if (!landmarks || landmarks.length < 478) return null;
  // Square the coordinate system so angles and distances mean something.
  const P = landmarks.map(p => ({ x: p.x * aspect, y: p.y }));

  const L = eyeCoords(P, LM.imageLeftEye);
  const R = eyeCoords(P, LM.imageRightEye);

  // Head geometry: midpoint between the eyes, inter-ocular distance, nose offset.
  const lc = mid(P[LM.imageLeftEye.corner1], P[LM.imageLeftEye.corner2]);
  const rc = mid(P[LM.imageRightEye.corner1], P[LM.imageRightEye.corner2]);
  const eyeMid = mid(lc, rc);
  const across = sub(rc, lc);
  const iod = len(across); // shrinks as you move away from the camera
  const ax = { x: across.x / iod, y: across.y / iod };
  const ay = { x: -ax.y, y: ax.x };
  const nose = sub(P[LM.noseTip], eyeMid);

  return [
    (L.u + R.u) / 2,          // u: horizontal eye rotation
    (L.v + R.v) / 2,          // v: vertical eye rotation
    (L.open + R.open) / 2,    // open: lid aperture (vertical gaze cue)
    eyeMid.x,                 // headX: head position in frame
    eyeMid.y,                 // headY
    dot2(nose, ax) / iod,     // yaw proxy: nose shifts sideways when you turn
    dot2(nose, ay) / iod,     // pitch proxy: nose moves up/down when you nod
    iod,                      // scale: distance-to-camera proxy
  ];
}
