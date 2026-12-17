// Landmark "sources" produce a stream of face landmarks (MediaPipe format, 478 points).
//  - WebcamSource: real tracking with MediaPipe FaceLandmarker, running locally in the browser.
//  - SimulatedSource: the synthetic face from simulator.js, whose eyes follow your mouse and
//    whose head you can move with the keyboard — the full pipeline runs, no camera needed.
//
// Both call onFrame({ landmarks, t }) ~30 times a second and expose { width, height }.

import { FaceSimulator } from "./simulator.js";

const MP_VERSION = "1.4.0";
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

export class WebcamSource {
  constructor(video) {
    this.video = video;
    this.kind = "webcam";
    this.running = false;
  }

  /** Ask for the camera and load the face model. Throws with a readable message on failure. */
  async init(onStatus = () => {}) {
    onStatus("Requesting camera…");
    try {
      // Higher resolution = more pixels across each iris = less jitter. Most laptop cameras do 720p.
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: false,
      });
    } catch (e) {
      throw new Error(
        e.name === "NotAllowedError"
          ? "Camera permission was denied. Allow camera access in the address bar, or try the simulated mode."
          : `Couldn't open a camera (${e.name}). Try the simulated mode instead.`,
      );
    }
    this.video.srcObject = this.stream;
    await this.video.play();
    this.width = this.video.videoWidth;
    this.height = this.video.videoHeight;

    onStatus("Loading face model (≈4 MB, first time only)…");
    try {
      const { FaceLandmarker, FilesetResolver } = await import(`${MP_BASE}/vision_bundle.mjs`);
      const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
      const options = delegate => ({ baseOptions: { modelAssetPath: MODEL_URL, delegate }, runningMode: "VIDEO", numFaces: 1 });
      try {
        this.landmarker = await FaceLandmarker.createFromOptions(fileset, options("GPU"));
      } catch {
        this.landmarker = await FaceLandmarker.createFromOptions(fileset, options("CPU")); // no WebGL? fall back
      }
    } catch (e) {
      this.stop();
      throw new Error(`Couldn't load the face-tracking model (${e.message}). Check your internet connection, or try the simulated mode.`);
    }
    onStatus("Ready");
  }

  start(onFrame) {
    this.running = true;
    let lastVideoTime = -1;
    const tick = () => {
      if (!this.running) return;
      const v = this.video;
      if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
        lastVideoTime = v.currentTime;
        const t = performance.now();
        const res = this.landmarker.detectForVideo(v, t);
        onFrame({ landmarks: res.faceLandmarks?.[0] ?? null, t });
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  stop() {
    this.running = false;
    this.stream?.getTracks().forEach(t => t.stop()); // turn the camera light off
  }
}

/**
 * The simulated face. Its eyes look at the mouse (or at the calibration dot, via lookAt), and
 * the head can be moved: arrow keys slide it, W/S lean in/back, A/D turn, R/F nod, 0 resets.
 */
export class SimulatedSource {
  /** @param toCamera (page point {x, y}) -> camera-space [x, y, z] in cm */
  constructor(toCamera) {
    this.kind = "simulated";
    this.toCamera = toCamera;
    this.sim = new FaceSimulator({ seed: (Math.random() * 1e9) | 0, kappaDeg: [4 + 2 * Math.random(), 1 + Math.random()] });
    this.width = this.sim.width;
    this.height = this.sim.height;
    this.rest = { x: 0, y: 7, z: 60, yaw: 0, pitch: 0, roll: 0 };
    this.offset = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
    this.sway = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
    this.mouse = { x: innerWidth / 2, y: innerHeight / 2 };
    this.target = null;
    addEventListener("pointermove", e => (this.mouse = { x: e.clientX, y: e.clientY }));
    addEventListener("keydown", e => this.key(e));
  }

  key(e) {
    if (e.target.closest?.("input, select, textarea")) return;
    const o = this.offset, step = { ArrowLeft: ["x", -1], ArrowRight: ["x", 1], ArrowUp: ["y", -1], ArrowDown: ["y", 1], w: ["z", -2], s: ["z", 2], a: ["yaw", -2], d: ["yaw", 2], r: ["pitch", 2], f: ["pitch", -2] }[e.key];
    if (step) { o[step[0]] += step[1]; e.preventDefault(); }
    if (e.key === "0") Object.keys(o).forEach(k => (o[k] = 0));
  }

  /** Current head pose: rest + keyboard offset + a little natural sway. */
  headPose() {
    const h = {};
    for (const k of Object.keys(this.rest)) {
      this.sway[k] = 0.97 * this.sway[k] + (k.length > 1 ? 0.08 : 0.04) * this.sim.rng.gauss();
      h[k] = this.rest[k] + this.offset[k] + this.sway[k];
    }
    return h;
  }

  async init(onStatus = () => {}) {
    onStatus("Ready (simulated face)");
  }

  lookAt(point) {
    this.target = point;
  }

  start(onFrame) {
    const t0 = performance.now();
    this.timer = setInterval(() => {
      const t = performance.now();
      const gaze = this.toCamera(this.target ?? this.mouse);
      onFrame({ landmarks: this.sim.render(this.headPose(), gaze, (t - t0) / 1000), t });
    }, 33);
  }

  stop() {
    clearInterval(this.timer);
  }
}
