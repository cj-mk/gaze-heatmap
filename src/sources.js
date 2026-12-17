// Gaze "sources" produce a stream of feature vectors.
//  - WebcamSource: real eye tracking with MediaPipe FaceLandmarker (runs locally, in the browser).
//  - SimulatedSource: fake eyes driven by the mouse, so the whole pipeline
//    (calibration, cross-validation, fixations, heatmap) can be demoed without a camera.
//
// Both call onFrame({ features, landmarks, t }) roughly 30 times a second.

import { extractFeatures } from "./features.js";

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
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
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

    onStatus("Loading face model (≈4 MB, first time only)…");
    try {
      const { FaceLandmarker, FilesetResolver } = await import(`${MP_BASE}/vision_bundle.mjs`);
      const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
      const options = (delegate) => ({
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO",
        numFaces: 1,
      });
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
    this.onFrame = onFrame;
    this.running = true;
    let lastVideoTime = -1;
    const tick = () => {
      if (!this.running) return;
      const v = this.video;
      if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
        lastVideoTime = v.currentTime;
        const t = performance.now();
        const res = this.landmarker.detectForVideo(v, t);
        const landmarks = res.faceLandmarks?.[0] ?? null;
        const features = landmarks ? extractFeatures(landmarks, v.videoWidth / v.videoHeight) : null;
        this.onFrame({ features, landmarks, t });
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
 * Simulated eyes. The "true" gaze point is the mouse, except during calibration,
 * when the app calls lookAt(dot) because a real user would be staring at the dot.
 * Features are a non-linear, noisy function of the gaze point, with the occasional blink,
 * so calibration has real work to do (and the outlier trimming gets exercised).
 */
export class SimulatedSource {
  constructor() {
    this.kind = "simulated";
    this.mouse = { x: innerWidth / 2, y: innerHeight / 2 };
    this.target = null;
    addEventListener("pointermove", e => (this.mouse = { x: e.clientX, y: e.clientY }));
  }

  async init(onStatus = () => {}) {
    onStatus("Ready (simulated eyes follow your mouse)");
  }

  lookAt(point) {
    this.target = point;
  }

  static gauss() {
    return Math.sqrt(-2 * Math.log(Math.random() + 1e-12)) * Math.cos(2 * Math.PI * Math.random());
  }

  /** The made-up eye: maps a screen point to features. Unknown to the calibration code. */
  static eye({ x, y }, noise = 0.006) {
    const g = SimulatedSource.gauss;
    const a = x / innerWidth - 0.5, b = y / innerHeight - 0.5;
    return [
      0.28 * Math.sin(1.1 * a) + 0.03 * b * a + noise * g(),
      0.18 * Math.sin(b) + 0.02 * a * a + noise * g(),
      0.24 - 0.06 * b + noise * g(),
      0.62 + 0.002 * g(), 0.41 + 0.002 * g(), 0.01 * g(), 0.01 * g(), 0.21,
    ];
  }

  start(onFrame) {
    this.timer = setInterval(() => {
      const p = this.target ?? this.mouse;
      let features = SimulatedSource.eye(p);
      if (Math.random() < 0.03) features = features.map((v, i) => (i < 2 ? v + 0.3 * SimulatedSource.gauss() : v)); // blink
      onFrame({ features, landmarks: null, t: performance.now() });
    }, 33);
  }

  stop() {
    clearInterval(this.timer);
  }
}
