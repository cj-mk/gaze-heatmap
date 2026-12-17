// UI flow: intro -> (camera check) -> calibration -> accuracy report -> reading -> heatmap.
// All the maths lives in the other modules; this file only wires it to the page.

import { calibrationTargets, calibrate, predict, pxToDegrees } from "./calibration.js";
import { PointFilter } from "./filters.js";
import { detectFixations, readingStats } from "./fixations.js";
import { densityGrid, toRGBA } from "./heatmap.js";
import { WebcamSource, SimulatedSource } from "./sources.js";
import { LM } from "./features.js";

const $ = id => document.getElementById(id);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const state = {
  source: null,
  calib: null,            // { model, lambda, cv }
  calibViewport: null,    // viewport size at calibration time
  collecting: null,       // { targetIndex, target } while a calibration dot is being sampled
  samples: [],            // calibration samples
  recording: false,
  gaze: [],               // reading-test gaze points, relative to the article
  filter: new PointFilter({ minCutoff: 0.6, beta: 0.004 }),
  faceSeenSince: null,
  fpsFrames: [],
};

// ---------- screens ----------
function show(id) {
  document.querySelectorAll(".screen").forEach(s => s.classList.toggle("active", s.id === id));
}

// ---------- frame handling ----------
function onFrame({ features, landmarks, t }) {
  state.fpsFrames.push(t);
  while (state.fpsFrames.length && t - state.fpsFrames[0] > 1000) state.fpsFrames.shift();

  if ($("setup").classList.contains("active")) drawPreview(landmarks, features);
  if (!features) return;

  if (state.collecting) state.samples.push({ ...state.collecting, features });

  if (state.calib) {
    const raw = predict(state.calib.model, features);
    const p = state.filter.filter(raw, t / 1000);
    moveGazeDot(p);
    if (state.recording) {
      const r = $("article").getBoundingClientRect();
      state.gaze.push({ x: p.x - r.left, y: p.y - r.top, rawX: raw.x - r.left, rawY: raw.y - r.top, t });
    }
  }
}

function moveGazeDot(p) {
  const dot = $("gaze-dot");
  const visible =
    ($("report").classList.contains("active") && $("live-dot").checked) ||
    (state.recording && $("reader-dot").checked);
  dot.hidden = !visible;
  if (visible) dot.style.transform = `translate(${p.x}px, ${p.y}px)`;
}

// ---------- start ----------
async function start(kind) {
  const status = $("intro-status");
  status.classList.remove("error");
  $("btn-webcam").disabled = $("btn-sim").disabled = true;
  try {
    state.source = kind === "webcam" ? new WebcamSource($("video")) : new SimulatedSource();
    if (kind === "webcam") show("setup");
    await state.source.init(msg => (kind === "webcam" ? ($("face-status").textContent = msg) : (status.textContent = msg)));
    state.source.start(onFrame);
    if (kind === "simulated") runCalibration();
  } catch (e) {
    show("intro");
    status.textContent = e.message;
    status.classList.add("error");
    $("btn-webcam").disabled = $("btn-sim").disabled = false;
  }
}

// ---------- camera check ----------
function drawPreview(landmarks, features) {
  const v = $("video"), c = $("overlay");
  if (!v.videoWidth) return;
  if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const msg = $("face-status");
  if (!landmarks) {
    state.faceSeenSince = null;
    msg.textContent = "No face found — centre yourself in the frame.";
    $("btn-calibrate").disabled = true;
    return;
  }
  for (const eye of [LM.imageLeftEye, LM.imageRightEye]) {
    for (const k of ["corner1", "corner2", "top", "bottom"]) {
      const p = landmarks[eye[k]];
      ctx.fillStyle = "#9aa0ab";
      ctx.beginPath(); ctx.arc(p.x * c.width, p.y * c.height, 2.5, 0, 7); ctx.fill();
    }
    const ir = landmarks[eye.iris];
    ctx.strokeStyle = "#ffd23f"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(ir.x * c.width, ir.y * c.height, 5, 0, 7); ctx.stroke();
  }
  // Inter-ocular distance (features[7]) as a rough "how far away are you" gauge.
  const scale = features?.[7] ?? 0;
  state.faceSeenSince ??= performance.now();
  const steady = performance.now() - state.faceSeenSince > 800;
  msg.textContent =
    scale < 0.08 ? "Face found — come a little closer." :
    scale > 0.22 ? "Face found — move back a little." :
    "Face found. Eyes tracked (yellow rings = irises). Ready when you are.";
  $("btn-calibrate").disabled = !steady;
}

// ---------- calibration ----------
async function runCalibration() {
  state.calib = null;
  state.samples = [];
  state.filter.reset();
  $("gaze-dot").hidden = true;
  show("calib");
  const dot = $("dot"), msg = $("calib-msg"), prog = $("calib-progress");
  const W = innerWidth, H = innerHeight;
  const targets = calibrationTargets(W, H);
  // Centre first, then a random order so the eyes can't anticipate the next dot.
  const rest = [0, 1, 2, 3, 5, 6, 7, 8].sort(() => Math.random() - 0.5);
  const order = [4, ...rest];

  dot.style.left = `${targets[4].x}px`;
  dot.style.top = `${targets[4].y}px`;
  msg.style.opacity = 1;
  state.source.lookAt?.(targets[4]);
  await sleep(1800);
  msg.style.opacity = 0;

  for (const [k, i] of order.entries()) {
    const target = targets[i];
    dot.classList.remove("collecting");
    dot.style.left = `${target.x}px`;
    dot.style.top = `${target.y}px`;
    state.source.lookAt?.(target);
    prog.textContent = `${k + 1} / ${order.length}`;
    await sleep(750);                                   // let the eyes land (saccade + settle)
    dot.classList.add("collecting");
    state.collecting = { targetIndex: i, target };
    await sleep(1200);                                  // sample while the dot shrinks
    state.collecting = null;
  }
  dot.classList.remove("collecting");
  state.source.lookAt?.(null);
  prog.textContent = "Fitting…";
  await sleep(50);

  try {
    state.calib = calibrate(state.samples);
    state.calibViewport = { w: W, h: H };
    showReport();
  } catch (e) {
    show("intro");
    const s = $("intro-status");
    s.textContent = `Calibration failed: ${e.message}. Make sure your face stays visible, then try again.`;
    s.classList.add("error");
    $("btn-webcam").disabled = $("btn-sim").disabled = false;
    state.source.stop();
  }
}

// ---------- accuracy report ----------
function showReport() {
  show("report");
  const { cv, lambda } = state.calib;
  const W = state.calibViewport.w, H = state.calibViewport.h;
  const c = $("cv-canvas");
  const dpr = devicePixelRatio || 1;
  const cw = c.clientWidth, ch = c.clientHeight;
  c.width = cw * dpr; c.height = ch * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  const sx = cw / W, sy = ch / H;
  ctx.clearRect(0, 0, cw, ch);
  for (const r of cv.perTarget) {
    const tx = r.target.x * sx, ty = r.target.y * sy;
    const px = Math.min(Math.max(r.predicted.x * sx, 0), cw), py = Math.min(Math.max(r.predicted.y * sy, 0), ch);
    ctx.strokeStyle = "#ff5a36"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px, py); ctx.stroke();
    ctx.strokeStyle = "#e8e9ec";
    ctx.beginPath(); ctx.arc(tx, ty, 7, 0, 7); ctx.stroke();
    ctx.strokeStyle = "#ffd23f"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px - 5, py - 5); ctx.lineTo(px + 5, py + 5); ctx.moveTo(px + 5, py - 5); ctx.lineTo(px - 5, py + 5); ctx.stroke();
  }
  const fps = state.fpsFrames.length;
  const rows = [
    ["Mean held-out error", `${Math.round(cv.meanError)} px`],
    ["≈ visual angle (60 cm)", `${pxToDegrees(cv.meanError).toFixed(1)}°`],
    ["As % of screen width", `${((100 * cv.meanError) / W).toFixed(1)}%`],
    ["Ridge penalty λ", lambda.toExponential(0)],
    ["Samples used", state.samples.length],
    ["Tracking rate", `${fps} fps`],
    ["Mode", state.source.kind],
  ];
  $("cv-stats").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

// ---------- reading test ----------
function startReading() {
  state.gaze = [];
  $("results").hidden = true;
  document.querySelector(".reader-bar").hidden = false;
  clearHeat();
  show("reader");
  const vp = state.calibViewport;
  if (vp && (vp.w !== innerWidth || vp.h !== innerHeight)) {
    $("reader-instructions").textContent = "The window size changed since calibration — results may be off. Recalibrate for best accuracy.";
  }
  window.scrollTo(0, 0);
  state.recording = true;
  state.readStart = performance.now();
}

function finishReading() {
  if (!state.recording) return;
  state.recording = false;
  $("gaze-dot").hidden = true;
  document.querySelector(".reader-bar").hidden = true;
  $("results").hidden = false;
  analyse();
}

function analyse() {
  const a = $("article");
  const W = a.offsetWidth, H = a.offsetHeight;
  const onPage = state.gaze.filter(p => p.x >= 0 && p.y >= 0 && p.x <= W && p.y <= H);
  state.fixations = detectFixations(state.gaze, { maxDispersion: 70, minDuration: 100 });
  const lineHeight = parseFloat(getComputedStyle(a).fontSize) * 1.75;
  const st = readingStats(state.fixations, { lineHeight, minBackJump: 40 });
  const secs = (performance.now() - state.readStart) / 1000;
  const rows = [
    ["Reading time", `${secs.toFixed(1)} s`],
    ["Fixations", st.fixations],
    ["Mean fixation", `${Math.round(st.meanFixationMs)} ms`],
    ["Regressions", `${st.regressions} (${Math.round(100 * st.regressionRate)}%)`],
    ["Return sweeps", st.returnSweeps],
    ["Gaze on page", `${state.gaze.length ? Math.round((100 * onPage.length) / state.gaze.length) : 0}%`],
    ["Samples", state.gaze.length],
    ["Fixations / min", Math.round((60 * st.fixations) / Math.max(secs, 1))],
  ];
  $("read-stats").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  state.readStats = st;
  drawHeat();
}

function clearHeat() {
  const c = $("heat");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
}

function drawHeat() {
  const a = $("article"), c = $("heat");
  const W = a.offsetWidth, H = a.offsetHeight, dpr = devicePixelRatio || 1;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  if ($("show-heat").checked && state.gaze.length) {
    const d = densityGrid(state.gaze, W, H, { cell: 6, sigmaPx: 26 });
    const small = document.createElement("canvas");
    small.width = d.cols; small.height = d.rows;
    small.getContext("2d").putImageData(new ImageData(toRGBA(d), d.cols, d.rows), 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(small, 0, 0, d.cols * 6, d.rows * 6);
  }
  const fx = state.fixations ?? [];
  if ($("show-path").checked && fx.length > 1) {
    ctx.strokeStyle = "rgba(40, 80, 200, 0.7)"; ctx.lineWidth = 1.5;
    ctx.beginPath();
    fx.forEach((f, i) => (i ? ctx.lineTo(f.x, f.y) : ctx.moveTo(f.x, f.y)));
    ctx.stroke();
  }
  if ($("show-fix").checked) {
    ctx.font = "600 11px system-ui"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    fx.forEach((f, i) => {
      const r = 3 + Math.sqrt(f.duration) * 0.7;
      ctx.fillStyle = "rgba(40, 80, 200, 0.15)"; ctx.strokeStyle = "rgba(40, 80, 200, 0.9)";
      ctx.beginPath(); ctx.arc(f.x, f.y, r, 0, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#10204f"; ctx.fillText(i + 1, f.x, f.y);
    });
  }
}

function download() {
  const data = {
    app: "gaze-heatmap",
    mode: state.source.kind,
    createdAt: new Date().toISOString(),
    article: { width: $("article").offsetWidth, height: $("article").offsetHeight },
    calibration: { lambda: state.calib.lambda, meanHeldOutErrorPx: state.calib.cv.meanError },
    readingStats: state.readStats,
    fixations: state.fixations,
    gaze: state.gaze.map(p => ({ x: +p.x.toFixed(1), y: +p.y.toFixed(1), t: Math.round(p.t - state.readStart) })),
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: "gaze-session.json" });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------- wiring ----------
$("btn-webcam").onclick = () => start("webcam");
$("btn-sim").onclick = () => start("simulated");
$("btn-calibrate").onclick = runCalibration;
$("btn-recal").onclick = runCalibration;
$("btn-recal2").onclick = runCalibration;
$("btn-read").onclick = startReading;
$("btn-again").onclick = startReading;
$("btn-done").onclick = finishReading;
$("btn-download").onclick = download;
for (const id of ["show-heat", "show-fix", "show-path"]) $(id).onchange = drawHeat;
$("live-dot").onchange = () => { if (!$("live-dot").checked) $("gaze-dot").hidden = true; };

addEventListener("keydown", e => {
  if (e.code === "Space" && state.recording) { e.preventDefault(); finishReading(); }
});
addEventListener("resize", () => { if (!$("results").hidden) drawHeat(); });

// For automated browser tests: expose state read-only-ish.
window.__gaze = state;
