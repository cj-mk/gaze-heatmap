// UI flow: intro -> (camera check) -> calibration (13 dots) -> validation (5 new dots)
//          -> accuracy report (+ click-to-correct) -> reading or image test -> heatmap + replay.
// All the maths lives in the other modules; this file wires it to the page.

import { calibrationTargets, validationTargets, pxToDegrees } from "./calibration.js";
import { GazeTracker } from "./gazemodel.js";
import { Screen, SCREEN_SIZES, guessDiagonal, viewportOffset } from "./screen.js";
import { PointFilter } from "./filters.js";
import { detectFixations, readingStats } from "./fixations.js";
import { densityGrid, toRGBA } from "./heatmap.js";
import { WebcamSource, SimulatedSource } from "./sources.js";
import { LM } from "./features.js";

const $ = id => document.getElementById(id);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const state = {
  source: null,
  tracker: null,
  collect: null,        // { target, index } while sampling a calibration dot
  frames: null,         // array that receives raw landmarks (drift check)
  valPreds: null,       // array that receives predictions (validation)
  recent: [],           // last ~1 s of { landmarks, t } (for click corrections)
  corrections: 0,
  recording: false,
  kind: "text",
  gaze: [],
  filter: new PointFilter({ minCutoff: 0.5, beta: 0.003 }),
  fpsFrames: [],
  lastPose: null,
};

// ---------- settings ----------
const sizeSelect = $("screen-size");
{
  const guess = guessDiagonal(screen.width, screen.height);
  const sizes = [...new Set([...SCREEN_SIZES, guess])].sort((a, b) => a - b);
  sizeSelect.innerHTML = sizes.map(s => `<option value="${s}" ${s === guess ? "selected" : ""}>${s}″${s === guess ? " (guessed)" : ""}</option>`).join("");
}
const makeScreen = () => new Screen({ cssWidth: screen.width, cssHeight: screen.height, diagonalInches: +sizeSelect.value });

// ---------- screens ----------
function show(id) {
  document.querySelectorAll(".screen").forEach(s => s.classList.toggle("active", s.id === id));
  $("head-guide").hidden = !(state.tracker?.model && (id === "report" || id === "reader"));
}

// ---------- frame handling ----------
function onFrame({ landmarks, t }) {
  state.fpsFrames.push(t);
  while (state.fpsFrames.length && t - state.fpsFrames[0] > 1000) state.fpsFrames.shift();
  if (landmarks) {
    state.recent.push({ landmarks, t });
    while (state.recent.length && t - state.recent[0].t > 1000) state.recent.shift();
  }
  if ($("setup").classList.contains("active")) drawPreview(landmarks);
  if (state.collect) state.tracker.addCalibrationFrame(landmarks, state.collect.target, state.collect.index);
  if (state.frames && landmarks) state.frames.push(landmarks);

  const tr = state.tracker;
  if (!tr?.model) return;
  const pred = tr.predict(landmarks);
  if (pred.pose) state.lastPose = pred.pose;
  updateHeadGuide(pred);
  if (!pred.valid) return;
  if (state.valPreds) state.valPreds.push(pred);
  const p = state.filter.filter(pred, t / 1000);
  moveGazeDot(p);
  if (state.recording) {
    const r = $("stimulus").getBoundingClientRect();
    state.gaze.push({ x: p.x - r.left, y: p.y - r.top, rawX: pred.x - r.left, rawY: pred.y - r.top, t });
  }
}

function moveGazeDot(p) {
  const dot = $("gaze-dot");
  const visible = ($("report").classList.contains("active") && $("live-dot").checked) || (state.recording && $("reader-dot").checked);
  dot.hidden = !visible;
  if (visible) dot.style.transform = `translate(${p.x}px, ${p.y}px)`;
}

// ---------- start ----------
async function start(kind) {
  const status = $("intro-status");
  status.classList.remove("error");
  $("btn-webcam").disabled = $("btn-sim").disabled = true;
  try {
    state.source = kind === "webcam" ? new WebcamSource($("video")) : new SimulatedSource(p => state.tracker.pageToCamera(p));
    if (kind === "webcam") show("setup");
    await state.source.init(msg => (kind === "webcam" ? ($("face-status").textContent = msg) : (status.textContent = msg)));
    newTracker();
    state.source.start(onFrame);
    $("sim-help").hidden = kind !== "simulated";
    if (kind === "simulated") runCalibration();
  } catch (e) {
    show("intro");
    status.textContent = e.message;
    status.classList.add("error");
    $("btn-webcam").disabled = $("btn-sim").disabled = false;
  }
}

function newTracker() {
  state.tracker = new GazeTracker({
    video: { width: state.source.width, height: state.source.height },
    screen: makeScreen(),
    offset: () => viewportOffset(window),
  });
}

// ---------- camera check ----------
let faceSeenSince = null;
function drawPreview(landmarks) {
  const v = $("video"), c = $("overlay");
  if (!v.videoWidth) return;
  if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const msg = $("face-status");
  if (!landmarks) {
    faceSeenSince = null;
    msg.textContent = "No face found — centre yourself in the frame.";
    $("btn-calibrate").disabled = true;
    return;
  }
  for (const eye of [LM.imageLeftEye, LM.imageRightEye]) {
    for (const k of ["corner1", "corner2", "top", "bottom"]) {
      const p = landmarks[eye[k]];
      ctx.fillStyle = "#9aa0ab";
      ctx.beginPath(); ctx.arc(p.x * c.width, p.y * c.height, 3, 0, 7); ctx.fill();
    }
    const ir = landmarks[eye.iris[0]];
    ctx.strokeStyle = "#ffd23f"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(ir.x * c.width, ir.y * c.height, 7, 0, 7); ctx.stroke();
  }
  // Rough distance from the eye span (6.3 cm) and an assumed 60° field of view.
  const P = i => ({ x: landmarks[i].x * c.width, y: landmarks[i].y * c.height });
  const span = Math.hypot((P(33).x + P(133).x - P(362).x - P(263).x) / 2, (P(33).y + P(133).y - P(362).y - P(263).y) / 2);
  const cm = ((c.width / 2 / Math.tan(Math.PI / 6)) * 6.3) / span;
  faceSeenSince ??= performance.now();
  msg.textContent = cm < 40 ? `Face found, about ${Math.round(cm)} cm away — move back a little.` : cm > 85 ? `Face found, about ${Math.round(cm)} cm away — come a little closer.` : `Face found, about ${Math.round(cm)} cm away. Eyes tracked (yellow rings = irises). Camera ${c.width}×${c.height}.`;
  $("btn-calibrate").disabled = performance.now() - faceSeenSince < 800;
}

// ---------- calibration + validation ----------
async function showDot(target, { settle = 750, collect = 1200, onCollect, onDone }) {
  const dot = $("dot");
  dot.classList.remove("collecting");
  dot.style.left = `${target.x}px`;
  dot.style.top = `${target.y}px`;
  state.source.lookAt?.(target);
  await sleep(settle);
  dot.classList.add("collecting");
  onCollect();
  await sleep(collect);
  onDone();
}

async function runCalibration() {
  stopRecording();
  newTracker();
  state.filter.reset();
  state.corrections = 0;
  $("gaze-dot").hidden = true;
  show("calib");
  const msg = $("calib-msg"), prog = $("calib-progress");
  const W = innerWidth, H = innerHeight;
  const targets = calibrationTargets(W, H, 13);
  const order = [0, ...targets.slice(1).map((_, i) => i + 1).sort(() => Math.random() - 0.5)];

  $("dot").style.left = `${targets[0].x}px`;
  $("dot").style.top = `${targets[0].y}px`;
  msg.textContent = "Look at each dot until it shrinks away. Move only your eyes.";
  msg.style.opacity = 1;
  state.source.lookAt?.(targets[0]);
  await sleep(1800);
  msg.style.opacity = 0;

  for (const [k, i] of order.entries()) {
    prog.textContent = `Calibrating ${k + 1} / ${order.length}`;
    await showDot(targets[i], { onCollect: () => (state.collect = { target: targets[i], index: i }), onDone: () => (state.collect = null) });
  }
  prog.textContent = "Fitting…";
  await sleep(30);
  let report;
  try {
    report = state.tracker.calibrate();
  } catch (e) {
    return calibrationFailed(e);
  }

  // Validation: 5 dots the model has never seen — the honest accuracy number.
  const validation = [];
  for (const [k, target] of validationTargets(W, H).entries()) {
    prog.textContent = `Checking accuracy ${k + 1} / 5`;
    await showDot(target, {
      settle: 700, collect: 1000,
      onCollect: () => (state.valPreds = []),
      onDone: () => {
        const ps = state.valPreds;
        state.valPreds = null;
        if (ps.length < 5) return;
        const x = ps.reduce((a, p) => a + p.x, 0) / ps.length, y = ps.reduce((a, p) => a + p.y, 0) / ps.length;
        validation.push({ target, predicted: { x, y }, error: Math.hypot(x - target.x, y - target.y) });
      },
    });
  }
  state.source.lookAt?.(null);
  state.report = { ...report, validation, viewport: { w: W, h: H } };
  showReport();
}

function calibrationFailed(e) {
  show("intro");
  const s = $("intro-status");
  s.textContent = `Calibration failed: ${e.message}. Make sure your face stays visible, then try again.`;
  s.classList.add("error");
  $("btn-webcam").disabled = $("btn-sim").disabled = false;
  state.source.stop();
  state.tracker = null;
}

// ---------- accuracy report ----------
function showReport() {
  show("report");
  const { cv, lambda, validation, viewport, samplesUsed } = state.report;
  const c = $("cv-canvas"), dpr = devicePixelRatio || 1;
  const cw = c.clientWidth, ch = c.clientHeight;
  c.width = cw * dpr; c.height = ch * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  const sx = cw / viewport.w, sy = ch / viewport.h;
  const clampX = v => Math.min(Math.max(v, 0), cw), clampY = v => Math.min(Math.max(v, 0), ch);
  for (const r of cv.perTarget) {
    const tx = r.target.x * sx, ty = r.target.y * sy, px = clampX(r.predicted.x * sx), py = clampY(r.predicted.y * sy);
    ctx.strokeStyle = "rgba(255,90,54,0.8)"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px, py); ctx.stroke();
    ctx.strokeStyle = "#e8e9ec";
    ctx.beginPath(); ctx.arc(tx, ty, 7, 0, 7); ctx.stroke();
    ctx.strokeStyle = "#ffd23f"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px - 5, py - 5); ctx.lineTo(px + 5, py + 5); ctx.moveTo(px + 5, py - 5); ctx.lineTo(px - 5, py + 5); ctx.stroke();
  }
  for (const r of validation) {
    const tx = r.target.x * sx, ty = r.target.y * sy, px = clampX(r.predicted.x * sx), py = clampY(r.predicted.y * sy);
    ctx.strokeStyle = "#4cc9f0"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(px, py); ctx.stroke();
    ctx.fillStyle = "#4cc9f0";
    ctx.fillRect(tx - 5, ty - 5, 10, 10);
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, 7); ctx.fill();
  }
  const val = validation.length ? validation.reduce((a, r) => a + r.error, 0) / validation.length : NaN;
  const dist = state.tracker.reference.eye[2];
  const cmPerPx = state.tracker.screen.cmPerPx;
  const deg = px => `${pxToDegrees(px, dist, cmPerPx).toFixed(1)}°`;
  const rows = [
    ["Validation error", isNaN(val) ? "—" : `${Math.round(val)} px`],
    ["≈ visual angle", isNaN(val) ? "—" : deg(val)],
    ["Cross-validated error", `${Math.round(cv.meanError)} px (${deg(cv.meanError)})`],
    ["Viewing distance", `≈ ${Math.round(dist)} cm`],
    ["Ridge penalty λ", lambda.toExponential(0)],
    ["Samples used", samplesUsed],
    ["Camera", `${state.source.width}×${state.source.height} @ ${state.fpsFrames.length} fps`],
    ["Mode", state.source.kind],
  ];
  $("cv-stats").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  updateCorrectionText();
}

function updateCorrectionText() {
  $("correction-count").textContent = state.corrections ? `${state.corrections} click correction${state.corrections > 1 ? "s" : ""} added — the model has been refitted.` : "";
}

// Click-to-correct: people look at what they click, so the frames just before a click are
// labelled data. (WebGazer popularised this idea.)
addEventListener("pointerdown", e => {
  if (!state.tracker?.model || !$("report").classList.contains("active") || !$("live-dot").checked) return;
  const now = performance.now();
  const frames = state.recent.filter(f => f.t > now - 450 && f.t < now - 50);
  let added = 0;
  for (const f of frames) if (state.tracker.addCorrection(f.landmarks, { x: e.clientX, y: e.clientY })) added++;
  if (added) { state.corrections++; updateCorrectionText(); }
});

// ---------- head-position guide ----------
function updateHeadGuide(pred) {
  const box = $("head-guide");
  if (box.hidden) return;
  const text = $("head-text");
  if (!pred.pose) { box.className = "head-guide bad"; text.textContent = "Face not found"; return; }
  const st = state.tracker.headStatus(pred.pose);
  const c = $("head-canvas"), ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  // Comfortable zone (score < 1) as a dashed box; the head as a circle, mirrored like a mirror.
  const cx = c.width / 2, cy = c.height / 2, bw = 44, bh = 30;
  ctx.setLineDash([4, 4]); ctx.strokeStyle = "#4a5160";
  ctx.strokeRect(cx - bw, cy - bh, 2 * bw, 2 * bh);
  ctx.setLineDash([]);
  const r = Math.min(24, Math.max(6, 14 / (1 + st.dz)));
  const hx = Math.min(c.width - r - 2, Math.max(r + 2, cx - (st.dx / 6) * bw));
  const hy = Math.min(c.height - r - 2, Math.max(r + 2, cy + (st.dy / 5) * bh));
  const colour = ["#5ad17a", "#ffd23f", "#ff6b6b"][st.level];
  ctx.strokeStyle = colour; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(hx, hy, r, 0, 7); ctx.stroke();
  // nose tick shows where the head is pointing
  ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(hx - st.yaw * 0.9, hy - st.pitch * 0.9); ctx.stroke();
  box.className = `head-guide${st.level === 1 ? " warn" : st.level === 2 ? " bad" : ""}`;
  if (st.level === 0) { text.textContent = "Head position OK"; return; }
  const parts = [
    [Math.abs(st.dz) / 0.2, st.dz > 0 ? "Come a little closer" : "Move back a little"],
    [Math.abs(st.dx) / 6, st.dx > 0 ? "Move right" : "Move left"],
    [Math.abs(st.dy) / 5, st.dy > 0 ? "Sit up a little" : "Move down a little"],
    [Math.abs(st.yaw) / 18, "Face the screen"],
    [Math.abs(st.pitch) / 14, "Level your head"],
  ].sort((a, b) => b[0] - a[0]);
  text.textContent = parts[0][1] + (st.level === 2 ? " — accuracy is dropping" : "");
}

// ---------- viewing test (text or image) ----------
async function startTest(kind) {
  state.kind = kind;
  stopRecording();
  state.gaze = [];
  $("results").hidden = true;
  document.querySelector(".reader-bar").hidden = false;
  $("article").hidden = kind !== "text";
  $("stimulus-img").hidden = kind !== "image";
  $("stimulus").classList.toggle("image", kind === "image");
  $("reader-instructions").innerHTML = kind === "text"
    ? "Read the passage at your normal pace. Press <kbd>Space</kbd> or click Done when finished."
    : "Look at the image however you naturally would. Press <kbd>Space</kbd> or Done when finished (stops by itself after 20 s).";
  clearHeat();
  show("reader");
  window.scrollTo(0, 0);
  await sleep(100);

  // Drift check: look at one dot where the test starts; shift the model if it has drifted.
  const wrap = $("stimulus").getBoundingClientRect();
  const first = kind === "text" ? firstWordPosition() : { x: wrap.width / 2, y: wrap.height / 2 };
  const dd = $("drift-dot");
  dd.style.left = `${first.x}px`; dd.style.top = `${first.y}px`;
  dd.hidden = false;
  dd.classList.remove("collecting");
  const target = { x: wrap.left + first.x, y: wrap.top + first.y };
  state.source.lookAt?.(target);
  $("reader-instructions").dataset.old = $("reader-instructions").innerHTML;
  $("reader-instructions").textContent = "First, look at the dot…";
  await sleep(700);
  dd.classList.add("collecting");
  state.frames = [];
  await sleep(900);
  state.tracker.correctDrift(state.frames, target);
  state.frames = null;
  dd.hidden = true;
  state.source.lookAt?.(null);
  $("reader-instructions").innerHTML = $("reader-instructions").dataset.old;

  state.filter.reset();
  state.recording = true;
  state.readStart = performance.now();
  if (kind === "image") state.autoStop = setTimeout(finishTest, 20000);
}

function firstWordPosition() {
  const h = $("article").querySelector("h2");
  const r = document.createRange();
  r.selectNodeContents(h);
  const rect = r.getClientRects()[0], wrap = $("stimulus").getBoundingClientRect();
  return { x: rect.left - wrap.left + 12, y: rect.top - wrap.top + rect.height / 2 };
}

function stopRecording() {
  state.recording = false;
  clearTimeout(state.autoStop);
}

function finishTest() {
  if (!state.recording) return;
  stopRecording();
  $("gaze-dot").hidden = true;
  document.querySelector(".reader-bar").hidden = true;
  $("results").hidden = false;
  analyse();
}

function analyse() {
  const wrap = $("stimulus");
  const W = wrap.offsetWidth, H = wrap.offsetHeight;
  const g = state.gaze;
  const onPage = g.filter(p => p.x >= 0 && p.y >= 0 && p.x <= W && p.y <= H);
  state.fixations = detectFixations(g, { maxDispersion: 70, minDuration: 100 });
  const secs = g.length ? (g[g.length - 1].t - state.readStart) / 1000 : 0;
  const rows = [
    ["Time", `${secs.toFixed(1)} s`],
    ["Fixations", state.fixations.length],
    ["Mean fixation", `${Math.round(state.fixations.reduce((a, f) => a + f.duration, 0) / Math.max(1, state.fixations.length))} ms`],
    ["Gaze on target", `${g.length ? Math.round((100 * onPage.length) / g.length) : 0}%`],
  ];
  if (state.kind === "text") {
    const lineHeight = parseFloat(getComputedStyle($("article")).fontSize) * 1.75;
    const st = readingStats(state.fixations, { lineHeight, minBackJump: 40 });
    state.readStats = st;
    rows.push(["Regressions", `${st.regressions} (${Math.round(100 * st.regressionRate)}%)`], ["Return sweeps", st.returnSweeps], ["Fixations / min", Math.round((60 * st.fixations) / Math.max(secs, 1))], ["Samples", g.length]);
  } else {
    state.readStats = null;
    const first = state.fixations[0];
    rows.push(["First fixation", first ? `${Math.round(first.start - state.readStart)} ms` : "—"], ["Samples", g.length]);
  }
  $("read-stats").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  $("scrub").value = 1000;
  drawHeat();
}

function clearHeat() {
  const c = $("heat");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
}

/** Draw layers using gaze up to time `upTo` (ms since start; Infinity = everything). */
function drawHeat(upTo = Infinity) {
  const wrap = $("stimulus"), c = $("heat");
  const W = wrap.offsetWidth, H = wrap.offsetHeight, dpr = devicePixelRatio || 1;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const t0 = state.readStart;
  const pts = state.gaze.filter(p => p.t - t0 <= upTo);
  const fx = (state.fixations ?? []).filter(f => f.start - t0 <= upTo);

  if ($("show-heat").checked && pts.length) {
    const cell = 6;
    const d = densityGrid(pts, W, H, { cell, sigmaPx: 26 });
    const small = document.createElement("canvas");
    small.width = d.cols; small.height = d.rows;
    small.getContext("2d").putImageData(new ImageData(toRGBA(d), d.cols, d.rows), 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(small, 0, 0, d.cols * cell, d.rows * cell);
  }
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
  if (upTo !== Infinity && pts.length) {
    // Replay: a short fading trail and the current gaze point.
    const trail = pts.filter(p => p.t - t0 > upTo - 600);
    trail.forEach((p, i) => {
      ctx.fillStyle = `rgba(255, 90, 54, ${(0.6 * (i + 1)) / trail.length})`;
      ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, 7); ctx.fill();
    });
    const cur = pts[pts.length - 1];
    ctx.strokeStyle = "#ff5a36"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(cur.x, cur.y, 11, 0, 7); ctx.stroke();
  }
}

// Replay controls
function duration() {
  const g = state.gaze;
  return g.length ? g[g.length - 1].t - state.readStart : 0;
}
function scrubTo(v) {
  const ms = (v / 1000) * duration();
  $("scrub-time").textContent = `${(ms / 1000).toFixed(1)} s`;
  drawHeat(v >= 1000 ? Infinity : ms);
}
let playing = null;
$("scrub").oninput = e => { cancelAnimationFrame(playing); playing = null; scrubTo(+e.target.value); };
$("btn-play").onclick = () => {
  if (playing) { cancelAnimationFrame(playing); playing = null; $("btn-play").textContent = "▶ Replay"; return; }
  const total = duration();
  if (!total) return;
  let startVal = +$("scrub").value >= 1000 ? 0 : +$("scrub").value;
  const t0 = performance.now() - (startVal / 1000) * total;
  $("btn-play").textContent = "❚❚ Pause";
  const step = () => {
    const v = Math.min(1000, ((performance.now() - t0) / total) * 1000);
    $("scrub").value = v;
    scrubTo(v);
    if (v < 1000) playing = requestAnimationFrame(step);
    else { playing = null; $("btn-play").textContent = "▶ Replay"; }
  };
  playing = requestAnimationFrame(step);
};

function download() {
  const val = state.report.validation;
  const data = {
    app: "gaze-heatmap",
    version: 2,
    mode: state.source.kind,
    test: state.kind,
    createdAt: new Date().toISOString(),
    stimulus: { width: $("stimulus").offsetWidth, height: $("stimulus").offsetHeight },
    calibration: {
      lambda: state.report.lambda,
      crossValidatedErrorPx: state.report.cv.meanError,
      validationErrorPx: val.length ? val.reduce((a, r) => a + r.error, 0) / val.length : null,
      clickCorrections: state.corrections,
    },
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
$("btn-read").onclick = () => startTest("text");
$("btn-again").onclick = () => startTest(state.kind);
$("btn-done").onclick = finishTest;
$("btn-download").onclick = download;
for (const id of ["show-heat", "show-fix", "show-path"]) $(id).onchange = () => scrubTo(+$("scrub").value);
$("live-dot").onchange = () => { if (!$("live-dot").checked) $("gaze-dot").hidden = true; };
$("image-input").onchange = async e => {
  const file = e.target.files?.[0];
  if (!file || !state.tracker?.model) return;
  const img = $("stimulus-img");
  if (img.src) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(file);
  await img.decode().catch(() => {});
  e.target.value = "";
  startTest("image");
};

addEventListener("keydown", e => {
  if (e.code === "Space" && state.recording) { e.preventDefault(); finishTest(); }
});
addEventListener("resize", () => { if (!$("results").hidden) scrubTo(+$("scrub").value); });

// For automated browser tests.
window.__gaze = state;
