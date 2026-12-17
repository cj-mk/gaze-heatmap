// Benchmark: version 1 vs version 2 on simulated users with known ground truth.
//
// Each simulated user calibrates exactly like the app (13 dots, settle, then ~1.2 s of samples
// per dot, natural head sway, blinks), then looks at 20 NEW random points with the head moved
// in different ways. Both versions see identical frames.
//
//   node bench/benchmark.mjs            -> prints tables, writes docs/benchmark.json
//
import { FaceSimulator, makeRng } from "../src/simulator.js";
import { Screen } from "../src/screen.js";
import { GazeTracker } from "../src/gazemodel.js";
import { calibrationTargets, pxToDegrees } from "../src/calibration.js";
import * as V1F from "./v1/features.js";
import * as V1C from "./v1/calibration.js";
import { writeFileSync, mkdirSync } from "node:fs";

const SCREEN = { cssWidth: 1440, cssHeight: 900, diagonalInches: 13.3 };
const REST = { x: 0, y: 7, z: 60, yaw: 0, pitch: 0, roll: 0 };
const FPS = 30;

export const CONDITIONS = [
  ["Same position as calibration", {}],
  ["Lean back 8 cm", { z: 8 }],
  ["Lean in 8 cm", { z: -8 }],
  ["Shift sideways 5 cm", { x: 5 }],
  ["Slump down 4 cm", { y: 4 }],
  ["Turn head 10°", { yaw: 10 }],
  ["Nod down 8°", { pitch: -8 }],
  ["Tilt head 8°", { roll: 8 }],
  ["Combined (3 cm, +5 cm back, 6°/4°)", { x: 3, z: 5, yaw: -6, pitch: 4 }],
];

/** One simulated user: calibrate both versions, return a function that tests a head offset. */
export function makeUser(seed, { irisNoisePx = 0.35, noisePx = 0.5 } = {}) {
  const rng = makeRng(seed * 7919);
  const sim = new FaceSimulator({
    seed, irisNoisePx, noisePx,
    kappaDeg: [4 + 2 * rng.uniform(), 0.5 + 2 * rng.uniform()],
    eyeRadius: 0.95 + 0.15 * rng.uniform(),
    hfovDeg: 56 + 12 * rng.uniform(),            // the tracker always assumes 60°
  });
  const screen = new Screen(SCREEN);
  const W = SCREEN.cssWidth, H = SCREEN.cssHeight;
  let t = 0;
  const sway = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
  const frame = (head, target) => {
    for (const k of Object.keys(sway)) sway[k] = 0.97 * sway[k] + (k.length > 1 && k !== "x" ? 0.08 : 0.05) * rng.gauss();
    const h = {};
    for (const k of Object.keys(REST)) h[k] = REST[k] + (head[k] ?? 0) + sway[k];
    t += 1 / FPS;
    return { lm: sim.render(h, screen.toCamera(target), t), head: h };
  };

  // --- calibration (identical frames for both versions) ---
  const targets = calibrationTargets(W, H, 13);
  const order = [0, ...targets.slice(1).map((_, i) => i + 1).sort(() => rng.uniform() - 0.5)];
  const v2 = new GazeTracker({ video: { width: sim.width, height: sim.height }, screen });
  const v1samples = [];
  for (const i of order) {
    for (let k = 0; k < 22; k++) frame({}, targets[i]);           // eyes travel + settle (≈0.75 s)
    for (let k = 0; k < 36; k++) {                                 // sample (≈1.2 s)
      const { lm } = frame({}, targets[i]);
      v2.addCalibrationFrame(lm, targets[i], i);
      const f = V1F.extractFeatures(lm, sim.width / sim.height);
      if (f) v1samples.push({ targetIndex: i, target: targets[i], features: f });
    }
  }
  const v2report = v2.calibrate();
  const v1cal = V1C.calibrate(v1samples);

  /** Look at `n` random new points with the head offset by `offset`; return errors. */
  function test(offset, n = 20) {
    const res = { v1: [], v2: [], v1frame: [], v2frame: [], dist: [] };
    for (let j = 0; j < n; j++) {
      const target = { x: (0.05 + 0.9 * rng.uniform()) * W, y: (0.05 + 0.9 * rng.uniform()) * H };
      for (let k = 0; k < 15; k++) frame(offset, target);
      const p1 = [], p2 = [];
      let dist = 0;
      for (let k = 0; k < 30; k++) {
        const { lm, head } = frame(offset, target);
        dist = head.z;
        const f = V1F.extractFeatures(lm, sim.width / sim.height);
        const a = V1C.predict(v1cal.model, f);
        p1.push(a);
        const b = v2.predict(lm);
        if (b.valid) p2.push(b);
      }
      const err = p => Math.hypot(p.x - target.x, p.y - target.y);
      const mean = ps => ({ x: ps.reduce((s, p) => s + p.x, 0) / ps.length, y: ps.reduce((s, p) => s + p.y, 0) / ps.length });
      res.v1.push(err(mean(p1)));
      res.v2.push(err(mean(p2)));
      res.v1frame.push(...p1.map(err));
      res.v2frame.push(...p2.map(err));
      res.dist.push(dist);
    }
    return res;
  }
  return { test, v2report, v1cv: v1cal.cv.meanError, cmPerPx: screen.cmPerPx };
}

const avg = a => a.reduce((s, v) => s + v, 0) / a.length;
const med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

function run({ users = 6, irisNoisePx = 0.35, noisePx = 0.5 } = {}) {
  const rows = CONDITIONS.map(([name]) => ({ name, v1: [], v2: [], v1frame: [], v2frame: [], deg1: [], deg2: [] }));
  const sweep = [0, 3, 6, 9, 12, 15].map(dz => ({ dz, v1: [], v2: [] }));
  let cmPerPx = 0;
  for (let u = 1; u <= users; u++) {
    const user = makeUser(u, { irisNoisePx, noisePx });
    cmPerPx = user.cmPerPx;
    CONDITIONS.forEach(([, offset], c) => {
      const r = user.test(offset);
      rows[c].v1.push(...r.v1); rows[c].v2.push(...r.v2);
      rows[c].v1frame.push(...r.v1frame); rows[c].v2frame.push(...r.v2frame);
      rows[c].deg1.push(...r.v1.map((e, i) => pxToDegrees(e, r.dist[i], cmPerPx)));
      rows[c].deg2.push(...r.v2.map((e, i) => pxToDegrees(e, r.dist[i], cmPerPx)));
    });
    sweep.forEach(s => { const r = user.test({ z: s.dz }, 10); s.v1.push(...r.v1); s.v2.push(...r.v2); });
  }
  return { rows, sweep, cmPerPx };
}

const fmt = v => (v > 9999 ? ">9999" : Math.round(v).toString()).padStart(6);

if (import.meta.url === `file://${process.argv[1]}`) {
  const out = { screen: SCREEN, rest: REST, noise: {} };
  for (const [label, irisNoisePx, noisePx] of [["moderate", 0.35, 0.5], ["heavy", 1.0, 1.0]]) {
    const { rows, sweep } = run({ irisNoisePx, noisePx });
    console.log(`\n${label} jitter: iris ${irisNoisePx}px, face ${noisePx}px — median error of 1-second fixations (px on a ${SCREEN.cssWidth}x${SCREEN.cssHeight} screen)`);
    console.log("Condition".padEnd(40), "    v1    v2   v1°   v2°   | per-frame v1  v2");
    for (const r of rows) {
      console.log(r.name.padEnd(40), fmt(med(r.v1)), fmt(med(r.v2)), med(r.deg1).toFixed(1).padStart(5), med(r.deg2).toFixed(1).padStart(5), "  |", fmt(med(r.v1frame)), fmt(med(r.v2frame)));
    }
    console.log("\nLean-back sweep (median px):", sweep.map(s => `${s.dz}cm: v1 ${Math.round(med(s.v1))} / v2 ${Math.round(med(s.v2))}`).join("  "));
    out.noise[label] = { irisNoisePx, noisePx,
      conditions: rows.map(r => ({ name: r.name, v1: med(r.v1), v2: med(r.v2), v1deg: med(r.deg1), v2deg: med(r.deg2), v1frame: med(r.v1frame), v2frame: med(r.v2frame) })),
      leanBack: sweep.map(s => ({ dz: s.dz, v1: med(s.v1), v2: med(s.v2) })),
    };
  }
  mkdirSync(new URL("../docs/", import.meta.url), { recursive: true });
  writeFileSync(new URL("../docs/benchmark.json", import.meta.url), JSON.stringify(out, null, 2));
}
