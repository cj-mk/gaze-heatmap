import { test } from "node:test";
import assert from "node:assert/strict";
import { detectFixations, dispersion, readingStats } from "../src/fixations.js";

test("dispersion of a box", () => {
  assert.equal(dispersion([{ x: 0, y: 0 }, { x: 10, y: 5 }, { x: 3, y: 2 }]), 15);
});

// 30 Hz samples: three 300 ms fixations joined by fast saccades.
function scan() {
  const s = [];
  let t = 0;
  const fix = (x, y, n) => { for (let i = 0; i < n; i++) s.push({ x: x + (i % 3) - 1, y: y + (i % 2), t: (t += 33) }); };
  const sac = (x, y) => s.push({ x, y, t: (t += 33) });
  fix(100, 100, 9); sac(250, 100); fix(400, 100, 9); sac(260, 140); fix(120, 160, 9);
  return s;
}

test("I-DT finds three fixations at the right places", () => {
  const f = detectFixations(scan(), { maxDispersion: 30, minDuration: 100 });
  assert.equal(f.length, 3);
  assert.ok(Math.abs(f[0].x - 100) < 2 && Math.abs(f[1].x - 400) < 2 && Math.abs(f[2].x - 120) < 2);
  assert.ok(f.every(x => x.duration >= 100));
});

test("pure saccade noise has no fixations", () => {
  const s = Array.from({ length: 30 }, (_, i) => ({ x: i * 100, y: 0, t: i * 33 }));
  assert.equal(detectFixations(s, { maxDispersion: 30 }).length, 0);
});

test("reading stats: forward saccades, a regression and a return sweep", () => {
  const f = [
    { x: 100, y: 100, duration: 200 },
    { x: 250, y: 102, duration: 200 }, // forward
    { x: 400, y: 98, duration: 200 },  // forward
    { x: 260, y: 101, duration: 200 }, // regression (back along the same line)
    { x: 500, y: 100, duration: 200 }, // forward
    { x: 90, y: 140, duration: 200 },  // return sweep to the next line
  ];
  const st = readingStats(f, { lineHeight: 32 });
  assert.equal(st.fixations, 6);
  assert.equal(st.forwardSaccades, 3);
  assert.equal(st.regressions, 1);
  assert.equal(st.returnSweeps, 1);
  assert.equal(st.meanFixationMs, 200);
});
