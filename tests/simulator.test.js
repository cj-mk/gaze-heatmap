import { test } from "node:test";
import assert from "node:assert/strict";
import { FaceSimulator, makeRng } from "../src/simulator.js";

const rest = { yaw: 0, pitch: 0, roll: 0, x: 0, y: 7, z: 60 };

test("produces 478 MediaPipe-style normalised landmarks", () => {
  const lm = new FaceSimulator().render(rest, [0, 10, 0]);
  assert.equal(lm.length, 478);
  for (const p of lm) assert.ok(p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1);
});

test("same seed -> same frames (reproducible experiments)", () => {
  const a = new FaceSimulator({ seed: 5 }).render(rest, [0, 10, 0]);
  const b = new FaceSimulator({ seed: 5 }).render(rest, [0, 10, 0]);
  assert.deepEqual(a[468], b[468]);
});

test("looking right moves the irises right in the image, not the face", () => {
  const sim = new FaceSimulator({ noisePx: 0, irisNoisePx: 0, blinkRate: 0 });
  const a = sim.render(rest, [-15, 10, 0]), b = sim.render(rest, [15, 10, 0]);
  assert.ok(b[468].x > a[468].x && b[473].x > a[473].x);
  assert.equal(a[1].x, b[1].x); // nose tip unaffected
});

test("moving the head back shrinks the face", () => {
  const sim = new FaceSimulator({ noisePx: 0, irisNoisePx: 0, blinkRate: 0 });
  const span = lm => Math.abs(lm[234].x - lm[454].x);
  assert.ok(span(sim.render({ ...rest, z: 80 }, [0, 10, 0])) < span(sim.render(rest, [0, 10, 0])));
});

test("a blink closes the eyelids", () => {
  const sim = new FaceSimulator({ noisePx: 0, irisNoisePx: 0, blinkRate: 0 });
  const open = sim.render(rest, [0, 10, 0]);
  sim.blinkUntil = 1e9;
  const shut = sim.render(rest, [0, 10, 0], 0);
  assert.ok(Math.abs(shut[159].y - shut[145].y) < Math.abs(open[159].y - open[145].y) / 2);
});

test("rng is uniform-ish", () => {
  const r = makeRng(1);
  const m = Array.from({ length: 2000 }, r.uniform).reduce((a, b) => a + b, 0) / 2000;
  assert.ok(Math.abs(m - 0.5) < 0.03);
});
