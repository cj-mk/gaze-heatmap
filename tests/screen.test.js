import { test } from "node:test";
import assert from "node:assert/strict";
import { Screen, guessDiagonal, viewportOffset } from "../src/screen.js";

test("cm per px from the diagonal", () => {
  const s = new Screen({ cssWidth: 1440, cssHeight: 900, diagonalInches: 13.3 });
  assert.ok(Math.abs(s.cmPerPx - (13.3 * 2.54) / Math.hypot(1440, 900)) < 1e-12);
});

test("screen <-> camera round trip; camera sits above the top-centre", () => {
  const s = new Screen({ cssWidth: 1000, cssHeight: 600, diagonalInches: 15 });
  const p = { x: 123, y: 456 };
  const q = s.toScreen(s.toCamera(p));
  assert.ok(Math.abs(q.x - p.x) < 1e-9 && Math.abs(q.y - p.y) < 1e-9);
  const top = s.toCamera({ x: 500, y: 0 });
  assert.equal(top[0], 0);
  assert.equal(top[1], s.cameraAboveCm);
});

test("diagonal guess knows common MacBook resolutions", () => {
  assert.equal(guessDiagonal(1470, 956), 13.6);
  assert.equal(guessDiagonal(1728, 1117), 16);
});

test("viewport offset adds the browser toolbar", () => {
  assert.deepEqual(viewportOffset({ screenX: 10, screenY: 20, outerHeight: 900, innerHeight: 800, outerWidth: 1000, innerWidth: 1000 }), { x: 10, y: 120 });
});
