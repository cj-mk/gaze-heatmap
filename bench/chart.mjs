// Draws docs/benchmark.svg from docs/benchmark.json (no dependencies).
//   node bench/chart.mjs
import { readFileSync, writeFileSync } from "node:fs";

const data = JSON.parse(readFileSync(new URL("../docs/benchmark.json", import.meta.url)));
const rows = data.noise.moderate.conditions;
const C = { surface: "#ffffff", text: "#191919", muted: "#666666", grid: "#e6e6e6", v1: "#257de0", v2: "#f47230" };
const W = 760, left = 250, right = 70, top = 78, rowH = 40, barH = 11, gap = 2;
const H = top + rows.length * rowH + 50;
const max = Math.ceil(Math.max(...rows.map(r => r.v1)) / 100) * 100;
const x = v => left + (v / max) * (W - left - right);
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

// Bar with 4px rounded data-end, square at the baseline.
const bar = (y, v, fill) => {
  const x0 = left, x1 = Math.max(x(v), x0 + 4), r = 4;
  return `<path d="M${x0},${y} H${x1 - r} Q${x1},${y} ${x1},${y + r} V${y + barH - r} Q${x1},${y + barH} ${x1 - r},${y + barH} H${x0} Z" fill="${fill}"/>`;
};

let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">
<rect width="${W}" height="${H}" fill="${C.surface}"/>
<text x="20" y="30" font-size="17" font-weight="600" fill="${C.text}">Gaze error after moving your head (simulated users, lower is better)</text>
<text x="20" y="52" font-size="12.5" fill="${C.muted}">Median error of a 1-second fixation, px on a 1440×900 laptop screen · 6 users × 20 new points per condition</text>
<g font-size="12" fill="${C.text}">
  <rect x="${W - 330}" y="60" width="12" height="12" rx="2" fill="${C.v1}"/><text x="${W - 313}" y="70">v1 (2-D features)</text>
  <rect x="${W - 190}" y="60" width="12" height="12" rx="2" fill="${C.v2}"/><text x="${W - 173}" y="70">v2 (3-D head + eyes)</text>
</g>`;
for (let v = 0; v <= max; v += 100) {
  svg += `<line x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${top + rows.length * rowH}" stroke="${C.grid}" stroke-width="1"/>`;
  svg += `<text x="${x(v)}" y="${top + rows.length * rowH + 18}" font-size="11" fill="${C.muted}" text-anchor="middle">${v}</text>`;
}
svg += `<text x="${(left + W - right) / 2}" y="${top + rows.length * rowH + 38}" font-size="11.5" fill="${C.muted}" text-anchor="middle">median error (px)</text>`;
rows.forEach((r, i) => {
  const y0 = top + i * rowH + (rowH - (2 * barH + gap)) / 2;
  svg += `<text x="${left - 12}" y="${y0 + barH + 4}" font-size="12.5" fill="${C.text}" text-anchor="end">${esc(r.name)}</text>`;
  svg += bar(y0, r.v1, C.v1) + bar(y0 + barH + gap, r.v2, C.v2);
  svg += `<text x="${x(r.v1) + 6}" y="${y0 + barH - 1.5}" font-size="11" fill="${C.text}">${Math.round(r.v1)}</text>`;
  svg += `<text x="${x(r.v2) + 6}" y="${y0 + 2 * barH + gap - 1.5}" font-size="11" fill="${C.text}">${Math.round(r.v2)}</text>`;
});
svg += `<line x1="${left}" x2="${left}" y1="${top}" y2="${top + rows.length * rowH}" stroke="${C.muted}" stroke-width="1"/></svg>\n`;
writeFileSync(new URL("../docs/benchmark.svg", import.meta.url), svg);
console.log("wrote docs/benchmark.svg");
