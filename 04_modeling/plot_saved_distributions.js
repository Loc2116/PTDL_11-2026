/* Vẽ phân phối từ dự đoán Test đã lưu, không huấn luyện lại mô hình. */
const fs = require("fs");
const path = require("path");

const root = __dirname;
const outDir = path.join(root, "figures", "distributions");
fs.mkdirSync(outDir, { recursive: true });

function parseCsv(file) {
  const input = fs.readFileSync(file, "utf8").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    if (ch === '"') {
      if (quoted && input[i + 1] === '"') {
        field += '"';
        i += 1;
      } else {
        quoted = !quoted;
      }
    } else if (ch === "," && !quoted) {
      row.push(field);
      field = "";
    } else if ((ch === "\n" || ch === "\r") && !quoted) {
      if (ch === "\r" && input[i + 1] === "\n") i += 1;
      row.push(field);
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field || row.length) {
    row.push(field);
    rows.push(row);
  }
  const header = rows.shift();
  return { header, rows };
}

function xml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;",
    '"': "&quot;", "'": "&apos;",
  })[c]);
}

function kde(vals, grid, bandwidth) {
  const n = vals.length;
  const factor = 1 / (n * bandwidth * Math.sqrt(2 * Math.PI));
  return grid.map((x) => {
    let sum = 0;
    for (const v of vals) {
      const z = (x - v) / bandwidth;
      sum += Math.exp(-0.5 * z * z);
    }
    return sum * factor;
  });
}

function panel(x, y, width, height, actual, predicted, maxX, label) {
  const left = 55;
  const right = 15;
  const top = 35;
  const bottom = 42;
  const pw = width - left - right;
  const ph = height - top - bottom;
  const grid = Array.from({ length: 181 }, (_, i) => maxX * i / 180);
  const sorted = [...actual].sort((a, b) => a - b);
  const q1 = sorted[Math.floor(0.25 * (sorted.length - 1))];
  const q3 = sorted[Math.floor(0.75 * (sorted.length - 1))];
  const mean = actual.reduce((a, v) => a + v, 0) / actual.length;
  const bw = Math.max(0.04, 0.9 * Math.min(
    Math.sqrt(actual.reduce((a, v) => a + (v - mean) ** 2, 0) / actual.length),
    (q3 - q1) / 1.34
  ) * actual.length ** (-0.2));
  const a = kde(actual, grid, bw);
  const p = kde(predicted, grid, bw);
  const ymax = Math.max(...a, ...p) * 1.1;
  const line = (ys) => ys.map((v, i) => {
    const xx = x + left + i * pw / 180;
    const yy = y + top + ph - v * ph / ymax;
    return (i ? "L" : "M") + xx.toFixed(1) + "," + yy.toFixed(1);
  }).join(" ");
  let s = `<g font-family="Arial,sans-serif" font-size="12" fill="#283442">`;
  s += `<text x="${x + left}" y="${y + 18}" font-size="16" font-weight="bold">${xml(label)}</text>`;
  s += `<path d="M${x + left},${y + top}V${y + top + ph}H${x + left + pw}" fill="none" stroke="#617080"/>`;
  for (let i = 0; i <= 4; i += 1) {
    const xx = x + left + pw * i / 4;
    const val = maxX * i / 4;
    s += `<line x1="${xx}" x2="${xx}" y1="${y + top + ph}" y2="${y + top + ph + 5}" stroke="#617080"/>`;
    s += `<text x="${xx}" y="${y + top + ph + 21}" text-anchor="middle">${val.toFixed(maxX < 10 ? 1 : 0)}</text>`;
  }
  s += `<path d="${line(a)}" fill="none" stroke="#1769aa" stroke-width="2.5"/>`;
  s += `<path d="${line(p)}" fill="none" stroke="#dc5c37" stroke-width="2.5"/>`;
  s += "</g>";
  return s;
}

function draw(file, title, actualRaw, predRaw) {
  const actual = actualRaw.map(Number);
  const pred = predRaw.map(Number);
  if (actual.some((v) => !Number.isFinite(v)) ||
      pred.some((v) => !Number.isFinite(v))) {
    throw new Error(`Giá trị không hợp lệ: ${title}`);
  }
  const aLog = actual.map((v) => Math.log1p(Math.max(0, v)));
  const pLog = pred.map((v) => Math.log1p(Math.max(0, v)));
  const maxLog = Math.ceil(Math.max(...aLog, ...pLog) * 10) / 10;
  const aZoom = actual.filter((v) => v <= 80);
  const pZoom = pred.filter((v) => v <= 80);
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="430" viewBox="0 0 1120 430">`;
  svg += `<rect width="1120" height="430" fill="#fff"/>`;
  svg += `<text x="28" y="28" font-family="Arial,sans-serif" font-size="20" font-weight="bold" fill="#182636">${xml(title)}</text>`;
  svg += panel(20, 45, 535, 320, aLog, pLog, maxLog, "log1p(giá), toàn bộ 364 tin");
  svg += panel(565, 45, 535, 320, aZoom, pZoom, 80, "Giá gốc, vùng 0-80 tỷ");
  svg += `<g font-family="Arial,sans-serif" font-size="13" fill="#283442">`;
  svg += `<line x1="390" x2="420" y1="397" y2="397" stroke="#1769aa" stroke-width="3"/><text x="427" y="402">Giá thực</text>`;
  svg += `<line x1="550" x2="580" y1="397" y2="397" stroke="#dc5c37" stroke-width="3"/><text x="587" y="402">Dự đoán</text>`;
  svg += `</g></svg>`;
  fs.writeFileSync(file, svg, "utf8");
}

function safeName(s) {
  return s.replace(/[^a-zA-Z0-9_]+/g, "_").toLowerCase();
}

const benchmark = parseCsv(path.join(root, "results", "test_predictions.csv"));
const bidx = Object.fromEntries(benchmark.header.map((v, i) => [v, i]));
const actualB = benchmark.rows.map((r) => r[bidx.gia_ty]);
const benchmarkNames = benchmark.header
  .filter((h) => h.startsWith("pred_ty_"))
  .map((h) => h.slice("pred_ty_".length));
for (const name of benchmarkNames) {
  const pred = benchmark.rows.map((r) => r[bidx[`pred_ty_${name}`]]);
  draw(path.join(outDir, `benchmark_${safeName(name)}.svg`),
    `Benchmark: ${name}`, actualB, pred);
}

const tail = parseCsv(path.join(root, "results", "tail_improvement_test_predictions.csv"));
const tidx = Object.fromEntries(tail.header.map((v, i) => [v, i]));
const actualT = tail.rows.map((r) => r[tidx.gia_ty]);
const tailNames = tail.header
  .filter((h) => h.startsWith("pred_"))
  .map((h) => h.slice("pred_".length));
for (const name of tailNames) {
  const pred = tail.rows.map((r) => r[tidx[`pred_${name}`]]);
  draw(path.join(outDir, `tail_${safeName(name)}.svg`),
    `Tail: ${name}`, actualT, pred);
}

console.log(`Đã vẽ ${benchmarkNames.length} benchmark và ${tailNames.length} tail distribution plot.`);
