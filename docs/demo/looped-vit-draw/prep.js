// Turns a drawing (strokes) or a camera image of ink on paper into the model input: a
// 28x28 white-on-black image placed in the middle of 32x32 (2 px of padding, as in
// training), returned as RGBA bytes. Two styles, matching the training data:
// * "mnist": the ink's bounding box scaled to fit 20x20 (aspect kept), then shifted so the
//   centre of mass is at the image centre (the MNIST convention);
// * "quickdraw": the bounding box scaled to fit 26x26 and centred (as the QuickDraw
//   28x28 bitmaps look: the longer side spans pixels ~1-26).
const SS = 4; // supersampling for rendering strokes

export const STYLE = {
  mnist: { box: 20, width: 2.2, com: true },
  quickdraw: { box: 26, width: 1.2, com: false },
};

function toInput(gray28) {
  const out = new Uint8ClampedArray(32 * 32 * 4);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const v = gray28[y * 28 + x], o = ((y + 2) * 32 + x + 2) * 4;
    out[o] = out[o + 1] = out[o + 2] = v; out[o + 3] = 255;
  }
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  return out;
}

function shiftToCentreOfMass(g) {
  let s = 0, sx = 0, sy = 0;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) { const v = g[y * 28 + x]; s += v; sx += v * x; sy += v * y; }
  if (!s) return g;
  const dx = Math.round(13.5 - sx / s), dy = Math.round(13.5 - sy / s);
  const out = new Uint8ClampedArray(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const X = x - dx, Y = y - dy;
    if (X >= 0 && X < 28 && Y >= 0 && Y < 28) out[y * 28 + x] = g[Y * 28 + X];
  }
  return out;
}

const work = document.createElement("canvas");
work.width = work.height = 28 * SS;
const wctx = work.getContext("2d", { willReadFrequently: true });
const c28 = document.createElement("canvas");
c28.width = c28.height = 28;
const ctx28 = c28.getContext("2d", { willReadFrequently: true });

function downsample() {
  ctx28.imageSmoothingEnabled = true; ctx28.imageSmoothingQuality = "high";
  ctx28.clearRect(0, 0, 28, 28);
  ctx28.drawImage(work, 0, 0, 28 * SS, 28 * SS, 0, 0, 28, 28);
  const d = ctx28.getImageData(0, 0, 28, 28).data, g = new Uint8ClampedArray(784);
  for (let i = 0; i < 784; i++) g[i] = d[i * 4];
  return g;
}

// strokes: [[{x, y}, ...], ...] in any coordinates. Returns null when there is no ink.
export function fromStrokes(strokes, style) {
  const st = STYLE[style];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) for (const p of s) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
  if (!isFinite(x0)) return null;
  const span = Math.max(x1 - x0, y1 - y0, 1e-6);
  const inner = st.box - st.width; // keep the stroke width inside the box
  const k = (inner * SS) / span;
  const ox = (28 * SS - (x1 - x0) * k) / 2, oy = (28 * SS - (y1 - y0) * k) / 2;
  wctx.fillStyle = "#000"; wctx.fillRect(0, 0, work.width, work.height);
  wctx.strokeStyle = "#fff"; wctx.fillStyle = "#fff";
  wctx.lineWidth = st.width * SS; wctx.lineCap = "round"; wctx.lineJoin = "round";
  for (const s of strokes) {
    const P = s.map((p) => [ox + (p.x - x0) * k, oy + (p.y - y0) * k]);
    if (P.length === 1) { wctx.beginPath(); wctx.arc(P[0][0], P[0][1], wctx.lineWidth / 2, 0, 2 * Math.PI); wctx.fill(); continue; }
    wctx.beginPath(); wctx.moveTo(P[0][0], P[0][1]);
    for (const [x, y] of P.slice(1)) wctx.lineTo(x, y);
    wctx.stroke();
  }
  let g = downsample();
  if (st.com) g = shiftToCentreOfMass(g);
  return toInput(g);
}

// Camera: dark ink on light paper inside the centre square of `src` (video or image).
// Ink = pixels clearly darker than the local paper brightness; returns null if none.
const cam = document.createElement("canvas");
cam.width = cam.height = 112;
const cctx = cam.getContext("2d", { willReadFrequently: true });
export function fromPaper(src, w, h, style) {
  const s = Math.min(w, h);
  cctx.imageSmoothingEnabled = true; cctx.imageSmoothingQuality = "high";
  cctx.drawImage(src, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 112, 112);
  const d = cctx.getImageData(0, 0, 112, 112).data, N = 112;
  const lum = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) lum[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  // paper level: 80th percentile of brightness; ink: darker than paper by > 25 % of it
  const sorted = Float32Array.from(lum).sort();
  const paper = sorted[Math.floor(0.8 * sorted.length)];
  const ink = new Float32Array(N * N);
  let x0 = N, y0 = N, x1 = -1, y1 = -1, count = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const v = (paper - lum[y * N + x]) / Math.max(paper, 1);
    const a = Math.min(1, Math.max(0, (v - 0.25) / 0.2));
    ink[y * N + x] = a;
    if (a > 0.5) { count++; x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  }
  if (count < 8) return { input: null, ink };
  const st = STYLE[style];
  const span = Math.max(x1 - x0 + 1, y1 - y0 + 1);
  const img = wctx.createImageData(N, N);
  for (let i = 0; i < N * N; i++) { const v = Math.round(255 * ink[i]); img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255; }
  cctx.putImageData(img, 0, 0);
  const k = (st.box * SS) / span;
  wctx.fillStyle = "#000"; wctx.fillRect(0, 0, work.width, work.height);
  wctx.imageSmoothingEnabled = true; wctx.imageSmoothingQuality = "high";
  const dw = (x1 - x0 + 1) * k, dh = (y1 - y0 + 1) * k;
  wctx.drawImage(cam, x0, y0, x1 - x0 + 1, y1 - y0 + 1, (28 * SS - dw) / 2, (28 * SS - dh) / 2, dw, dh);
  let g = downsample();
  if (st.com) g = shiftToCentreOfMass(g);
  return { input: toInput(g), ink };
}
