// Evidence heat map. The class logits are exactly the mean of tokenLogits over patches
// (plus a bias). For class k, patch i's score is tokenLogits[i, k] minus the mean of its
// row over all classes (how much more it pushes k than an average class), then minus the
// mean of that over all patches (how much more than an average patch), so uniform
// background does not light up.
export function evidence(tokenLogits, C, k) {
  const N = tokenLogits.length / C, out = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let m = 0;
    for (let c = 0; c < C; c++) m += tokenLogits[i * C + c];
    out[i] = tokenLogits[i * C + k] - m / C;
  }
  let mean = 0;
  for (const v of out) mean += v;
  mean /= N;
  for (let i = 0; i < N; i++) out[i] -= mean;
  return out;
}

// Paints the map on a canvas of any size as grid x grid cells: orange = pushes class k,
// blue = pushes against it; opacity scales with |score| / max |score|.
export function paint(canvas, ev, grid, maxAlpha = 0.6) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  let mx = 1e-6;
  for (const v of ev) mx = Math.max(mx, Math.abs(v));
  for (let i = 0; i < ev.length; i++) {
    const a = Math.min(1, Math.abs(ev[i]) / mx) * maxAlpha;
    if (a < 0.04) continue;
    ctx.fillStyle = ev[i] > 0 ? `rgba(255,140,0,${a})` : `rgba(40,120,255,${a})`;
    const x = i % grid, y = Math.floor(i / grid);
    ctx.fillRect((x * w) / grid, (y * h) / grid, w / grid, h / grid);
  }
}
