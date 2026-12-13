// Pure-JavaScript forward pass of the Vision Looped MoE Transformer
// (github.com/alfredplpl/Vision-Looped-MoE-Transfomer, MIT): a conv stem turns a 512x512
// RGB image into 16x16 patch tokens + a class token, ONE Transformer block (attention +
// top-1 mixture of 64 expert MLPs) is applied `loops` times with shared weights, and a
// linear head reads the class token. Written from the PyTorch model's definition; the
// demo's Node test checks it against PyTorch.

const SQRT1_2 = Math.SQRT1_2;

// erf with |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev fit).
function erf(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}
const gelu = (x) => 0.5 * x * (1 + erf(x * SQRT1_2));

// y[n, out] = x[n, inp] @ W[out, inp]^T + b
function linear(x, n, inp, W, b, out, y = new Float32Array(n * out)) {
  for (let r = 0; r < n; r++) {
    const xo = r * inp, yo = r * out;
    for (let o = 0; o < out; o++) {
      const wo = o * inp;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
      for (; i + 3 < inp; i += 4) {
        s0 += x[xo + i] * W[wo + i];
        s1 += x[xo + i + 1] * W[wo + i + 1];
        s2 += x[xo + i + 2] * W[wo + i + 2];
        s3 += x[xo + i + 3] * W[wo + i + 3];
      }
      for (; i < inp; i++) s0 += x[xo + i] * W[wo + i];
      y[yo + o] = s0 + s1 + s2 + s3 + (b ? b[o] : 0);
    }
  }
  return y;
}

function layerNorm(x, n, d, g, b, eps = 1e-5) {
  const y = new Float32Array(n * d);
  for (let r = 0; r < n; r++) {
    const o = r * d;
    let m = 0;
    for (let i = 0; i < d; i++) m += x[o + i];
    m /= d;
    let v = 0;
    for (let i = 0; i < d; i++) { const t = x[o + i] - m; v += t * t; }
    const inv = 1 / Math.sqrt(v / d + eps);
    for (let i = 0; i < d; i++) y[o + i] = (x[o + i] - m) * inv * g[i] + b[i];
  }
  return y;
}

export function softmaxInPlace(a, off = 0, len = a.length) {
  let m = -Infinity;
  for (let i = 0; i < len; i++) if (a[off + i] > m) m = a[off + i];
  let s = 0;
  for (let i = 0; i < len; i++) { const e = Math.exp(a[off + i] - m); a[off + i] = e; s += e; }
  for (let i = 0; i < len; i++) a[off + i] /= s;
  return a;
}

export function topK(p, k) {
  const idx = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, k);
  return idx.map((i) => ({ index: i, p: p[i] }));
}

export class VisionLoopedMoE {
  constructor(state, meta = {}) {
    const g = (k) => { if (!state[k]) throw new Error(`missing weight ${k}`); return state[k]; };
    this.w = {
      cls: g("cls_token").data, pos: g("position").data,
      c1w: g("patch_embedding.0.weight").data, c1b: g("patch_embedding.0.bias").data,
      c2w: g("patch_embedding.2.weight").data, c2b: g("patch_embedding.2.bias").data,
      ln1g: g("block.attention_norm.weight").data, ln1b: g("block.attention_norm.bias").data,
      qkvw: g("block.attention.in_proj_weight").data, qkvb: g("block.attention.in_proj_bias").data,
      ow: g("block.attention.out_proj.weight").data, ob: g("block.attention.out_proj.bias").data,
      ln2g: g("block.moe_norm.weight").data, ln2b: g("block.moe_norm.bias").data,
      rw: g("block.moe.router.weight").data, rb: g("block.moe.router.bias").data,
      lnfg: g("norm.weight").data, lnfb: g("norm.bias").data,
      hw: g("head.weight").data, hb: g("head.bias").data,
    };
    this.width = g("cls_token").shape[2];
    this.stemCh = g("patch_embedding.0.weight").shape[0];
    this.numClasses = g("head.weight").shape[0];
    this.experts = [];
    for (let e = 0; ; e++) {
      const k = `block.moe.experts.${e}.0.weight`;
      if (!state[k]) break;
      this.experts.push({
        w1: state[k].data, b1: state[`block.moe.experts.${e}.0.bias`].data,
        w2: state[`block.moe.experts.${e}.2.weight`].data, b2: state[`block.moe.experts.${e}.2.bias`].data,
      });
    }
    this.hidden = state["block.moe.experts.0.0.weight"].shape[0];
    this.heads = meta.heads ?? (this.width === 256 ? 8 : 4); // the repo's MODEL_SIZES
    this.trainedLoops = meta.loops ?? 3;
    this.classes = meta.classes ?? Array.from({ length: this.numClasses }, (_, i) => String(i));
  }

  // rgb: Uint8 / Uint8Clamped array, 512*512 pixels, `channels` per pixel (3 = RGB, 4 = RGBA).
  patchTokens(rgb, channels = 4) {
    const S = 512, s1 = 4, H1 = S / s1, C1 = this.stemCh, D = this.width, P = 16, s2 = 8;
    const { c1w, c1b, c2w, c2b } = this.w;
    const x = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++) {
      for (let c = 0; c < 3; c++) x[c * S * S + i] = rgb[i * channels + c] * (2 / 255) - 1;
    }
    const h1 = new Float32Array(C1 * H1 * H1);
    for (let c = 0; c < C1; c++) {
      for (let oy = 0; oy < H1; oy++) for (let ox = 0; ox < H1; ox++) {
        let s = c1b[c];
        for (let ci = 0; ci < 3; ci++) for (let ky = 0; ky < s1; ky++) {
          const xo = ci * S * S + (oy * s1 + ky) * S + ox * s1, wo = ((c * 3 + ci) * s1 + ky) * s1;
          for (let kx = 0; kx < s1; kx++) s += c1w[wo + kx] * x[xo + kx];
        }
        h1[(c * H1 + oy) * H1 + ox] = gelu(s);
      }
    }
    const K = C1 * s2 * s2, col = new Float32Array(P * P * K);
    for (let py = 0; py < P; py++) for (let px = 0; px < P; px++) {
      const o = (py * P + px) * K;
      for (let ci = 0; ci < C1; ci++) for (let ky = 0; ky < s2; ky++) for (let kx = 0; kx < s2; kx++) {
        col[o + (ci * s2 + ky) * s2 + kx] = h1[(ci * H1 + py * s2 + ky) * H1 + px * s2 + kx];
      }
    }
    const patches = linear(col, P * P, K, c2w, c2b, D);
    const N = P * P + 1, t = new Float32Array(N * D);
    t.set(this.w.cls, 0);
    t.set(patches, D);
    for (let i = 0; i < N * D; i++) t[i] += this.w.pos[i];
    return t;
  }

  attention(t, N) {
    const D = this.width, Hn = this.heads, hd = D / Hn, w = this.w;
    const xn = layerNorm(t, N, D, w.ln1g, w.ln1b);
    const qkv = linear(xn, N, D, w.qkvw, w.qkvb, 3 * D);
    const ctx = new Float32Array(N * D), sc = new Float32Array(N), scale = 1 / Math.sqrt(hd);
    for (let h = 0; h < Hn; h++) {
      for (let i = 0; i < N; i++) {
        const qo = i * 3 * D + h * hd;
        for (let j = 0; j < N; j++) {
          const ko = j * 3 * D + D + h * hd;
          let s = 0;
          for (let d = 0; d < hd; d++) s += qkv[qo + d] * qkv[ko + d];
          sc[j] = s * scale;
        }
        softmaxInPlace(sc, 0, N);
        const co = i * D + h * hd;
        for (let j = 0; j < N; j++) {
          const vo = j * 3 * D + 2 * D + h * hd, a = sc[j];
          for (let d = 0; d < hd; d++) ctx[co + d] += a * qkv[vo + d];
        }
      }
    }
    const out = linear(ctx, N, D, w.ow, w.ob, D);
    for (let i = 0; i < N * D; i++) t[i] += out[i];
  }

  moe(t, N) {
    const D = this.width, E = this.experts.length, F = this.hidden, w = this.w;
    const xn = layerNorm(t, N, D, w.ln2g, w.ln2b);
    const logits = linear(xn, N, D, w.rw, w.rb, E);
    const routes = new Int16Array(N), gates = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      softmaxInPlace(logits, i * E, E);
      let best = 0;
      for (let e = 1; e < E; e++) if (logits[i * E + e] > logits[i * E + best]) best = e;
      routes[i] = best; gates[i] = logits[i * E + best];
    }
    const hbuf = new Float32Array(F), ybuf = new Float32Array(D);
    for (let i = 0; i < N; i++) {
      const ex = this.experts[routes[i]], xi = xn.subarray(i * D, (i + 1) * D);
      linear(xi, 1, D, ex.w1, ex.b1, F, hbuf);
      for (let f = 0; f < F; f++) hbuf[f] = gelu(hbuf[f]);
      linear(hbuf, 1, F, ex.w2, ex.b2, D, ybuf);
      const g = gates[i];
      for (let d = 0; d < D; d++) t[i * D + d] += g * ybuf[d];
    }
    return { routes, gates };
  }

  classify(t) {
    const D = this.width, w = this.w;
    const z = layerNorm(t.subarray(0, D), 1, D, w.lnfg, w.lnfb);
    return linear(z, 1, D, w.hw, w.hb, this.numClasses);
  }

  // Runs `loops` block applications; after each one, reports the expert routing of every
  // token and the class prediction read from the class token at that point.
  // onLoop({loop, routes, gates, logits, ms}) may be async (e.g. to post progress).
  async run(rgb, { loops = this.trainedLoops, channels = 4, onLoop } = {}) {
    const N = 257;
    let t0 = performance.now();
    const t = this.patchTokens(rgb, channels);
    const stemMs = performance.now() - t0;
    const perLoop = [];
    for (let l = 0; l < loops; l++) {
      t0 = performance.now();
      this.attention(t, N);
      const { routes, gates } = this.moe(t, N);
      const logits = this.classify(t);
      const r = { loop: l + 1, routes, gates, logits, ms: performance.now() - t0 };
      perLoop.push(r);
      if (onLoop) await onLoop(r);
    }
    return { stemMs, perLoop };
  }
}
