// Pure-JS forward pass of this repo's looped ViT (Phase 8, CIFAR-10):
// 4x4 patches -> linear + learned position -> prelude -> shared block x T (input
// injection "add") -> coda -> LayerNorm -> mean over patches -> linear (10 classes).
// Pre-norm blocks, bidirectional attention, GELU MLP. After every loop the coda and the
// head are run on a copy of the state, so the prediction is available loop by loop and
// the run can stop early once the softmax confidence reaches a threshold.
// The matrix multiplies use a WebAssembly SIMD kernel (kernel.c) when the browser has it,
// and plain JS otherwise; both give the same results up to float rounding order.
import { KERNEL_WASM_B64 } from "./kernel.wasm.js";

function loadKernel(bytesNeeded) {
  try {
    const bytes = Uint8Array.from(atob(KERNEL_WASM_B64), (c) => c.charCodeAt(0));
    const memory = new WebAssembly.Memory({ initial: Math.ceil((bytesNeeded + (1 << 20)) / 65536) });
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } });
    let top = (inst.exports.__heap_base.value + 15) & ~15;
    const alloc = (n) => {
      const a = new Float32Array(memory.buffer, top, n);
      top += (n * 4 + 15) & ~15;
      if (top > memory.buffer.byteLength) throw new Error("kernel memory too small");
      return a;
    };
    return { linear: inst.exports.linear, alloc };
  } catch (err) {
    return null; // no WebAssembly SIMD: plain JS path
  }
}

function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return out;
}

// erf with |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev fit).
function erf(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}

// Y[n, out] = X[n, inp] W[out, inp]^T + b. Register-blocked: 4 rows of X x 2 rows of W
// per inner loop, so each loaded weight is used 4 times. inp must be a multiple of 4.
function linear(X, n, inp, W, b, out, Y) {
  let i = 0;
  for (; i + 4 <= n; i += 4) {
    const x0 = i * inp, x1 = x0 + inp, x2 = x1 + inp, x3 = x2 + inp;
    let r = 0;
    for (; r + 2 <= out; r += 2) {
      const w0 = r * inp, w1 = w0 + inp;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (let c = 0; c < inp; c++) {
        const u = W[w0 + c], v = W[w1 + c];
        const p = X[x0 + c], q = X[x1 + c], s = X[x2 + c], t = X[x3 + c];
        a0 += p * u; a1 += q * u; a2 += s * u; a3 += t * u;
        c0 += p * v; c1 += q * v; c2 += s * v; c3 += t * v;
      }
      const b0 = b ? b[r] : 0, b1 = b ? b[r + 1] : 0;
      Y[i * out + r] = a0 + b0; Y[(i + 1) * out + r] = a1 + b0; Y[(i + 2) * out + r] = a2 + b0; Y[(i + 3) * out + r] = a3 + b0;
      Y[i * out + r + 1] = c0 + b1; Y[(i + 1) * out + r + 1] = c1 + b1; Y[(i + 2) * out + r + 1] = c2 + b1; Y[(i + 3) * out + r + 1] = c3 + b1;
    }
    for (; r < out; r++) for (let k = 0; k < 4; k++) Y[(i + k) * out + r] = dot(X, (i + k) * inp, W, r * inp, inp) + (b ? b[r] : 0);
  }
  for (; i < n; i++) for (let r = 0; r < out; r++) Y[i * out + r] = dot(X, i * inp, W, r * inp, inp) + (b ? b[r] : 0);
}

function dot(X, xo, W, wo, n) {
  let s = 0;
  for (let c = 0; c < n; c++) s += X[xo + c] * W[wo + c];
  return s;
}

// [r, c] -> [c, r]
function transpose(A, r, c, out) {
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out[j * r + i] = A[i * c + j];
  return out;
}

function layerNorm(X, n, d, w, b, Y, eps = 1e-5) {
  for (let i = 0; i < n; i++) {
    const o = i * d;
    let m = 0;
    for (let j = 0; j < d; j++) m += X[o + j];
    m /= d;
    let v = 0;
    for (let j = 0; j < d; j++) { const t = X[o + j] - m; v += t * t; }
    const inv = 1 / Math.sqrt(v / d + eps);
    for (let j = 0; j < d; j++) Y[o + j] = (X[o + j] - m) * inv * w[j] + b[j];
  }
}

export class LoopedViT {
  constructor(manifest, buffer, opts = {}) {
    const cfg = (this.cfg = manifest.config);
    if (cfg.arch !== "looped" || cfg.norm !== "layernorm" || cfg.input_injection !== "add" || cfg.loop_embedding !== "none" ||
        cfg.residual_scale !== "none" || (cfg.core_mlp && cfg.core_mlp !== "dense"))
      throw new Error("model options not supported by this demo");
    let floats = 0;
    for (const t of manifest.tensors) floats += t.shape.reduce((x, y) => x * y, 1);
    const d0 = cfg.d_model, N0 = (manifest.image_size / manifest.patch) ** 2;
    floats += 2 * floats + N0 * (16 * d0 + 2 * cfg.d_ff + 3 * 3 * manifest.patch ** 2 + 2 * N0); // transposes + activations
    this.kernel = opts.simd === false ? null : loadKernel(floats * 4);
    this.backend = this.kernel ? "wasm-simd" : "js";
    const alloc = this.kernel ? this.kernel.alloc : (n) => new Float32Array(n);
    this.alloc = alloc;
    const W = new Map();
    for (const t of manifest.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      const f = f16ToF32(new Uint16Array(buffer, t.offset, n));
      const v = alloc(n);
      v.set(f);
      W.set(t.name, v);
      if (this.kernel && t.shape.length === 2) { // [out, inp] -> transposed [inp, out]
        const [o, i] = t.shape, tr = alloc(n);
        for (let r = 0; r < o; r++) for (let c = 0; c < i; c++) tr[c * o + r] = f[r * i + c];
        W.set(t.name + ".T", tr);
      }
    }
    this.classes = manifest.classes;
    this.mean = manifest.mean; this.std = manifest.std;
    this.size = manifest.image_size; this.patch = manifest.patch;
    this.grid = this.size / this.patch;
    this.N = this.grid * this.grid;
    this.C_in = manifest.channels || 3; // 1 = grayscale, read from the red channel of the input
    this.P = this.C_in * this.patch * this.patch;
    const d = (this.d = cfg.d_model);
    this.H = cfg.n_heads; this.hd = d / this.H; this.ff = cfg.d_ff; this.C = this.classes.length;
    this.trainedLoops = cfg.num_loops;
    const lin = (p) => ({ W: W.get(`${p}.weight`), Wt: W.get(`${p}.weight.T`), b: W.get(`${p}.bias`) });
    const blk = (p) => ({
      ln1w: W.get(`${p}.ln1.weight`), ln1b: W.get(`${p}.ln1.bias`),
      qkv: lin(`${p}.attn.qkv`), proj: lin(`${p}.attn.proj`),
      ln2w: W.get(`${p}.ln2.weight`), ln2b: W.get(`${p}.ln2.bias`),
      fc1: lin(`${p}.mlp.fc1`), fc2: lin(`${p}.mlp.fc2`),
    });
    this.prelude = Array.from({ length: cfg.n_prelude }, (_, i) => blk(`prelude.${i}`));
    this.shared = Array.from({ length: cfg.n_shared }, (_, i) => blk(`shared.${i}`));
    this.coda = Array.from({ length: cfg.n_coda }, (_, i) => blk(`coda.${i}`));
    this.patchL = lin("patch_emb");
    this.pos = W.get("vis_pos");
    this.lnfW = W.get("norm_f.weight"); this.lnfB = W.get("norm_f.bias");
    this.headL = lin("head");
    const N = this.N;
    this.a = alloc(N * d); this.qkv = alloc(N * 3 * d); this.att = alloc(N * d);
    this.hid = alloc(N * this.ff); this.dec = alloc(N * d); this.patches = alloc(N * this.P);
    this.e = alloc(N * d); this.h = alloc(N * d);
    this.q = alloc(N * this.hd); this.kT = alloc(N * this.hd); this.v = alloc(N * this.hd);
    this.S = alloc(N * N); this.O = alloc(N * this.hd); this.tmp = new Float32Array(N * this.hd);
  }

  // Y = X L.W^T + L.b, on the SIMD kernel when shapes and buffers allow it.
  lin(X, n, inp, L, out, Y) {
    const k = this.kernel;
    if (k && L.Wt && n % 4 === 0 && out % 8 === 0 && X.buffer === L.Wt.buffer && Y.buffer === L.Wt.buffer)
      k.linear(X.byteOffset, n, inp, L.Wt.byteOffset, L.b ? L.b.byteOffset : 0, out, Y.byteOffset);
    else linear(X, n, inp, L.W, L.b, out, Y);
  }

  // Row-major [out, inp] copies for the plain-JS matmul (only used without the kernel).
  kRow(kT, N, hd) { return this.kernel ? null : transpose(kT, hd, N, this.tmp); }
  vRow(v, N, hd) { return this.kernel ? null : transpose(v, N, hd, this.tmp); }

  block(B, x) {
    const N = this.N, d = this.d, H = this.H, hd = this.hd, a = this.a, qkv = this.qkv, att = this.att;
    layerNorm(x, N, d, B.ln1w, B.ln1b, a);
    this.lin(a, N, d, B.qkv, 3 * d, qkv);
    // Per head: S = (Q / sqrt(hd)) K^T on the matmul kernel, softmax over keys, O = P V.
    const scale = 1 / Math.sqrt(hd), s3 = 3 * d, q = this.q, kT = this.kT, v = this.v, S = this.S, O = this.O;
    for (let h = 0; h < H; h++) {
      for (let i = 0; i < N; i++) for (let c = 0; c < hd; c++) {
        const src = i * s3 + h * hd + c;
        q[i * hd + c] = qkv[src] * scale; kT[c * N + i] = qkv[src + d]; v[i * hd + c] = qkv[src + 2 * d];
      }
      this.lin(q, N, hd, { W: this.kRow(kT, N, hd), Wt: kT }, N, S);
      for (let i = 0; i < N; i++) {
        const o = i * N;
        let mx = -Infinity;
        for (let j = 0; j < N; j++) if (S[o + j] > mx) mx = S[o + j];
        let sum = 0;
        for (let j = 0; j < N; j++) { const e = Math.exp(S[o + j] - mx); S[o + j] = e; sum += e; }
        const inv = 1 / sum;
        for (let j = 0; j < N; j++) S[o + j] *= inv;
      }
      this.lin(S, N, N, { W: this.vRow(v, N, hd), Wt: v }, hd, O);
      for (let i = 0; i < N; i++) for (let c = 0; c < hd; c++) att[i * d + h * hd + c] = O[i * hd + c];
    }
    this.lin(att, N, d, B.proj, d, a);
    for (let i = 0; i < N * d; i++) x[i] += a[i];
    layerNorm(x, N, d, B.ln2w, B.ln2b, a);
    this.lin(a, N, d, B.fc1, this.ff, this.hid);
    const hid = this.hid;
    for (let i = 0; i < N * this.ff; i++) { const v = hid[i]; hid[i] = 0.5 * v * (1 + erf(v * Math.SQRT1_2)); }
    this.lin(hid, N, this.ff, B.fc2, d, a);
    for (let i = 0; i < N * d; i++) x[i] += a[i];
  }

  // Coda + head on a copy of the state: class probabilities, and the per-patch logits
  // tokenLogits [N, C] = head(norm_f(x_i)) without bias. Because the classifier is linear
  // after mean pooling, logits = mean_i tokenLogits[i] + bias exactly, so a patch's row
  // says how much that patch pushes each class (used for the evidence heat map).
  decode(h) {
    const N = this.N, d = this.d, x = this.dec;
    x.set(h);
    for (const B of this.coda) this.block(B, x);
    layerNorm(x, N, d, this.lnfW, this.lnfB, this.a);
    const pooled = new Float32Array(d);
    for (let i = 0; i < N; i++) for (let j = 0; j < d; j++) pooled[j] += this.a[i * d + j];
    for (let j = 0; j < d; j++) pooled[j] /= N;
    const logits = new Float32Array(this.C);
    linear(pooled, 1, d, this.headL.W, this.headL.b, this.C, logits);
    let mx = -Infinity;
    for (const v of logits) mx = Math.max(mx, v);
    let s = 0;
    const p = logits.map((v) => { const e = Math.exp(v - mx); s += e; return e; });
    for (let i = 0; i < p.length; i++) p[i] /= s;
    const tokenLogits = new Float32Array(N * this.C);
    linear(this.a, N, d, this.headL.W, null, this.C, tokenLogits);
    return { logits, probs: p, tokenLogits, pooled };
  }

  // rgb: Uint8 RGBA (or RGB with channels=3) of a size x size image.
  embed(rgb, channels = 4) {
    const S = this.size, P = this.patch, G = this.grid, d = this.d, pt = this.patches;
    for (let py = 0; py < G; py++) for (let px = 0; px < G; px++) {
      const o = (py * G + px) * this.P;
      for (let c = 0; c < this.C_in; c++) for (let dy = 0; dy < P; dy++) for (let dx = 0; dx < P; dx++) {
        const v = rgb[((py * P + dy) * S + px * P + dx) * channels + c] / 255;
        pt[o + (c * P + dy) * P + dx] = (v - this.mean[c]) / this.std[c];
      }
    }
    const e = this.e;
    this.lin(pt, this.N, this.P, this.patchL, d, e);
    for (let i = 0; i < this.N * d; i++) e[i] += this.pos[i];
    return e;
  }

  // Runs up to maxLoops loops; stops after the first loop whose top probability is
  // >= tau (tau > 1 never stops early), or, if given, when stop(result, loopIndex) is true.
  // Returns per loop: probs, logits, tokenLogits [N, C], pooled (the head's input) [d].
  run(rgb, { maxLoops = 4, tau = 2, channels = 4, stop = null } = {}) {
    const e = this.embed(rgb, channels);
    for (const B of this.prelude) this.block(B, e);
    const h = this.h;
    h.set(e);
    const perLoop = [];
    for (let t = 0; t < maxLoops; t++) {
      if (t > 0) for (let i = 0; i < h.length; i++) h[i] += e[i];
      for (const B of this.shared) this.block(B, h);
      const r = this.decode(h);
      perLoop.push(r);
      if (stop ? stop(r, t) : Math.max(...r.probs) >= tau) break;
    }
    return perLoop;
  }
}
