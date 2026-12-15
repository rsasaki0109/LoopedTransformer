// Pure-JS forward pass of this repo's looped causal LM (scripts/train_lm.py, Phase 9):
// tied embeddings -> prelude blocks -> shared block(s) x T (input injection "add") ->
// coda blocks -> final LayerNorm -> tied head. Pre-norm blocks with RoPE attention and a
// dense MLP or a top-1 mixture of expert MLPs. One token at a time with a KV cache
// (one cache per prelude / coda block and per loop of the shared blocks), batch 1.

function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  const tbl = new Float32Array(1);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) out[i] = s * f * 5.960464477539063e-8; // 2^-24
    else if (e === 31) out[i] = f ? NaN : s * Infinity;
    else { tbl[0] = s * (1 + f / 1024) * 2 ** (e - 15); out[i] = tbl[0]; }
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

function matvec(W, b, x, out, rows, cols) {
  for (let r = 0; r < rows; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const o = r * cols;
    let c = 0;
    for (; c + 3 < cols; c += 4) {
      s0 += W[o + c] * x[c]; s1 += W[o + c + 1] * x[c + 1];
      s2 += W[o + c + 2] * x[c + 2]; s3 += W[o + c + 3] * x[c + 3];
    }
    for (; c < cols; c++) s0 += W[o + c] * x[c];
    out[r] = (b ? b[r] : 0) + s0 + s1 + s2 + s3;
  }
}

function layerNorm(x, w, b, out, eps = 1e-5) {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  let v = 0;
  for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d; }
  const inv = 1 / Math.sqrt(v / n + eps);
  for (let i = 0; i < n; i++) out[i] = (x[i] - m) * inv * w[i] + b[i];
}

class LayerCache {
  constructor(maxLen, d) { this.k = new Float32Array(maxLen * d); this.v = new Float32Array(maxLen * d); this.len = 0; }
}

export class LoopedLM {
  constructor(manifest, buffer) {
    const cfg = (this.cfg = manifest.config);
    if (cfg.arch !== "looped") throw new Error("expected a looped model");
    if (cfg.norm !== "layernorm" || cfg.pos_encoding !== "rope" || !cfg.tie_embeddings || cfg.input_injection !== "add" ||
        cfg.loop_embedding !== "none" || cfg.kv_source !== "state" || cfg.residual_scale !== "none")
      throw new Error("model options not supported by this demo");
    const W = new Map();
    for (const t of manifest.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      W.set(t.name, f16ToF32(new Uint16Array(buffer, t.offset, n)));
    }
    this.W = W;
    const d = (this.d = cfg.d_model);
    this.H = cfg.n_heads; this.hd = d / cfg.n_heads; this.ff = cfg.d_ff; this.V = cfg.vocab_size;
    this.maxLen = cfg.max_seq_len;
    const blk = (p, mlp) => ({
      ln1w: W.get(`${p}.ln1.weight`), ln1b: W.get(`${p}.ln1.bias`),
      qkvW: W.get(`${p}.attn.qkv.weight`), qkvB: W.get(`${p}.attn.qkv.bias`),
      projW: W.get(`${p}.attn.proj.weight`), projB: W.get(`${p}.attn.proj.bias`),
      ln2w: W.get(`${p}.ln2.weight`), ln2b: W.get(`${p}.ln2.bias`),
      mlp: mlp === "moe" ? {
        router: W.get(`${p}.mlp.router.weight`),
        experts: Array.from({ length: cfg.moe_experts }, (_, e) => this.mlpW(`${p}.mlp.experts.${e}`)),
      } : { experts: [this.mlpW(`${p}.mlp`)] },
    });
    this.prelude = Array.from({ length: cfg.n_prelude }, (_, i) => blk(`prelude.${i}`, "dense"));
    this.shared = Array.from({ length: cfg.n_shared }, (_, i) => blk(`shared.${i}`, cfg.core_mlp));
    this.coda = Array.from({ length: cfg.n_coda }, (_, i) => blk(`coda.${i}`, "dense"));
    this.emb = W.get("tok_emb.weight");
    this.lnfW = W.get("norm_f.weight"); this.lnfB = W.get("norm_f.bias");
    this.trainedLoops = cfg.num_loops;
    this.experts = cfg.core_mlp === "moe" ? cfg.moe_experts : 0;
    // RoPE: inv_freq[i] = 10000^(-2i/hd)
    const half = this.hd / 2;
    this.invFreq = Float32Array.from({ length: half }, (_, i) => 1 / 10000 ** ((2 * i) / this.hd));
    // scratch buffers
    this.a = new Float32Array(d); this.b = new Float32Array(d); this.qkv = new Float32Array(3 * d);
    this.att = new Float32Array(d); this.hid = new Float32Array(this.ff); this.mo = new Float32Array(d);
    this.scores = new Float32Array(this.maxLen); this.cos = new Float32Array(half); this.sin = new Float32Array(half);
    this.rlog = new Float32Array(this.experts || 1);
    this.logits = new Float32Array(this.V);
    this.reset(1);
  }

  mlpW(p) {
    const W = this.W;
    return { fc1W: W.get(`${p}.fc1.weight`), fc1B: W.get(`${p}.fc1.bias`), fc2W: W.get(`${p}.fc2.weight`), fc2B: W.get(`${p}.fc2.bias`) };
  }

  // Fresh KV caches for generation with `loops` core iterations per token.
  reset(loops) {
    const mk = () => new LayerCache(this.maxLen, this.d);
    this.loops = loops;
    this.cPre = this.prelude.map(mk);
    this.cCore = Array.from({ length: loops }, () => this.shared.map(mk));
    this.cCoda = this.coda.map(mk);
    this.pos = 0;
  }

  rope(x, off) { // rotate one head vector in place (x[off .. off+hd))
    const half = this.hd / 2, c = this.cos, s = this.sin;
    for (let i = 0; i < half; i++) {
      const x1 = x[off + i], x2 = x[off + i + half];
      x[off + i] = x1 * c[i] - x2 * s[i];
      x[off + i + half] = x2 * c[i] + x1 * s[i];
    }
  }

  // x (length d) is updated in place. Returns the chosen expert (or -1).
  block(B, x, cache) {
    const d = this.d, H = this.H, hd = this.hd, a = this.a, qkv = this.qkv;
    layerNorm(x, B.ln1w, B.ln1b, a);
    matvec(B.qkvW, B.qkvB, a, qkv, 3 * d, d);
    for (let h = 0; h < H; h++) { this.rope(qkv, h * hd); this.rope(qkv, d + h * hd); }
    const p = cache.len;
    cache.k.set(qkv.subarray(d, 2 * d), p * d);
    cache.v.set(qkv.subarray(2 * d, 3 * d), p * d);
    cache.len = p + 1;
    const n = p + 1, sc = this.scores, att = this.att, scale = 1 / Math.sqrt(hd);
    for (let h = 0; h < H; h++) {
      const qo = h * hd;
      let mx = -Infinity;
      for (let j = 0; j < n; j++) {
        const ko = j * d + qo;
        let s = 0;
        for (let i = 0; i < hd; i++) s += qkv[qo + i] * cache.k[ko + i];
        s *= scale; sc[j] = s; if (s > mx) mx = s;
      }
      let sum = 0;
      for (let j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
      for (let i = 0; i < hd; i++) att[qo + i] = 0;
      for (let j = 0; j < n; j++) {
        const w = sc[j] / sum, vo = j * d + qo;
        for (let i = 0; i < hd; i++) att[qo + i] += w * cache.v[vo + i];
      }
    }
    matvec(B.projW, B.projB, att, a, d, d);
    for (let i = 0; i < d; i++) x[i] += a[i];
    layerNorm(x, B.ln2w, B.ln2b, a);
    let e = 0, gate = 1;
    if (B.mlp.router) {
      const E = B.mlp.experts.length, r = this.rlog;
      matvec(B.mlp.router, null, a, r, E, d);
      let mx = -Infinity;
      for (let k = 0; k < E; k++) if (r[k] > mx) { mx = r[k]; e = k; }
      let sum = 0;
      for (let k = 0; k < E; k++) sum += Math.exp(r[k] - mx);
      gate = 1 / sum; // softmax probability of the chosen (largest) logit
    }
    const M = B.mlp.experts[e], hid = this.hid, mo = this.mo;
    matvec(M.fc1W, M.fc1B, a, hid, this.ff, d);
    for (let i = 0; i < this.ff; i++) { const v = hid[i]; hid[i] = 0.5 * v * (1 + erf(v * Math.SQRT1_2)); }
    matvec(M.fc2W, M.fc2B, hid, mo, d, this.ff);
    for (let i = 0; i < d; i++) x[i] += mo[i] * gate;
    return B.mlp.router ? e : -1;
  }

  // Feed one token; returns logits for the next one (a view, overwritten by the next call)
  // and the expert chosen by each shared block at each loop.
  step(token) {
    if (this.pos >= this.maxLen) throw new Error("context full");
    const d = this.d, half = this.hd / 2;
    for (let i = 0; i < half; i++) { const f = this.pos * this.invFreq[i]; this.cos[i] = Math.cos(f); this.sin[i] = Math.sin(f); }
    const e = this.emb.slice(token * d, (token + 1) * d);
    this.prelude.forEach((B, i) => this.block(B, e, this.cPre[i]));
    const h = e.slice();
    const routes = [];
    for (let t = 0; t < this.loops; t++) {
      if (t > 0) for (let i = 0; i < d; i++) h[i] += e[i];
      routes.push(this.shared.map((B, j) => this.block(B, h, this.cCore[t][j])));
    }
    this.coda.forEach((B, i) => this.block(B, h, this.cCoda[i]));
    layerNorm(h, this.lnfW, this.lnfB, this.b);
    matvec(this.emb, null, this.b, this.logits, this.V, d);
    this.pos++;
    return { logits: this.logits, routes };
  }
}

// Pick the next token: greedy at temperature 0, otherwise top-k sampling.
export function sampleToken(logits, temperature, topK, rand = Math.random) {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  if (!(temperature > 0)) return best;
  const k = Math.min(topK || logits.length, logits.length);
  const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, k);
  const mx = logits[idx[0]];
  const p = idx.map((i) => Math.exp((logits[i] - mx) / temperature));
  const s = p.reduce((a, b) => a + b, 0);
  let u = rand() * s;
  for (let j = 0; j < k; j++) { u -= p[j]; if (u <= 0) return idx[j]; }
  return idx[k - 1];
}
