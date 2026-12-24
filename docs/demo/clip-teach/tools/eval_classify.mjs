// Accuracy of the page's own classify() on saved embeddings (embed_images.mjs): N taught classes, N untaught.
// Usage: node eval_classify.mjs <emb_dir> <dataset> <threshold> [episodes] [taught dtype] [query dtype]
// The two dtypes differ when things taught on the CPU model (q8) are recognised by the GPU model (q4f16).
import fs from 'fs';
import { D, centre, classify } from '../classify.js';
const [,, dir, name, thr, ep = '150', dT = 'q8', dQ = 'q8'] = process.argv;
const f32 = (p) => { const b = fs.readFileSync(p); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const mean = (d) => f32(new URL(d === 'q8' ? '../mean_image.bin' : `../mean_image_${d}.bin`, import.meta.url));
const { y } = JSON.parse(fs.readFileSync(`${dir}/full_${name}.json`)), load = (d) => f32(`${dir}/emb_${name}_${d}.f32`), ET = load(dT), EQ = load(dQ), MT = mean(dT), MQ = mean(dQ);
const vec = (E, i, mu) => centre(E.subarray(i * D, (i + 1) * D), mu);
const by = {}; y.forEach((c, i) => (by[c] ??= []).push({ t: vec(ET, i, MT), q: vec(EQ, i, MQ) }));
let s = 1; const rnd = () => ((s = (s * 48271) % 2147483647) / 2147483647);
const take = (a, n) => { a = a.slice(); for (let i = 0; i < n; i++) { const j = i + Math.floor(rnd() * (a.length - i)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, n); };
const N = 5, Q = 10;
for (const k of [1, 5, 10, 20]) for (const oth of [0, 5]) {
  s = 1000 + k; let right = 0, wrong = 0, none = 0, rej = 0, nk = 0, nu = 0;
  for (let e = 0; e < +ep; e++) {
    const cl = take(Object.keys(by), 2 * N).map((c) => take(by[c], k + Q + 5));
    const T = cl.slice(0, N).map((c) => c.slice(0, k).map((v) => v.t)), O = cl.slice(N).flatMap((c) => c.slice(k + Q, k + Q + oth).map((v) => v.t));
    cl.forEach((c, i) => { for (const q of c.slice(k, k + Q)) {
      const r = classify(q.q, T, O, +thr).index;
      if (i < N) { nk++; if (r === i) right++; else if (r < 0) none++; else wrong++; } else { nu++; if (r < 0) rej++; }
    } });
  }
  const p = (a, b) => (100 * a / b).toFixed(1);
  console.log(JSON.stringify({ name, taught: dT, query: dQ, thr: +thr, k, other_examples_per_unknown_class: oth, known_right: p(right, nk), known_wrong: p(wrong, nk), known_none: p(none, nk), unknown_none: p(rej, nu) }));
}
