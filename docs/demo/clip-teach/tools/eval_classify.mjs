// Accuracy of the page's own classify() on saved embeddings (embed_images.mjs): N taught classes, N untaught.
// Usage: node eval_classify.mjs <emb_dir> <dataset> <threshold> [episodes]
import fs from 'fs';
import { D, centre, classify } from '../classify.js';
const [,, dir, name, thr, ep = '150'] = process.argv;
const f32 = (p) => { const b = fs.readFileSync(p); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const mu = f32(new URL('../mean_image.bin', import.meta.url));
const { y } = JSON.parse(fs.readFileSync(`${dir}/full_${name}.json`)), E = f32(`${dir}/emb_${name}_q8.f32`);
const by = {}; y.forEach((c, i) => (by[c] ??= []).push(centre(E.subarray(i * D, (i + 1) * D), mu)));
let s = 1; const rnd = () => ((s = (s * 48271) % 2147483647) / 2147483647);
const take = (a, n) => { a = a.slice(); for (let i = 0; i < n; i++) { const j = i + Math.floor(rnd() * (a.length - i)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, n); };
const N = 5, Q = 10;
for (const k of [1, 5, 10, 20]) for (const oth of [0, 5]) {
  s = 1000 + k; let right = 0, wrong = 0, none = 0, rej = 0, nk = 0, nu = 0;
  for (let e = 0; e < +ep; e++) {
    const cl = take(Object.keys(by), 2 * N).map((c) => take(by[c], k + Q + 5));
    const T = cl.slice(0, N).map((c) => c.slice(0, k)), O = cl.slice(N).flatMap((c) => c.slice(k + Q, k + Q + oth));
    cl.forEach((c, i) => { for (const q of c.slice(k, k + Q)) {
      const r = classify(q, T, O, +thr).index;
      if (i < N) { nk++; if (r === i) right++; else if (r < 0) none++; else wrong++; } else { nu++; if (r < 0) rej++; }
    } });
  }
  const p = (a, b) => (100 * a / b).toFixed(1);
  console.log(JSON.stringify({ name, thr: +thr, k, other_examples_per_unknown_class: oth, known_right: p(right, nk), known_wrong: p(wrong, nk), known_none: p(none, nk), unknown_none: p(rej, nu) }));
}
