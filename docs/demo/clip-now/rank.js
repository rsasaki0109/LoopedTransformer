// Nearest words for a unit image embedding. "sure" = the best word clearly wins (thresholds measured in README.md).
export const SURE_P = 0.6, SURE_Z = 4.7;
export function rank(emb, vecs) {
  const D = emb.length, n = vecs.length / D, s = new Float32Array(n);
  let m = 0, v = 0, max = -Infinity;
  for (let i = 0; i < n; i++) {
    let d = 0, q = 0;
    for (let j = 0, o = i * D; j < D; j++) { const x = vecs[o + j]; d += x * emb[j]; q += x * x; }
    s[i] = d / Math.sqrt(q); m += s[i] / n; if (s[i] > max) max = s[i];
  }
  let sum = 0;
  for (const x of s) { v += (x - m) ** 2 / n; sum += Math.exp(100 * (x - max)); } // 100 = CLIP's logit scale
  const top = [...s.keys()].sort((a, b) => s[b] - s[a]).slice(0, 3), probs = top.map((i) => Math.exp(100 * (s[i] - max)) / sum), z = (max - m) / Math.sqrt(v);
  return { top, probs, z, sure: probs[0] >= SURE_P && z >= SURE_Z };
}
