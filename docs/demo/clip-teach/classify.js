// Few-shot classification on L2-normalised CLIP image embeddings, with a "none of these" answer.
// Kept free of DOM code so the page and tools/ run the same function.
export const D = 512;
export function unit(v) {
  let s = 0; for (const x of v) s += x * x;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(v, (x) => x / s);
}
export const dot = (a, b) => { let s = 0; for (let i = 0; i < D; i++) s += a[i] * b[i]; return s; };
// CLIP image embeddings share a large common component; removing the average image leaves what differs.
export const centre = (v, mu) => unit(v.map((x, i) => x - mu[i]));
export function mean(vs) {
  const m = new Float32Array(D);
  for (const v of vs) for (let i = 0; i < D; i++) m[i] += v[i];
  return unit(m);
}
// q, classes[i][j], others[j]: centred unit vectors.
// The class is the nearest class mean (cosine). It is accepted only if the average similarity to that
// class's examples reaches thr (this scale does not depend on how many examples there are) and no
// "none of these" example is nearer than the class's own nearest example.
// Returns {index (-1 = none of these), scores (average similarity per class, null if untaught), otherSim}.
export function classify(q, classes, others, thr) {
  const cos = classes.map((c) => (c.length ? dot(q, mean(c)) : null));
  const scores = classes.map((c) => (c.length ? c.reduce((a, e) => a + dot(q, e), 0) / c.length : null));
  let best = -1;
  cos.forEach((s, i) => { if (s !== null && (best < 0 || s > cos[best])) best = i; });
  const near = (vs) => Math.max(...vs.map((e) => dot(q, e)));
  const otherSim = others.length ? near(others) : null;
  const ok = best >= 0 && scores[best] >= thr && (otherSim === null || near(classes[best]) >= otherSim);
  return { index: ok ? best : -1, best, scores, otherSim };
}
