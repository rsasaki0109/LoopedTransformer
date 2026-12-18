// Web Worker: loads the looped ViT and classifies 32x32 RGBA frames sent by app.js.
import { LoopedViT } from "./vit.js";

let model = null;

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const man = await (await fetch(data.manifestUrl)).json();
      const res = await fetch(data.weightsUrl);
      if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
      model = new LoopedViT(man, await res.arrayBuffer());
      const img = new Uint8ClampedArray(32 * 32 * 4);
      const t0 = performance.now();
      model.run(img, { maxLoops: 4 }); // warm-up (JIT)
      postMessage({ type: "loaded", manifest: { ...man, tensors: undefined }, backend: model.backend,
        warmupMs: performance.now() - t0 });
    } else if (data.type === "frame") {
      const t0 = performance.now();
      // optional nearest-class-mean rule (teach demo): stop once the softmax over
      // temperature-scaled cosine similarities to the class means reaches tau
      const protos = data.prototypes; // [loop][class] -> Float32Array(d), unit length
      const stop = protos ? (r, t) => protoProbs(r.pooled, protos[Math.min(t, protos.length - 1)], data.temp).max >= data.tau : null;
      const per = model.run(data.pixels, { maxLoops: data.maxLoops, tau: data.tau, stop });
      const ms = performance.now() - t0;
      postMessage({ type: "result", id: data.id, ms, perLoop: per.map((p) => Array.from(p.probs)),
        tokenLogits: per.map((p) => p.tokenLogits), pooled: per.map((p) => p.pooled), grid: model.grid,
        protoProbs: protos ? per.map((p, t) => protoProbs(p.pooled, protos[Math.min(t, protos.length - 1)], data.temp).probs) : null });
    }
  } catch (err) {
    postMessage({ type: "error", message: String((err && err.message) || err) });
  }
};

// softmax(temp * cosine(feature, class mean)) over the taught classes
export function protoProbs(f, protos, temp) {
  let n = 0;
  for (const v of f) n += v * v;
  n = Math.sqrt(n) || 1;
  const s = protos.map((p) => { let d = 0; for (let i = 0; i < f.length; i++) d += f[i] * p[i]; return (temp * d) / n; });
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  const probs = e.map((v) => v / z);
  return { probs, max: Math.max(...probs), cos: s.map((v) => v / temp) };
}
