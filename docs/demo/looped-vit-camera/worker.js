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
      const per = model.run(data.pixels, { maxLoops: data.maxLoops, tau: data.tau });
      const ms = performance.now() - t0;
      postMessage({ type: "result", id: data.id, ms, perLoop: per.map((p) => Array.from(p.probs)),
        tokenLogits: per.map((p) => p.tokenLogits), grid: model.grid });
    }
  } catch (err) {
    postMessage({ type: "error", message: String((err && err.message) || err) });
  }
};
