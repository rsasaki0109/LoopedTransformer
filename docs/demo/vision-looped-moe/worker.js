// Web Worker: downloads the checkpoint (or reads it from the Cache API), builds the
// model, and runs it on images posted from the page, reporting after every loop.
import { loadTorchCheckpoint } from "./torchzip.js";
import { VisionLoopedMoE, softmaxInPlace, topK } from "./engine.js";

const CACHE = "vision-looped-moe-v1";
let model = null;

async function fetchWithProgress(url) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* no Cache API (e.g. file://) */ }
  const hit = cache && (await cache.match(url));
  if (hit) {
    postMessage({ type: "progress", phase: "cache", loaded: 1, total: 1 });
    return await hit.arrayBuffer();
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
  // Store a streamed copy in the cache alongside (the browser writes it to disk, so the
  // file is not held twice in memory).
  const caching = cache ? cache.put(url, res.clone()).catch(() => {}) : null;
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  let buf = total ? new Uint8Array(total) : null;
  const parts = [];
  let loaded = 0, lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (buf && loaded + value.length <= total) buf.set(value, loaded); else parts.push(value);
    loaded += value.length;
    const now = performance.now();
    if (now - lastPost > 100) { postMessage({ type: "progress", phase: "download", loaded, total }); lastPost = now; }
  }
  if (!buf || loaded !== total) { // unknown or wrong length: concatenate
    buf = new Uint8Array(loaded);
    let o = 0;
    for (const p of parts) { buf.set(p, o); o += p.length; }
  }
  postMessage({ type: "progress", phase: "download", loaded, total: loaded });
  if (caching) await caching; // a failed put (e.g. quota) only means no cache next time
  return buf.buffer;
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const buf = await fetchWithProgress(data.url);
      postMessage({ type: "progress", phase: "parse", loaded: 0, total: 1 });
      const ck = loadTorchCheckpoint(buf);
      model = new VisionLoopedMoE(ck.model, { loops: ck.loops, classes: ck.classes });
      postMessage({
        type: "loaded", classes: model.classes, trainedLoops: model.trainedLoops,
        experts: model.experts.length, epoch: ck.epoch, size: ck.model_size,
      });
    } else if (data.type === "run") {
      const rgba = new Uint8ClampedArray(data.rgba);
      const res = await model.run(rgba, {
        loops: data.loops, channels: 4,
        onLoop: (r) => {
          const p = softmaxInPlace(Float32Array.from(r.logits));
          postMessage({
            type: "loop", runId: data.runId, loop: r.loop, ms: r.ms,
            routes: r.routes, gates: r.gates, top: topK(p, 5), probs: p,
          });
        },
      });
      postMessage({ type: "done", runId: data.runId, stemMs: res.stemMs });
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
