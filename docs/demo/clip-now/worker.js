// TinyCLIP image side (model.bin: gzipped ONNX, see tools/build.py) on ONNX Runtime Web, CPU only.
// In: {type:"load", threads}, {type:"frame", id, pixels (RGBA 224x224)}   Out: progress / loaded / image / error
// import() rather than a static import: WebKit refuses the latter from another site in a cross-origin isolated page.
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const MODEL = "model.bin", CACHE = "clip-now-1"; // change the cache name when the model file changes
const S = 224, MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711];
let ort, session;

const unzip = async (stream) => new Uint8Array(await new Response(stream.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());

async function fetchModel() {
  const url = new URL(MODEL, import.meta.url).href;
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) return unzip(hit.body); } catch { cache = null; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`モデルを読み込めませんでした（${res.status}）`);
  const total = +res.headers.get("content-length") || 26.9e6, parts = [];
  let n = 0;
  for (const rd = res.body.getReader(); ;) {
    const { done, value } = await rd.read(); if (done) break;
    parts.push(value); n += value.length; postMessage({ type: "progress", ratio: Math.min(1, n / total) });
  }
  const blob = new Blob(parts);
  if (cache) cache.put(url, new Response(blob)).catch(() => {});
  return unzip(blob.stream());
}
async function embed(px) {
  const n = S * S, x = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const a = 1 / (255 * STD[c]), b = MEAN[c] / STD[c], o = c * n;
    for (let i = 0; i < n; i++) x[o + i] = px[4 * i + c] * a - b;
  }
  const out = await session.run({ pixel_values: new ort.Tensor("float32", x, [1, 3, S, S]) });
  return Float32Array.from(out.image_embeds.data);
}
self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const model = fetchModel(); model.catch(() => {}); // downloads alongside the engine
      ort = await import(`${ORT}ort.wasm.min.mjs`);
      ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = data.threads;
      session = await ort.InferenceSession.create(await model, { executionProviders: ["wasm"] });
      postMessage({ type: "loaded" });
    } else if (data.type === "frame") {
      const t0 = performance.now(), emb = await embed(data.pixels);
      postMessage({ type: "image", id: data.id, emb, ms: performance.now() - t0 }, [emb.buffer]);
    }
  } catch (e) { postMessage({ type: "error", message: String((e && e.message) || e) }); }
};
