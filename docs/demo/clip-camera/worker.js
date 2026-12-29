// CLIP ViT-B/32 in a Web Worker (transformers.js + ONNX Runtime Web; CPU = WebAssembly, or WebGPU).
// Started by ../clip-engine.js.
// Messages in:  {type:"load", quality:"lite"|"full", device:"wasm"|"webgpu", threads}
//               {type:"frame", id, pixels (RGBA Uint8ClampedArray, 224x224)}
//               {type:"text", id, words: [english strings]}  (loads the text model on first use)
// Messages out: {type:"progress", what, loaded, total}, {type:"loaded", ...}, {type:"image", id, emb, ms}
//               {type:"text", id, embs}, {type:"error", message}
// Loaded with import(), not a static import: in a cross-origin isolated page WebKit (every iPhone browser) refuses to
// start a module worker that statically imports from another site.
const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
let CLIPVisionModelWithProjection, AutoTokenizer, CLIPTextModelWithProjection, Tensor, env;
async function loadLib() {
  if (env) return;
  ({ CLIPVisionModelWithProjection, AutoTokenizer, CLIPTextModelWithProjection, Tensor, env } = await import(LIB));
  env.allowLocalModels = false;
}

const MODEL = "Xenova/clip-vit-base-patch32";
// Same 8 prompts used for the built-in vocabulary (tools/embed_vocab.mjs).
const TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a photo of the large {}.", "a photo of the small {}.",
  "a close-up photo of a {}.", "a bright photo of a {}.", "itap of a {}.", "a good photo of a {}."];
const VISION_DTYPE = { wasm: { lite: "q8", full: "fp16" }, webgpu: { lite: "q4f16", full: "fp16" } };
const D = 512, S = 224;
const MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711]; // CLIP's preprocessing

let vision = null, tok = null, text = null, textLoading = null;

const progress = (what) => (p) => {
  if (p.status === "progress" && p.total) postMessage({ type: "progress", what, file: p.file, loaded: p.loaded, total: p.total });
};
const unit = (a) => { let s = 0; for (const x of a) s += x * x; s = Math.sqrt(s) || 1; return a.map((x) => x / s); };

// The page already crops and resizes to 224x224, so only the normalisation is left.
function preprocess(px) {
  const n = S * S, x = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const a = 1 / (255 * STD[c]), b = MEAN[c] / STD[c], o = c * n;
    for (let i = 0; i < n; i++) x[o + i] = px[4 * i + c] * a - b;
  }
  return new Tensor("float32", x, [1, 3, S, S]);
}
async function embed(px) {
  const out = await vision({ pixel_values: preprocess(px) });
  return unit(Float32Array.from(out.image_embeds.data));
}

async function loadText() {
  if (!textLoading) textLoading = (async () => {
    tok = await AutoTokenizer.from_pretrained(MODEL);
    text = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: "q4f16", device: "wasm", progress_callback: progress("text") });
  })();
  return textLoading;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const t0 = performance.now(), device = data.device || "wasm";
      await loadLib();
      let dtype = VISION_DTYPE[device][data.quality] || VISION_DTYPE[device].lite;
      env.backends.onnx.wasm.numThreads = data.threads || 1;
      if (device === "wasm") {
        // The library's default engine also contains the GPU code. WebKit needs about a minute and 3 GB to prepare it,
        // so the CPU uses the smaller CPU-only build of the same version.
        const f = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${env.backends.onnx.versions.web}/dist/ort-wasm-simd-threaded`;
        env.backends.onnx.wasm.wasmPaths = { mjs: `${f}.mjs`, wasm: `${f}.wasm` };
      }
      if (device === "webgpu") {
        const adapter = await navigator.gpu?.requestAdapter();
        if (!adapter) throw new Error("このブラウザではGPUを使えません");
        if (!adapter.features.has("shader-f16")) {
          if (data.quality === "full") throw new Error("このGPUは高精度モデルに対応していません");
          dtype = "q4";
        }
      }
      vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype, device, progress_callback: progress("vision") });
      await embed(new Uint8ClampedArray(4 * S * S)); // the first run is slow (shader compilation)
      postMessage({ type: "loaded", ms: performance.now() - t0, dtype, device });
    } else if (data.type === "frame") {
      const t0 = performance.now();
      const emb = await embed(data.pixels);
      postMessage({ type: "image", id: data.id, emb, ms: performance.now() - t0 }, [emb.buffer]);
    } else if (data.type === "text") {
      await loadText();
      const embs = [];
      for (const w of data.words) {
        const sum = new Float32Array(D);
        const out = await text(tok(TEMPLATES.map((t) => t.replace("{}", w)), { padding: true, truncation: true }));
        const e = out.text_embeds.data;
        for (let k = 0; k < TEMPLATES.length; k++) {
          const u = unit(Float32Array.from(e.subarray(k * D, (k + 1) * D)));
          for (let j = 0; j < D; j++) sum[j] += u[j];
        }
        embs.push(unit(sum));
      }
      postMessage({ type: "text", id: data.id, embs });
    }
  } catch (e) {
    postMessage({ type: "error", id: data.id, message: String(e && e.message || e) });
  }
};
