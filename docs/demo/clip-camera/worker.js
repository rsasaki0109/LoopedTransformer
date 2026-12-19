// CLIP ViT-B/32 in a Web Worker (transformers.js + ONNX Runtime Web, WebAssembly).
// Messages in:  {type:"load", quality:"lite"|"full"}
//               {type:"frame", id, pixels (RGBA Uint8ClampedArray, 224x224)}
//               {type:"text", id, words: [english strings]}  (loads the text model on first use)
// Messages out: {type:"progress", what, loaded, total}, {type:"loaded", ...}, {type:"image", id, emb, ms}
//               {type:"text", id, embs}, {type:"error", message}
import { AutoProcessor, CLIPVisionModelWithProjection, AutoTokenizer, CLIPTextModelWithProjection, RawImage, env }
  from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "Xenova/clip-vit-base-patch32";
// Same 8 prompts used for the built-in vocabulary (tools/embed_vocab.mjs).
const TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a photo of the large {}.", "a photo of the small {}.",
  "a close-up photo of a {}.", "a bright photo of a {}.", "itap of a {}.", "a good photo of a {}."];
const VISION_DTYPE = { lite: "q8", full: "fp16" };
const D = 512;

env.allowLocalModels = false;
let proc = null, vision = null, tok = null, text = null, textLoading = null;

const progress = (what) => (p) => {
  if (p.status === "progress" && p.total) postMessage({ type: "progress", what, file: p.file, loaded: p.loaded, total: p.total });
};
const unit = (a) => { let s = 0; for (const x of a) s += x * x; s = Math.sqrt(s) || 1; return a.map((x) => x / s); };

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
      const t0 = performance.now();
      proc = await AutoProcessor.from_pretrained(MODEL);
      vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL,
        { dtype: VISION_DTYPE[data.quality] || "q8", device: "wasm", progress_callback: progress("vision") });
      postMessage({ type: "loaded", ms: performance.now() - t0, dtype: VISION_DTYPE[data.quality] || "q8" });
    } else if (data.type === "frame") {
      const t0 = performance.now();
      const img = new RawImage(data.pixels, 224, 224, 4).rgb();
      const out = await vision(await proc(img));
      const emb = unit(Float32Array.from(out.image_embeds.data));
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
