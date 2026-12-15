// Web Worker: loads a model (manifest + float16 weights) and the tokenizer, and generates
// text token by token, posting every token as soon as it is chosen.
import { ByteLevelBPE } from "./tokenizer.js";
import { LoopedLM, sampleToken } from "./lm.js";

const CACHE = "looped-lm-v1";
let tok = null, lm = null, runId = 0;

async function fetchBuffer(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* no Cache API */ }
  const hit = cache && (await cache.match(url));
  if (hit) { onProgress(1, 1, true); return await hit.arrayBuffer(); }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed: ${url}: HTTP ${res.status}`);
  const caching = cache ? cache.put(url, res.clone()).catch(() => {}) : null;
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    if (performance.now() - last > 100) { onProgress(loaded, total, false); last = performance.now(); }
  }
  const buf = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  onProgress(loaded, loaded, false);
  if (caching) await caching;
  return buf.buffer;
}

const tick = () => new Promise((r) => setTimeout(r, 0));

async function generate({ id, prompt, loops, temperature, topK, maxNew }) {
  const ids = tok.encode(prompt);
  if (ids.length === 0) throw new Error("プロンプトが空です");
  if (ids.length >= lm.maxLen) throw new Error(`プロンプトが長すぎます（${ids.length} トークン、上限 ${lm.maxLen - 1}）`);
  lm.reset(loops);
  postMessage({ type: "start", id, promptTokens: ids.length, loops });
  let out = null;
  const t0 = performance.now();
  for (const t of ids) out = lm.step(t); // prefill one token at a time (same code path)
  const prefillMs = performance.now() - t0;
  let n = 0, genMs = 0, reason = "length";
  while (n < maxNew) {
    if (id !== runId) { reason = "stopped"; break; }
    const next = sampleToken(out.logits, temperature, topK);
    if (next === tok.eos) { reason = "eos"; break; }
    if (lm.pos >= lm.maxLen) { reason = "context"; break; }
    const s = performance.now();
    out = lm.step(next);
    genMs += performance.now() - s;
    n++;
    postMessage({ type: "token", id, token: next, text: tok.decode([next]), routes: out.routes, n, msPerToken: genMs / n });
    await tick(); // let a "stop" message in
  }
  postMessage({ type: "done", id, reason, n, prefillMs, msPerToken: n ? genMs / n : null });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      lm = null;
      const prog = (what) => (loaded, total, cached) => postMessage({ type: "progress", what, loaded, total, cached });
      if (!tok) {
        const tj = await fetchBuffer(data.tokenizerUrl, prog("tokenizer"));
        tok = new ByteLevelBPE(JSON.parse(new TextDecoder().decode(tj)));
      }
      const man = await (await fetch(data.manifestUrl)).json();
      const buf = await fetchBuffer(data.weightsUrl, prog("weights"));
      lm = new LoopedLM(man, buf);
      postMessage({ type: "loaded", name: man.name, params: man.params, bytes: man.bytes,
        trainedLoops: lm.trainedLoops, experts: lm.experts, maxLen: lm.maxLen,
        lossFp16: man.val_loss_by_loops_fp16, lossFp32: man.val_loss_by_loops_fp32, windows: man.val_windows });
    } else if (data.type === "generate") {
      runId = data.id;
      await generate(data);
    } else if (data.type === "stop") {
      runId = -1;
    }
  } catch (err) {
    postMessage({ type: "error", id: data.id, message: String(err && err.message || err) });
  }
};
