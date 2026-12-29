// Shared by clip-teach and clip-camera: how the CLIP image model runs on this device (CPU cores or GPU).
const KEY = "clip-engine-v1";          // {device, threads, results}: chosen by compareSpeed()
const TRY = `${KEY}:trying`;           // set while a model loads; still there at the next visit = the tab crashed
const RELOADED = `${KEY}:reloaded`;
const read = (k) => { try { return JSON.parse(localStorage.getItem(k) || "null"); } catch { return null; } };
const write = (k, v) => { try { if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };

const esc = (s) => String(s).slice(0, 120).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const cores = () => navigator.hardwareConcurrency || 2;
const SAFE = { device: "wasm", threads: 1 };
// WebKit (Safari and every iPhone browser): preparing the engine build that has the GPU code took about a minute and 3 GB
// (measured in WebKitGTK), more than a phone tab may use, so the GPU is not offered there.
const isWebKit = /AppleWebKit\//.test(navigator.userAgent) && !/Chrom(e|ium)\//.test(navigator.userAgent);
const hasGpu = () => !!navigator.gpu && !isWebKit;
const canThread = () => self.crossOriginIsolated === true && typeof SharedArrayBuffer !== "undefined";
// Same rule as ONNX Runtime Web's default: half the cores, at most 4.
const defaultCpu = () => ({ device: "wasm", threads: canThread() ? Math.min(4, Math.ceil(cores() / 2)) : 1 });
export const label = (c) => (c.device === "webgpu" ? "GPU" : `CPU ${c.threads}コア`);

// Registers the service worker and reloads once so that the page becomes cross-origin isolated.
// Never resolves when it reloads; resolves (single core) when isolation is not possible.
export async function isolate() {
  if (self.crossOriginIsolated || !("serviceWorker" in navigator) || !self.isSecureContext) return;
  try {
    if (sessionStorage.getItem(RELOADED)) return; // one attempt per tab: no reload loops
    const base = new URL("./", import.meta.url);
    const reg = await navigator.serviceWorker.register(new URL("clip-sw.js", base), { scope: new URL("clip-", base).pathname });
    const sw = reg.active || reg.waiting || reg.installing;
    const active = await Promise.race([
      new Promise((ok) => { const f = () => sw.state === "activated" && ok(true); sw.addEventListener("statechange", f); f(); }),
      new Promise((ok) => setTimeout(ok, 5000, false))]);
    if (!active) return;
    sessionStorage.setItem(RELOADED, "1");
  } catch { return; }
  location.reload();
  await new Promise(() => {});
}

const crashed = read(TRY);
write(TRY, null);
addEventListener("pagehide", () => write(TRY, null)); // leaving normally is not a crash
document.addEventListener("visibilitychange", () => { if (document.hidden) write(TRY, null); }); // nor is a background tab
// After a crash use something lighter: GPU -> CPU default, several cores -> one core.
if (crashed) write(KEY, crashed.device === "webgpu" ? null : SAFE);

export function current() {
  const s = read(KEY);
  if (!s) return defaultCpu();
  if (s.device === "webgpu") return hasGpu() ? { device: "webgpu", threads: defaultCpu().threads } : defaultCpu();
  return { device: "wasm", threads: canThread() ? s.threads : 1 };
}
export const lastResults = () => (read(KEY) || {}).results || null;

// Starts the worker with the current setting. If it fails to load, falls back: GPU -> CPU -> one core.
// handlers: {message(data), error(text)}; returns {post, stop, config}
export function start(quality, handlers, config = current(), fallback = true) {
  const eng = { config, stop() { eng.worker.terminate(); write(TRY, null); }, post: (...a) => eng.worker.postMessage(...a) };
  let loading = true;
  const failed = (m) => {
    write(TRY, null);
    if (loading && fallback && (eng.config.device !== "wasm" || eng.config.threads > 1)) {
      eng.worker.terminate();
      eng.config = eng.config.device === "webgpu" ? defaultCpu() : SAFE;
      launch();
    } else handlers.error(m);
  };
  function launch() {
    write(TRY, eng.config);
    eng.worker = new Worker(new URL("clip-camera/worker.js", import.meta.url), { type: "module" });
    eng.worker.onerror = (e) => failed(e.message || "モデルを動かせませんでした");
    eng.worker.onmessage = ({ data }) => {
      if (loading && data.type === "error") return failed(data.message);
      if (data.type === "loaded") { loading = false; write(TRY, null); }
      handlers.message(data);
    };
    eng.worker.postMessage({ type: "load", quality, ...eng.config });
  }
  launch();
  return eng;
}

export function options() {
  const n = canThread() ? [...new Set([1, 2, 4, 6].filter((t) => t <= cores()).concat(defaultCpu().threads))].sort((a, b) => a - b) : [1];
  const o = n.map((threads) => ({ device: "wasm", threads }));
  if (hasGpu()) o.push({ device: "webgpu", threads: defaultCpu().threads });
  return o;
}

// Runs every option on this device and keeps the fastest. The caller must stop its own engine first.
// onStep(results so far, option being measured, progress message or null)
export async function compareSpeed(quality, onStep, runs = 12) {
  const pixels = new Uint8ClampedArray(4 * 224 * 224).map((_, i) => (i * 7919) % 256); // the content does not change the speed
  const results = [];
  for (const config of options()) {
    onStep(results, config, null);
    const r = await new Promise((done) => {
      const ms = [], median = (a) => a.sort((x, y) => x - y)[a.length >> 1];
      let t0 = 0;
      let eng, timer;
      const end = (x) => { clearTimeout(timer); eng.stop(); done({ ...config, ...x }); };
      const arm = (s) => { clearTimeout(timer); timer = setTimeout(() => end({ error: "時間切れ" }), s * 1000); };
      const shot = () => { arm(30); eng.post({ type: "frame", id: ms.length, pixels }); };
      eng = start(quality, {
        error: (m) => end({ error: m }),
        message: (d) => {
          if (d.type === "progress") { arm(120); onStep(results, config, d); }
          else if (d.type === "loaded") { t0 = performance.now(); shot(); }
          else if (d.type === "error") end({ error: d.message });
          else if (d.type === "image") {
            ms.push(d.ms);
            const enough = ms.length >= runs || (ms.length >= 4 && performance.now() - t0 > 6000);
            if (enough) end({ ms: median(ms.slice(2)) }); else shot();
          }
        },
      }, config, false);
      arm(120);
    });
    results.push(r);
  }
  const ok = results.filter((r) => r.ms).sort((a, b) => a.ms - b.ms);
  if (ok.length) write(KEY, { device: ok[0].device, threads: ok[0].threads, results });
  return { results, best: ok[0] || null };
}

// "速さくらべ" panel. page: {quality(), busy(): bool, pause(), resume()}; pause() must stop the page's own engine.
export function speedPanel(el, page) {
  el.innerHTML = `<div class="speed-row"><span>動かし方: <b class="now"></b></span><button type="button" class="secondary">速さくらべ</button></div>
    <p class="hint note"></p><table class="by-loop" hidden><tbody></tbody></table>`;
  const now = el.querySelector(".now"), btn = el.querySelector("button"), note = el.querySelector(".note"), table = el.querySelector("table");
  const intro = `この端末での動かし方を順に試し、いちばん速いものを次からも使います。${hasGpu() ? "GPU も試すので、初回は追加のダウンロードがあります（軽量モデルで約53MB）。" : ""}`;
  const rows = (rs, best) => {
    table.hidden = !rs.length;
    table.querySelector("tbody").innerHTML = rs.map((r) => `<tr><td>${label(r)}</td><td>${r.ms ? `${r.ms.toFixed(0)} ms` : "使えません"}</td><td>${r.error ? esc(r.error) : r === best ? "← 使用中" : ""}</td></tr>`).join("");
  };
  const show = (c = current()) => { now.textContent = label(c); };
  const old = lastResults();
  if (old) rows(old, old.filter((r) => r.ms).sort((a, b) => a.ms - b.ms)[0]);
  note.textContent = intro; show();
  btn.onclick = async () => {
    if (page.busy()) { note.textContent = "モデルの準備が終わってから、もう一度押してください。"; return; }
    btn.disabled = true; page.pause();
    try {
      const { results, best } = await compareSpeed(page.quality(), (rs, c, p) => {
        rows(rs, null);
        note.textContent = p ? `${label(c)}: モデルを読み込み中… ${(p.loaded / 1e6).toFixed(0)} / ${(p.total / 1e6).toFixed(0)} MB` : `${label(c)} を測っています…`;
      });
      rows(results, best);
      note.textContent = best ? `いちばん速かった「${label(best)}」を使います（1枚 ${best.ms.toFixed(0)} ms）。` : "どの動かし方でも測れませんでした。";
    } finally { btn.disabled = false; show(); page.resume(); }
  };
  return { show };
}
