// "Name it and the camera finds it": CLIP zero-shot classification over a user-chosen candidate list.
// Built-in words use text embeddings precomputed by tools/embed_vocab.mjs; free English words are
// embedded in the worker with the CLIP text model (loaded on first use).
import { isolate, start, speedPanel } from "../clip-engine.js";
const $ = (id) => document.getElementById(id);
const STORE = "clip-camera-v1";
const D = 512, SCALE = 100; // CLIP's logit scale
const DEFAULT_CUSTOM = ["りんご", "コップ", "スマートフォン", "本", "手", "顔"];

let vocab = [], V = null;           // words [{ja,en,cat}], embeddings Float32Array(n*D)
let set = "all";                    // "all" | category | "custom"
let custom = [];                    // [{ja, en, emb: Float32Array}]
let engine = null, panel = null, ready = false, busy = false, frameId = 0, fpsT = [];
let stream = null, facing = "environment", photoPending = false, textJobs = new Map(), textId = 0;
let quality = localStorage.getItem(`${STORE}:quality`) || "lite";

const video = $("video"), photo = $("photo");
const cv = document.createElement("canvas"); cv.width = cv.height = 224;
const ctx = cv.getContext("2d", { willReadFrequently: true });

function grab(el, w, h) {
  if (!w || !h) return null;
  const s = Math.min(w, h);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(el, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
  return ctx.getImageData(0, 0, 224, 224).data;
}

// ---- vocabulary ----
function f16(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15);
}
async function loadVocab() {
  const [meta, buf] = await Promise.all([fetch("vocab.json").then((r) => r.json()), fetch("vocab_embeds.bin").then((r) => r.arrayBuffer())]);
  vocab = meta.words;
  const h = new Uint16Array(buf);
  V = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) V[i] = f16(h[i]);
}
// NFKC, lower case, katakana -> hiragana, so "ネコ" / "ねこ" / "猫" (via its reading) all match
const norm = (s) => s.normalize("NFKC").trim().toLowerCase().replace(/[\u30a1-\u30f6]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0x60));
const keys = (w) => [w.ja, w.en, w.kana].filter(Boolean).map(norm);
const findWord = (q) => { const n = norm(q); return vocab.findIndex((w) => keys(w).includes(n)); };
const vecOf = (i) => V.subarray(i * D, (i + 1) * D);

function candidates() {
  if (set === "custom") return custom.map((c) => ({ ja: c.ja, en: c.en, emb: c.emb }));
  return vocab.map((w, i) => ({ ja: w.ja, en: w.en, cat: w.cat, emb: vecOf(i) }))
    .filter((w) => set === "all" || w.cat === set);
}

// ---- custom list (stored on this device) ----
function saveCustom() {
  try {
    localStorage.setItem(`${STORE}:custom`, JSON.stringify(custom.map((c) => ({ ja: c.ja, en: c.en,
      emb: c.builtin ? null : Array.from(c.emb, (x) => +x.toFixed(5)), builtin: !!c.builtin }))));
  } catch { /* keep in memory only */ }
}
function loadCustom() {
  let s = null;
  try { s = JSON.parse(localStorage.getItem(`${STORE}:custom`) || "null"); } catch { /* ignore */ }
  if (!s) s = DEFAULT_CUSTOM.map((ja) => ({ ja, builtin: true }));
  custom = [];
  for (const c of s) {
    if (c.builtin || !c.emb) {
      const i = findWord(c.ja);
      if (i >= 0) custom.push({ ja: vocab[i].ja, en: vocab[i].en, emb: vecOf(i), builtin: true });
    } else custom.push({ ja: c.ja, en: c.en, emb: Float32Array.from(c.emb), builtin: false });
  }
}

async function addCustom(q) {
  q = q.trim();
  if (!q) return;
  const j = findWord(q);
  if (custom.some((c) => norm(c.ja) === norm(q) || norm(c.en) === norm(q) || (j >= 0 && c.en === vocab[j].en))) { $("status").textContent = `「${q}」はもう候補にあります。`; return; }
  const i = findWord(q);
  if (i >= 0) {
    custom.push({ ja: vocab[i].ja, en: vocab[i].en, emb: vecOf(i), builtin: true });
    $("status").textContent = `「${vocab[i].ja}」を候補に足しました。`;
  } else if (/[^\x00-\x7f]/.test(q)) {
    $("status").textContent = `「${q}」は単語帳にありません。英語で入れると使えます（文字を読むモデルは英語だけ読めます）。`;
    return;
  } else {
    $("status").textContent = `「${q}」を文字のモデルで読んでいます…（初回は約72MBのダウンロードがあります）`;
    const embs = await embedText([q]);
    if (!embs) return;
    custom.push({ ja: q, en: q, emb: embs[0], builtin: false });
    $("status").textContent = `「${q}」を候補に足しました。`;
  }
  saveCustom(); renderChips(); pump();
}
function embedText(words) {
  return new Promise((resolve) => {
    const id = ++textId;
    textJobs.set(id, resolve);
    if (!engine) { textJobs.delete(id); resolve(null); return; } // comparing speeds
    engine.post({ type: "text", id, words });
  });
}

// ---- worker ----
function startWorker() {
  if (engine) engine.stop();
  ready = false; busy = false; textJobs.clear();
  $("cam-start").disabled = true;
  $("cam-start").textContent = "モデルを読み込み中…";
  $("status").textContent = "モデルをダウンロードしています（2回目からはブラウザに保存されたものを使います）…";
  loading = true;
  engine = start(quality, { message: onMessage, error: (m) => { loading = false; $("status").textContent = `エラー: ${m}`; } });
}
let loading = false;
const files = new Map();
function onMessage(data) {
  if (data.type === "progress") {
    files.set(data.file, [data.loaded, data.total]);
    let l = 0, t = 0; for (const [a, b] of files.values()) { l += a; t += b; }
    $("progress").hidden = false;
    $("progress-bar").style.width = `${(100 * l / t).toFixed(1)}%`;
    $("status").textContent = `${data.what === "text" ? "文字のモデル" : "画像のモデル"}をダウンロード中… ${(l / 1e6).toFixed(0)} / ${(t / 1e6).toFixed(0)} MB`;
  } else if (data.type === "loaded") {
    ready = true; loading = false; panel.show(engine.config); files.clear(); $("progress").hidden = true;
    $("cam-start").disabled = false;
    $("cam-start").textContent = stream ? "カメラを止める" : "カメラを起動";
    $("status").textContent = `モデルを読み込みました（${quality === "lite" ? "軽量" : "高精度"}、${(data.ms / 1000).toFixed(1)}秒）。カメラを起動するか、写真で試してください。`;
    pump();
  } else if (data.type === "image") {
    busy = false;
    if (data.id === frameId) show(data.emb, data.ms);
    pump();
  } else if (data.type === "text") {
    files.clear(); $("progress").hidden = true;
    const r = textJobs.get(data.id); textJobs.delete(data.id);
    if (r) r(data.embs);
  } else if (data.type === "error") {
    if (data.id && textJobs.has(data.id)) { textJobs.get(data.id)(null); textJobs.delete(data.id); }
    else busy = false;
    $("status").textContent = `エラー: ${data.message}`;
  }
}

function pump() {
  if (!ready || busy) return;
  let px = null;
  if (stream) px = grab(video, video.videoWidth, video.videoHeight);
  else if (photoPending) { px = grab(photo, photo.naturalWidth, photo.naturalHeight); photoPending = false; }
  if (!px) { if (stream) requestAnimationFrame(pump); return; }
  busy = true;
  engine.post({ type: "frame", id: ++frameId, pixels: px });
}

// ---- display ----
let lastEmb = null;
function show(emb, ms) {
  lastEmb = emb;
  const now = performance.now();
  fpsT.push(now); while (fpsT.length && now - fpsT[0] > 2000) fpsT.shift();
  $("s-ms").textContent = `${ms.toFixed(0)} ms`;
  $("s-fps").textContent = fpsT.length > 1 ? (1000 * (fpsT.length - 1) / (now - fpsT[0])).toFixed(1) : "–";
  score();
}
function score() {
  const C = candidates();
  $("s-n").textContent = C.length;
  if (!lastEmb || C.length === 0) { $("top5").innerHTML = ""; $("badge").hidden = true; return; }
  const z = C.map((c) => { let s = 0; for (let j = 0; j < D; j++) s += c.emb[j] * lastEmb[j]; return SCALE * s; });
  const m = Math.max(...z), e = z.map((x) => Math.exp(x - m)), sum = e.reduce((a, b) => a + b, 0);
  const order = e.map((x, i) => [x / sum, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  const [p0, i0] = order[0];
  $("badge").hidden = false;
  $("badge-label").textContent = C[i0].ja;
  $("badge-meta").textContent = `${(100 * p0).toFixed(0)}%${C[i0].ja !== C[i0].en ? ` · ${C[i0].en}` : ""}`;
  $("top5").innerHTML = order.map(([p, i], k) =>
    `<li class="${k === 0 ? "correct" : ""}"><span>${esc(C[i].ja)}</span><div class="track"><div class="fill" style="width:${(100 * p).toFixed(1)}%"></div></div><span>${(100 * p).toFixed(1)}%</span></li>`).join("");
}
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---- candidate sets UI ----
function renderSets() {
  const cats = [...new Set(vocab.map((w) => w.cat))];
  const items = [["all", `ぜんぶ（${vocab.length}語）`], ...cats.map((c) => [c, `${c}（${vocab.filter((w) => w.cat === c).length}）`]), ["custom", "じぶんで決める"]];
  $("sets").innerHTML = items.map(([k, label]) =>
    `<button type="button" role="tab" data-set="${esc(k)}" aria-selected="${k === set}">${esc(label)}</button>`).join("");
  $("custom").hidden = set !== "custom";
  renderChips();
}
function renderChips() {
  const C = candidates();
  if (set === "custom") {
    $("chips").innerHTML = custom.map((c, i) =>
      `<span class="chip">${esc(c.ja)}<button type="button" data-del="${i}" aria-label="${esc(c.ja)} を消す">×</button></span>`).join("")
      + (custom.length < 2 ? `<span class="hint">候補を2つ以上入れてください。</span>` : "");
  } else {
    $("chips").innerHTML = C.map((c) => `<span class="chip ro">${esc(c.ja)}</span>`).join("");
  }
  score();
}
$("sets").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-set]"); if (!b) return;
  set = b.dataset.set; localStorage.setItem(`${STORE}:set`, set); renderSets();
});
$("chips").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-del]"); if (!b) return;
  custom.splice(+b.dataset.del, 1); saveCustom(); renderChips();
});
$("add-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("add-input").value; $("add-input").value = ""; $("suggest").innerHTML = "";
  addCustom(q);
});
$("add-input").addEventListener("input", () => {
  const n = norm($("add-input").value);
  if (!n) { $("suggest").innerHTML = ""; return; }
  const hits = vocab.filter((w) => keys(w).some((k) => k.includes(n))).slice(0, 8);
  $("suggest").innerHTML = hits.map((w) => `<button type="button" class="secondary" data-add="${esc(w.ja)}">${esc(w.ja)}</button>`).join("");
});
$("suggest").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-add]"); if (!b) return;
  $("add-input").value = ""; $("suggest").innerHTML = "";
  addCustom(b.dataset.add);
});

// ---- camera / photo ----
function stopCamera() {
  if (stream) for (const t of stream.getTracks()) t.stop();
  stream = null; video.srcObject = null;
  $("cam-start").textContent = "カメラを起動";
  $("cam-switch").hidden = true;
}
async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("status").textContent = "このブラウザではカメラを使えません（HTTPS のページで開いているか確認してください）。「写真で試す」は使えます。";
    return;
  }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false });
  } catch (err) {
    $("status").textContent = `カメラを起動できませんでした: ${err.name === "NotAllowedError" ? "カメラの使用が許可されていません" : err.message}`;
    return;
  }
  video.srcObject = stream;
  await video.play().catch(() => {});
  const st = stream.getVideoTracks()[0].getSettings();
  $("camera-wrap").classList.toggle("mirror", st.facingMode === "user" || (!st.facingMode && facing === "user"));
  video.hidden = false; photo.hidden = true; fpsT = [];
  $("cam-start").textContent = "カメラを止める";
  $("cam-switch").hidden = false;
  $("status").textContent = "枠の中に見分けたいものを入れてください。";
  pump();
}
$("cam-start").addEventListener("click", () => (stream ? stopCamera() : startCamera()));
$("cam-switch").addEventListener("click", () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); });
$("test-file").addEventListener("change", (e) => {
  const f = e.target.files[0]; if (!f) return;
  stopCamera();
  photo.onload = () => { video.hidden = true; photo.hidden = false; $("camera-wrap").classList.remove("mirror"); photoPending = true; pump(); };
  photo.src = URL.createObjectURL(f);
  e.target.value = "";
});
$("quality").value = quality;
$("quality").addEventListener("change", () => {
  quality = $("quality").value; localStorage.setItem(`${STORE}:quality`, quality); startWorker();
});

// ---- start ----
(async () => {
  await isolate(); // may reload the page once
  try { await loadVocab(); } catch (e) { $("status").textContent = `単語帳を読み込めませんでした: ${e.message}`; return; }
  loadCustom();
  const s = localStorage.getItem(`${STORE}:set`);
  if (s && (s === "all" || s === "custom" || vocab.some((w) => w.cat === s))) set = s;
  renderSets();
  panel = speedPanel($("speed"), {
    quality: () => quality,
    busy: () => loading,
    pause() { engine.stop(); engine = null; ready = false; busy = false; for (const f of textJobs.values()) f(null); textJobs.clear(); $("quality").disabled = true; },
    resume() { $("quality").disabled = false; startWorker(); },
  });
  startWorker();
})();
