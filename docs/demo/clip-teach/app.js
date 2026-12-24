// "Show it a few times and it remembers": few-shot recognition on CLIP image embeddings.
import { D, unit, centre, classify } from "./classify.js";
import { isolate, start, speedPanel } from "../clip-engine.js";
const $ = (id) => document.getElementById(id);
const STORE = "clip-teach-v1", MAX = 60, THR = 0.3; // threshold measured in README.md
const OTHER = -1; // index used for the "none of these" examples

let MU = null, engine = null, kind = "q8", panel = null, state = "idle", busy = false, frameId = 0, inflight = null;
let stream = null, facing = "environment", photoTest = null, teaching = null, lastTeach = 0;
const pending = []; // photos queued for teaching
let classes = [], others = { embs: [], thumbs: [], kinds: [] }; // embs: raw unit embeddings; vecs: centred; kinds: model that made them
let thr = THR;

const video = $("video"), photo = $("photo");
const cv = document.createElement("canvas"); cv.width = cv.height = 224;
const ctx = cv.getContext("2d", { willReadFrequently: true });
const tn = document.createElement("canvas"); tn.width = tn.height = 48;
function grab(el, w, h) {
  if (!w || !h) return null;
  const s = Math.min(w, h);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(el, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
  return { pixels: ctx.getImageData(0, 0, 224, 224).data };
}
function thumb() { tn.getContext("2d").drawImage(cv, 0, 0, 48, 48); return tn.toDataURL("image/jpeg", 0.7); }
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---- storage ----
const enc = (v) => btoa(String.fromCharCode(...new Uint8Array(v.buffer, v.byteOffset, v.byteLength)));
const dec = (s) => new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const pack = (c) => ({ name: c.name, thumbs: c.thumbs, embs: c.embs.map(enc), kinds: c.kinds });
const unpack = (c) => { 
  const embs = c.embs.map(dec), kinds = c.kinds || embs.map(() => "q8");
  return { name: c.name, thumbs: c.thumbs, embs, kinds, vecs: embs.map((e, i) => centre(e, MU[kinds[i]])) };
};
function save() {
  try { localStorage.setItem(STORE, JSON.stringify({ classes: classes.map(pack), others: pack(others), thr })); }
  catch { $("status").textContent = "端末の保存領域がいっぱいです。いま教えた内容は、このページを閉じると消えます。"; }
}
const empty = (name) => ({ name, thumbs: [], embs: [], vecs: [], kinds: [] });
function forget() { classes = [empty("A"), empty("B")]; others = empty("これ以外"); }
function load() {
  forget();
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || "null");
    if (s) { classes = s.classes.map(unpack); others = unpack(s.others); thr = s.thr; }
  } catch { forget(); }
}
const get = (i) => (i === OTHER ? others : classes[i]);

// ---- model (downloaded on first use) ----
function ensureModel() {
  if (state !== "idle") return;
  state = "loading";
  $("status").textContent = "モデルを準備しています…";
  engine = start("lite", { message: onMessage, error: fail });
}
function fail(m) {
  $("status").textContent = `エラー: ${m}`;
  busy = false; inflight = null;
  if (state === "loading") { engine.stop(); state = "idle"; } // the next tap tries again
}
function onMessage(data) {
  if (data.type === "progress") {
    $("progress").hidden = false;
    $("progress-bar").style.width = `${(100 * data.loaded / data.total).toFixed(1)}%`;
    $("status").textContent = `モデルを読み込み中… ${(data.loaded / 1e6).toFixed(0)} / ${(data.total / 1e6).toFixed(0)} MB`;
  } else if (data.type === "loaded") {
    state = "ready"; kind = data.device === "webgpu" ? "q4f16" : "q8"; panel.show(engine.config); $("progress").hidden = true; ready(); pump();
  } else if (data.type === "image") {
    busy = false;
    const job = inflight; inflight = null;
    $("s-ms").textContent = `${data.ms.toFixed(0)} ms`;
    if (job.target) addSample(job.target, data.emb, job.thumb); else show(centre(data.emb, MU[kind]));
    pump();
  } else if (data.type === "error") fail(data.message);
}
function ready() {
  const n = classes.filter((c) => c.embs.length).length;
  $("status").textContent = n ? "準備できました。" : "準備できました。まず A と B に、見分けたいものを覚えさせてください。";
}

// one job at a time: queued photos, then a held teach button, then recognition
function send(g, target) {
  busy = true;
  inflight = { target, thumb: target ? g.thumb || thumb() : null };
  engine.post({ type: "frame", id: ++frameId, pixels: g.pixels });
}
function pump() {
  if (state !== "ready" || busy) return;
  if (pending.length) { const p = pending.shift(); send(p, p.target); return; }
  if (stream) {
    const g = grab(video, video.videoWidth, video.videoHeight);
    if (!g) { requestAnimationFrame(pump); return; }
    const now = performance.now();
    if (teaching && now - lastTeach > 150) { lastTeach = now; send(g, teaching); teaching.once = false; if (teaching.released) teaching = null; } else send(g, null);
  } else if (photoTest) { const g = photoTest; photoTest = null; send(g, null); }
}

let lastVec = null; // centred embedding of the last image
function addSample(target, emb, th) {
  const c = target.c;
  if (c !== others && !classes.includes(c)) return; // deleted meanwhile
  c.embs.push(unit(emb)); c.kinds.push(kind); c.vecs.push(centre(emb, MU[kind])); c.thumbs.push(th);
  if (c.embs.length > MAX) { c.embs.shift(); c.vecs.shift(); c.kinds.shift(); }
  if (c.thumbs.length > 6) c.thumbs.shift();
  save(); renderClass(c); show(centre(emb, MU[kind]));
}

// ---- display ----
function show(vec) {
  lastVec = vec;
  if (!vec || !classes.some((c) => c.vecs.length)) { $("badge").hidden = true; return; }
  const r = classify(vec, classes.map((c) => c.vecs), others.vecs, thr);
  $("badge").hidden = false;
  $("badge").classList.toggle("none", r.index < 0);
  $("badge-label").textContent = r.index < 0 ? "どれでもない" : classes[r.index].name;
  $("badge-meta").textContent = r.index < 0 ? "" : `近さ ${r.scores[r.index].toFixed(2)}`;
  document.querySelectorAll(".cls").forEach((el) => {
    const i = +el.dataset.i, s = i === OTHER ? r.otherSim : r.scores[i];
    el.classList.toggle("top", i === r.index && i !== OTHER);
    el.querySelector(".fill").style.width = `${Math.max(0, Math.min(1, s || 0)) * 100}%`;
  });
}
function body(c) {
  return `<span>${c.embs.length} 枚</span><span class="thumbs">${c.thumbs.map((u) => `<img src="${esc(u)}" alt="">`).join("")}</span>`;
}
function card(c, i) {
  const o = i === OTHER;
  return `<div class="cls${o ? " other" : ""}" data-i="${i}">
    ${o ? `<span class="name-fixed">これ以外（背景など）</span>` : `<input class="name" value="${esc(c.name)}" aria-label="名前" maxlength="20">`}
    <button class="teach" type="button">覚える</button>
    <div class="row2"><span class="count">${body(c)}</span>
      <label class="file secondary-btn">写真から<input type="file" accept="image/*" multiple></label>
      <button class="del secondary" type="button">${o ? "忘れる" : "消す"}</button></div>
    <div class="bar"><div class="fill"></div>${o ? "" : `<div class="tick" style="left:${100 * thr}%"></div>`}</div></div>`;
}
function render() { $("classes").innerHTML = classes.map(card).join("") + card(others, OTHER); show(lastVec); }
// update one card in place: rebuilding the list would drop the button being held
function renderClass(c) {
  const i = c === others ? OTHER : classes.indexOf(c);
  document.querySelector(`.cls[data-i="${i}"] .count`).innerHTML = body(c);
}
const at = (ev) => get(+ev.target.closest(".cls").dataset.i);
$("classes").addEventListener("input", (ev) => { if (ev.target.classList.contains("name")) { at(ev).name = ev.target.value || "?"; save(); } });
$("classes").addEventListener("click", (ev) => {
  if (!ev.target.classList.contains("del")) return;
  const i = +ev.target.closest(".cls").dataset.i;
  if (get(i).embs.length && !confirm("この種類の覚えた内容を消しますか？")) return;
  if (i === OTHER) others = empty("これ以外"); else classes.splice(i, 1);
  save(); render();
});
$("classes").addEventListener("change", (ev) => {
  if (ev.target.type !== "file") return;
  const c = at(ev);
  for (const f of ev.target.files) readPhoto(f, (img) => {
    const g = grab(img, img.naturalWidth, img.naturalHeight);
    pending.push({ ...g, thumb: thumb(), target: { c } }); ensureModel(); pump();
  });
  ev.target.value = "";
});
function readPhoto(f, cb) {
  const img = new Image(), u = URL.createObjectURL(f);
  img.onload = () => { cb(img); URL.revokeObjectURL(u); };
  img.onerror = () => { $("status").textContent = `「${f.name}」は開けない形式の画像です。`; URL.revokeObjectURL(u); };
  img.src = u;
}
$("classes").addEventListener("pointerdown", (ev) => {
  const b = ev.target.closest(".teach"); if (!b) return;
  ev.preventDefault();
  if (!stream) { $("status").textContent = "先にカメラを起動してください（「写真から」でも教えられます）。"; return; }
  teaching = { c: at(ev), released: false, once: true }; lastTeach = 0; b.classList.add("on");
});
function release() {
  // a tap shorter than one inference still teaches one frame
  if (teaching) { if (teaching.once) teaching.released = true; else teaching = null; }
  document.querySelectorAll(".teach.on").forEach((b) => b.classList.remove("on"));
}
addEventListener("pointerup", release); addEventListener("pointercancel", release);
$("add-class").onclick = () => { classes.push(empty(String.fromCharCode(65 + classes.length % 26))); save(); render(); };
$("reset").onclick = () => { if (confirm("教えた内容をぜんぶ忘れますか？")) { forget(); save(); render(); } };
function setThr() { $("thr").value = thr; $("thr-out").textContent = thr.toFixed(2); document.querySelectorAll(".tick").forEach((t) => { t.style.left = `${100 * thr}%`; }); }
$("thr").oninput = () => { thr = +$("thr").value; setThr(); show(lastVec); };
$("thr").onchange = save;

// ---- camera / photo ----
function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null; video.srcObject = null; teaching = null;
  $("cam-start").textContent = "カメラを起動"; $("cam-switch").hidden = true;
}
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) { $("status").textContent = "このブラウザではカメラを使えません。「写真から」で教えることはできます。"; return; }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false });
  } catch (err) {
    $("status").textContent = `カメラを起動できませんでした: ${err.name === "NotAllowedError" ? "カメラの使用が許可されていません" : err.message}`;
    return;
  }
  video.srcObject = stream; await video.play().catch(() => {});
  video.hidden = false; photo.hidden = true;
  const st = stream.getVideoTracks()[0].getSettings();
  $("camera-wrap").classList.toggle("mirror", st.facingMode === "user" || (!st.facingMode && facing === "user"));
  $("cam-start").textContent = "カメラを止める"; $("cam-switch").hidden = false;
  ensureModel(); pump();
}
$("cam-start").onclick = () => (stream ? stopCamera() : startCamera());
$("cam-switch").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };
$("test-file").onchange = (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  stopCamera();
  readPhoto(f, (img) => {
    photoTest = grab(img, img.naturalWidth, img.naturalHeight);
    photo.src = cv.toDataURL("image/jpeg", 0.9); photo.hidden = false; video.hidden = true;
    $("camera-wrap").classList.remove("mirror"); ensureModel(); pump();
  });
  ev.target.value = "";
};

// ---- start ----
$("cam-start").disabled = true;
await isolate(); // may reload the page once
// The CPU (q8) and GPU (q4f16) models are offset from each other, so each has its own average image.
const mean = async (f) => {
  const v = new Float32Array(await (await fetch(new URL(f, import.meta.url))).arrayBuffer());
  if (v.length !== D) throw new Error(`${f} has the wrong size`);
  return v;
};
const [q8, q4f16] = await Promise.all([mean("mean_image.bin"), mean("mean_image_q4f16.bin")]);
MU = { q8, q4f16 };
load(); render(); setThr();
panel = speedPanel($("speed"), {
  quality: () => "lite",
  busy: () => state === "loading" || state === "comparing",
  pause() { if (engine) engine.stop(); engine = null; busy = false; inflight = null; teaching = null; state = "comparing"; },
  resume() { state = "idle"; ensureModel(); },
});
$("cam-start").disabled = false;
