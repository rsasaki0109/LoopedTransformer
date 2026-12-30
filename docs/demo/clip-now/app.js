// "これなに？カメラ": open, point, read the name. No settings. See README.md for the measurements.
import { rank } from "./rank.js";
const $ = (id) => document.getElementById(id);
const video = $("video"), photo = $("photo");
const cv = document.createElement("canvas"); cv.width = cv.height = 224;
const ctx = cv.getContext("2d", { willReadFrequently: true });
let words = null, vecs = null, worker = null, loaded = false, failed = "", ratio = 0, busy = false, threads = 1;
let stream = null, facing = "environment", photoPending = false, smooth = null, token = 0;

// ---- example shown until the first real answer: needs no download ----
const EX = [["🐱", "猫"], ["🍎", "りんご"], ["☕", "コーヒー"], ["🚲", "自転車"], ["✂️", "はさみ"], ["🌻", "ひまわり"]];
let ex = 0;
function example() { $("ex-pic").textContent = EX[ex][0]; $("ex-name").textContent = EX[ex][1]; $("ex-in").style.animation = "none"; void $("ex-in").offsetWidth; $("ex-in").style.animation = ""; ex = (ex + 1) % EX.length; }
example(); const exTimer = setInterval(() => ($("example").hidden ? clearInterval(exTimer) : example()), 1800);

// ---- model ----
function startWorker() {
  loaded = false; failed = "";
  worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  const fail = (m) => {
    worker.terminate(); busy = false;
    if (!loaded && threads > 1) { threads = 1; startWorker(); return; } // some browsers cannot use several cores
    failed = m; loaded = false; say();
  };
  worker.onerror = (e) => fail(e.message || "計算プログラムを起動できませんでした");
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") { ratio = data.ratio; say(); }
    else if (data.type === "loaded") { loaded = true; say(); pump(); }
    else if (data.type === "image") { busy = false; if (data.id === token) show(data.emb, data.ms); pump(); }
    else fail(data.message);
  };
  worker.postMessage({ type: "load", threads });
}
function say() {
  const active = stream || !photo.hidden;
  $("bar").hidden = loaded || !!failed; $("bar-in").style.width = `${100 * ratio}%`;
  $("retry").hidden = !failed;
  if (failed) $("status").textContent = `うまく動きませんでした: ${failed}`;
  else if (loaded) $("status").textContent = "";
  else $("status").textContent = ratio < 1 ? `準備中 ${Math.round(100 * ratio)}%（初回だけ・約30MB）` : "もうすぐです…";
  if (active && !loaded && !failed) { $("answer").hidden = false; $("name").textContent = "準備中…"; $("sub").textContent = ""; $("maybe").hidden = true; $("probs").hidden = true; }
}

function grab(el, w, h) {
  if (!w || !h) return null;
  const s = Math.min(w, h);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(el, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
  return ctx.getImageData(0, 0, 224, 224).data;
}
function pump() {
  if (!loaded || !words || busy || document.hidden) return;
  let px = null;
  if (stream) { px = grab(video, video.videoWidth, video.videoHeight); if (!px) { requestAnimationFrame(pump); return; } }
  else if (photoPending) { px = grab(photo, photo.naturalWidth, photo.naturalHeight); photoPending = false; }
  if (!px) return;
  busy = true;
  worker.postMessage({ type: "frame", id: token, pixels: px }, [px.buffer]);
}
document.addEventListener("visibilitychange", pump);

function show(emb, ms) {
  let s = 0; for (const v of emb) s += v * v; s = Math.sqrt(s);
  for (let i = 0; i < emb.length; i++) emb[i] /= s;
  if (stream && smooth) { // steadier label while the view stays the same
    let d = 0; for (let i = 0; i < emb.length; i++) d += emb[i] * smooth[i];
    if (d > 0.8) { let q = 0; for (let i = 0; i < emb.length; i++) { emb[i] = 0.5 * emb[i] + 0.5 * smooth[i]; q += emb[i] ** 2; } q = Math.sqrt(q); for (let i = 0; i < emb.length; i++) emb[i] /= q; }
  }
  smooth = emb;
  const r = rank(emb, vecs);
  $("answer").hidden = false; $("answer").classList.toggle("unsure", !r.sure);
  $("maybe").hidden = r.sure;
  $("name").textContent = words[r.top[0]][0] + (r.sure ? "" : "？");
  $("sub").textContent = words[r.top[0]][1];
  $("probs").hidden = false; $("probs").classList.toggle("unsure", !r.sure);
  [...$("probs").children].forEach((li, k) => {
    const p = 100 * r.probs[k], [word, fill, pct] = li.querySelectorAll("span, i, b");
    word.textContent = words[r.top[k]][0]; fill.style.width = `${p}%`; pct.textContent = p < 1 ? "1%未満" : `${Math.min(99, Math.round(p))}%`;
  });
  $("ms").textContent = `1枚 ${ms.toFixed(0)} ms（CPU ${threads}コア）`;
}

// ---- camera / photo ----
function stop() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null; video.srcObject = null; smooth = null; token++;
}
async function camera() {
  if (!navigator.mediaDevices?.getUserMedia) { $("note").textContent = "このブラウザではカメラを使えません。「写真を選ぶ」をお使いください。"; return; }
  stop();
  const mine = token;
  let s;
  try { s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false }); }
  catch (e) { $("note").textContent = e.name === "NotAllowedError" ? "カメラが許可されていません。ブラウザの設定で許可するか、「写真を選ぶ」をお使いください。" : `カメラを使えませんでした（${e.message}）。「写真を選ぶ」をお使いください。`; return; }
  if (mine !== token) { s.getTracks().forEach((t) => t.stop()); return; }
  stream = s; video.srcObject = s; await video.play().catch(() => {});
  const f = s.getVideoTracks()[0].getSettings().facingMode;
  video.classList.toggle("mirror", (f || facing) === "user");
  $("example").hidden = true; photo.hidden = true; video.hidden = false; $("note").textContent = "";
  $("go").hidden = true; $("flip").hidden = false; $("answer").hidden = true;
  say(); pump();
}
$("go").onclick = camera;
$("flip").onclick = () => { facing = facing === "environment" ? "user" : "environment"; camera(); };
$("retry").onclick = () => { ratio = 0; startWorker(); say(); };
$("file").onchange = (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  ev.target.value = ""; stop();
  const u = URL.createObjectURL(f);
  photo.onload = () => { $("example").hidden = true; video.hidden = true; photo.hidden = false; $("answer").hidden = true; $("go").hidden = false; $("flip").hidden = true; $("note").textContent = ""; photoPending = true; say(); pump(); };
  photo.onerror = () => { $("note").textContent = "この画像は開けませんでした。"; };
  photo.src = u;
};

// ---- start: everything downloads while the example is playing ----
if (self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined") threads = Math.min(4, Math.ceil((navigator.hardwareConcurrency || 2) / 2));
startWorker(); say();
Promise.all([fetch(new URL("words.json", import.meta.url)).then((r) => r.json()), fetch(new URL("words.bin", import.meta.url)).then((r) => r.arrayBuffer())])
  .then(([w, b]) => { words = w; vecs = new Int8Array(b); pump(); }, () => { failed = "単語帳を読み込めませんでした"; say(); });
// Several CPU cores need response headers added by a service worker, which only takes effect on the next page load.
// Not worth a reload here: the first visit runs on one core, later visits are faster.
navigator.serviceWorker?.register(new URL("../clip-sw.js", import.meta.url), { scope: new URL("../clip-", import.meta.url).pathname }).catch(() => {});
// Returning visitors who already allowed the camera go straight to it.
navigator.permissions?.query({ name: "camera" }).then((p) => { if (p.state === "granted" && !stream && photo.hidden) camera(); }, () => {});
