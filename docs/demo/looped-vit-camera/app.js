// Real-time camera classification with the looped ViT. The main thread grabs the centre
// square of the camera frame, shrinks it to 32x32 and posts it to the worker; a new frame
// is sent as soon as the previous result is back (frames in between are skipped).
import { evidence, paint } from "./evidence.js";

const $ = (id) => document.getElementById(id);
const JA = { airplane: "飛行機", automobile: "自動車", bird: "鳥", cat: "猫", deer: "鹿", dog: "犬",
  frog: "カエル", horse: "馬", ship: "船", truck: "トラック" };
const MODES = {
  cifar: { model: "models/loop_sup_lin_d128" },
  svhn: {
    model: "models/svhn_loop_sup_lin_d128",
    title: "カメラで数字を読む（1けた）",
    credits: "SVHN（Google ストリートビューの家の番地の写真から切り出した数字、7万3千枚）で学習した、61万パラメータのループする ViT です。数字1つが白い縦長の枠の上下いっぱいに写るようにしてください（学習データの数字は画像の高さいっぱいに写っています。小さく写すとほぼ当たりません）。左右に別の数字が少し写っていても構いません。0〜9 以外のものを写しても、どれかの数字として答えます。",
    accTitle: "SVHN テスト画像での精度（実測）",
    accNote: "SVHN のテスト画像 26,032 枚での正解率です。このページの float16 の重みで、PyTorch で測りました。学習は4ループで行っています（5ループ以上は学習していない回数）。",
    caveat: "この数字は SVHN のテスト画像（番地の写真、32×32）でのものです。スマホのカメラで写した数字の正解率は測っていません。",
  },
};
const mkey = new URLSearchParams(location.search).get("m") === "svhn" && MODES.svhn.ready !== false ? "svhn" : "cifar";
document.querySelectorAll("#switch a").forEach((a) => { if (MODES[a.dataset.m].ready === false) a.hidden = true; });
if (Object.values(MODES).every((m, i) => i === 0 || m.ready === false)) document.getElementById("switch").hidden = true;
const MODE = MODES[mkey];
const MODEL = MODE.model;
document.querySelectorAll("#switch a").forEach((a) => a.dataset.m === mkey && a.setAttribute("aria-current", "page"));
if (MODE.title) {
  document.getElementById("digit-guide").hidden = mkey !== "svhn";
  document.querySelector(".lead").textContent = "数字1つを白い縦長の枠の上下いっぱいに写すと、小さなループする ViT が毎フレーム読み取ります。計算はこの端末の中だけで行います。";
  document.getElementById("title").textContent = MODE.title;
  document.title = MODE.title + "（ループする ViT）";
  document.getElementById("credits").textContent = MODE.credits;
  document.getElementById("acc-title").textContent = MODE.accTitle;
  document.getElementById("acc-note").textContent = MODE.accNote;
  document.getElementById("acc-caveat").textContent = MODE.caveat;
}

const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
const video = $("video"), photo = $("photo"), small = $("small");
const sctx = small.getContext("2d", { willReadFrequently: true });
const mid = document.createElement("canvas"); // intermediate 128x128 for a smoother downscale
mid.width = mid.height = 128;
const mctx = mid.getContext("2d");
let classes = [], stream = null, facing = "environment", busy = false, paused = false, frameId = 0;
let source = null; // "camera" | "photo"
let fpsT = [], lastResult = null, shownLoop = null; // null = the adopted (last) loop

const opts = () => {
  const fixed = document.querySelector('input[name="mode"]:checked').value === "fixed";
  return fixed ? { maxLoops: +$("fixed").value, tau: 2, fixed: true } : { maxLoops: 4, tau: +$("tau").value, fixed: false };
};
const name = (k) => JA[classes[k]] || classes[k];
const argmax = (p) => p.reduce((b, v, i) => (v > p[b] ? i : b), 0);
const pct = (x) => `${(100 * x).toFixed(0)}%`;

worker.onmessage = ({ data }) => {
  if (data.type === "loaded") {
    classes = data.manifest.classes;
    fillTables(data.manifest);
    $("cam-start").disabled = false;
    $("cam-start").textContent = "カメラを起動";
    $("status").textContent = `モデルを読み込みました（${(data.manifest.bytes / 1e6).toFixed(1)} MB、計算: ${data.backend === "wasm-simd" ? "WebAssembly SIMD" : "JavaScript"}）。`;
    if (source === "photo") classify();
  } else if (data.type === "result") {
    busy = false;
    if (data.id !== frameId) return;
    show(data);
    if (source === "camera" && !paused) requestAnimationFrame(classify);
  } else if (data.type === "error") {
    busy = false;
    $("status").textContent = `エラー: ${data.message}`;
  }
};
worker.postMessage({ type: "load", manifestUrl: new URL(MODEL + ".json", location.href).href,
  weightsUrl: new URL(MODEL + ".bin", location.href).href });

function grab() {
  const el = source === "camera" ? video : photo;
  const w = source === "camera" ? video.videoWidth : photo.naturalWidth;
  const h = source === "camera" ? video.videoHeight : photo.naturalHeight;
  if (!w || !h) return null;
  const s = Math.min(w, h);
  mctx.imageSmoothingEnabled = true; mctx.imageSmoothingQuality = "high";
  mctx.drawImage(el, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 128, 128);
  sctx.imageSmoothingEnabled = true; sctx.imageSmoothingQuality = "high";
  sctx.drawImage(mid, 0, 0, 128, 128, 0, 0, 32, 32);
  return sctx.getImageData(0, 0, 32, 32).data;
}

function classify() {
  if (busy || !classes.length) return;
  const px = grab();
  if (!px) { if (source === "camera") requestAnimationFrame(classify); return; }
  busy = true;
  const o = opts();
  worker.postMessage({ type: "frame", id: ++frameId, pixels: px, maxLoops: o.maxLoops, tau: o.tau });
}

function showEvidence() {
  const r = lastResult;
  const on = $("ev-on").checked && r;
  $("ev-big").hidden = !on || source !== "camera" && source !== "photo";
  $("ev-small").hidden = !on;
  if (!on) return;
  const t = shownLoop !== null && shownLoop < r.perLoop.length ? shownLoop : r.perLoop.length - 1;
  const ev = evidence(r.tokenLogits[t], classes.length, argmax(r.perLoop[t]));
  paint($("ev-big"), ev, r.grid, 0.45);
  paint($("ev-small"), ev, r.grid);
  document.querySelectorAll(".loop-card").forEach((el, i) => el.classList.toggle("shown", i === t));
}
$("ev-on").onchange = showEvidence;
$("loops").onclick = (ev) => {
  const card = ev.target.closest(".loop-card");
  if (!card || card.classList.contains("skipped")) return;
  const i = [...$("loops").children].indexOf(card);
  shownLoop = lastResult && i === lastResult.perLoop.length - 1 ? null : i;
  showEvidence();
};

function show({ perLoop, ms, tokenLogits, grid }) {
  lastResult = { perLoop, ms, tokenLogits, grid };
  const o = opts();
  const final = perLoop[perLoop.length - 1];
  const k = argmax(final);
  const now = performance.now();
  if (source === "camera") { fpsT.push(now); while (fpsT.length && now - fpsT[0] > 2000) fpsT.shift(); }
  const fps = source === "camera" && fpsT.length > 1 ? ((fpsT.length - 1) * 1000) / (fpsT[fpsT.length - 1] - fpsT[0]) : null;
  $("badge").hidden = false;
  $("badge-label").textContent = `${name(k)} ${pct(final[k])}`;
  $("badge-meta").textContent = `${perLoop.length}ループ · ${ms.toFixed(0)} ms`;
  $("s-loops").textContent = `${perLoop.length} / ${o.maxLoops}`;
  $("s-ms").textContent = `${ms.toFixed(1)} ms`;
  $("s-fps").textContent = fps ? fps.toFixed(1) : "–";
  const order = final.map((v, i) => i).sort((a, b) => final[b] - final[a]).slice(0, 3);
  $("top3").innerHTML = order.map((i) =>
    `<li><span>${name(i)}</span><span class="track"><span class="fill" style="width:${(100 * final[i]).toFixed(1)}%"></span></span><span>${pct(final[i])}</span></li>`).join("");
  const cards = [];
  for (let t = 0; t < o.maxLoops; t++) {
    if (t < perLoop.length) {
      const p = perLoop[t], j = argmax(p);
      const isFinal = t === perLoop.length - 1;
      cards.push(`<div class="loop-card${isFinal ? " final" : ""}"><div class="k">ループ ${t + 1}${isFinal ? "（採用）" : ""}</div>
        <div class="c">${name(j)} ${pct(p[j])}</div><div class="track"><div class="fill" style="width:${(100 * p[j]).toFixed(1)}%"></div></div></div>`);
    } else {
      cards.push(`<div class="loop-card skipped"><div class="k">ループ ${t + 1}</div><div class="c">計算せず</div><div class="track"></div></div>`);
    }
  }
  $("loops").innerHTML = cards.join("");
  showEvidence();
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("status").textContent = "このブラウザではカメラを使えません（HTTPS のページで開いているか確認してください）。「写真を選ぶ」は使えます。";
    return;
  }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false });
  } catch (err) {
    $("status").textContent = `カメラを起動できませんでした: ${err.name === "NotAllowedError" ? "カメラの使用が許可されていません" : err.message}`;
    return;
  }
  video.srcObject = stream;
  await video.play().catch(() => {});
  const st = stream.getVideoTracks()[0].getSettings();
  $("camera-wrap").classList.toggle("mirror", st.facingMode === "user" || (!st.facingMode && facing === "user"));
  video.hidden = false; photo.hidden = true;
  source = "camera"; paused = false; fpsT = [];
  $("cam-start").textContent = "カメラを止める";
  $("cam-pause").hidden = false; $("cam-pause").textContent = "一時停止";
  const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
  $("cam-switch").hidden = devices.filter((d) => d.kind === "videoinput").length < 2;
  requestAnimationFrame(classify);
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  $("cam-start").textContent = "カメラを起動";
  $("cam-pause").hidden = true; $("cam-switch").hidden = true;
  if (source === "camera") source = null;
}

$("cam-start").onclick = () => (stream ? stopCamera() : startCamera());
$("cam-switch").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };
$("cam-pause").onclick = () => {
  paused = !paused;
  $("cam-pause").textContent = paused ? "再開" : "一時停止";
  if (paused) video.pause(); else { video.play(); fpsT = []; requestAnimationFrame(classify); }
};
$("file").onchange = (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  stopCamera();
  photo.onload = () => { source = "photo"; video.hidden = true; photo.hidden = false; $("camera-wrap").classList.remove("mirror"); classify(); };
  photo.src = URL.createObjectURL(f);
};

// settings: re-run on the current still image; the live loop picks them up by itself
const rerun = () => { if (source === "photo" || paused) { busy = false; ++frameId; if (source === "photo") classify(); else if (paused) classifyPaused(); } };
function classifyPaused() { // the paused video frame is still on the <video> element
  const px = grab(); if (!px) return;
  busy = true; const o = opts();
  worker.postMessage({ type: "frame", id: ++frameId, pixels: px, maxLoops: o.maxLoops, tau: o.tau });
}
document.querySelectorAll('input[name="mode"]').forEach((r) => (r.onchange = () => {
  const fixed = opts().fixed;
  $("tau-ctl").hidden = fixed; $("fixed-ctl").hidden = !fixed;
  rerun();
}));
$("tau").oninput = () => { $("tau-out").textContent = (+$("tau").value).toFixed(2); rerun(); };
$("fixed").oninput = () => { $("fixed-out").textContent = $("fixed").value; rerun(); };

function fillTables(m) {
  const acc = m.test_fp16.acc_by_loops;
  $("acc-table").tHead.innerHTML = "<tr><th>ループ回数</th><th>正解率</th></tr>";
  $("acc-table").tBodies[0].innerHTML = Object.keys(acc).map((k) =>
    `<tr${+k > 4 ? ' class="untrained"' : ""}><td>${k}${+k === 4 ? "（学習時）" : +k > 4 ? "（学習していない回数）" : ""}</td><td>${(100 * acc[k]).toFixed(1)}%</td></tr>`).join("");
  $("ee-table").tHead.innerHTML = "<tr><th>しきい値 τ</th><th>正解率</th><th>平均ループ数</th></tr>";
  $("ee-table").tBodies[0].innerHTML = m.test_fp16.early_exit_max4.map((r) =>
    `<tr><td>${r.tau}</td><td>${(100 * r.acc).toFixed(1)}%</td><td>${r.mean_loops.toFixed(2)}</td></tr>`).join("");
}
