// Drawing demo: classify a finger / mouse drawing while it is being drawn (and, for digits,
// a number written on paper seen by the camera) with a small looped ViT, loop by loop.
import { fromStrokes, fromPaper } from "./prep.js";
import { evidence, paint } from "../looped-vit-camera/evidence.js";

const $ = (id) => document.getElementById(id);
const SKETCH_JA = { apple: "りんご", banana: "バナナ", bicycle: "自転車", bird: "鳥", butterfly: "ちょうちょ", car: "車",
  cat: "猫", clock: "時計", cloud: "雲", cup: "カップ", dog: "犬", eye: "目", fish: "魚", flower: "花", guitar: "ギター",
  hat: "帽子", house: "家", "ice cream": "アイスクリーム", key: "鍵", moon: "月", pizza: "ピザ", rabbit: "うさぎ",
  rainbow: "虹", "smiley face": "にこにこ顔", snake: "ヘビ", star: "星", sun: "太陽", "t-shirt": "Tシャツ", tree: "木",
  umbrella: "傘" };
const MODES = {
  digits: {
    model: "models/mnist_loop_sup_lin_d128", style: "mnist", camera: true,
    title: "手書き数字をリアルタイムで当てる",
    lead: "0〜9 の数字を指で描くと、描いている途中から小さなループする ViT が当てます。紙に書いた数字をカメラで読むこともできます。計算はこの端末の中だけで行います。",
    name: (c) => c,
    expl: "MNIST（手書き数字7万枚）で学習した、61万パラメータの「ループする ViT」です。1つのブロックをくり返し使い、ループごとに答えを出します。自信（確率の最大値）がしきい値 τ を超えたらそこで打ち切ります。描いた線は、MNIST と同じように「20×20 の枠に収めて重心を中央に置く」形にそろえてから入れています。",
    credits: "学習データ: MNIST（Yann LeCun, Corinna Cortes, Christopher J.C. Burges）。このページには学習済みの重みだけを置いています。",
    accNote: "MNIST のテスト画像1万枚での正解率です。",
    caveat: "この数字は MNIST のテスト画像でのものです。このページで描いた数字やカメラで読んだ数字の正解率は測っていません。",
  },
  sketch: {
    model: "models/quickdraw_loop_sup_lin_d128", style: "quickdraw", camera: false, theme: true, ready: false,
    title: "お絵かき当て（30種類）",
    lead: "下の30種類のどれかを指で描くと、描いている途中から小さなループする ViT が何の絵かを当てます。「お題を出して」で遊べます。計算はこの端末の中だけで行います。",
    name: (c) => SKETCH_JA[c] || c,
    expl: "Google の Quick, Draw! の落書きデータ（30種類 × 1万枚）で学習した、61万パラメータの「ループする ViT」です。1つのブロックをくり返し使い、ループごとに答えを出します。自信がしきい値 τ を超えたらそこで打ち切ります。描いた線は、学習データと同じように「縦横の長いほうが枠いっぱいになるよう拡大して中央に置く」形にそろえてから入れています。",
    credits: "学習データ: Quick, Draw! Dataset（Google, CC BY 4.0）の 28×28 ビットマップ。このページには学習済みの重みだけを置いています。",
    accNote: "Quick, Draw! のテスト用に取り分けた落書き（各クラス1000枚、計3万枚）での正解率です。",
    caveat: "この数字は Quick, Draw! のテスト用の落書きでのものです。このページで描いた絵の正解率は測っていません。",
  },
};
const want = new URLSearchParams(location.search).get("m");
const mkey = want === "sketch" && MODES.sketch.ready !== false ? "sketch" : "digits";
document.querySelectorAll("#switch a").forEach((a) => { if (MODES[a.dataset.m].ready === false) a.hidden = true; });
const M = MODES[mkey];
document.querySelectorAll("#switch a").forEach((a) => a.dataset.m === mkey && a.setAttribute("aria-current", "page"));
$("title").textContent = M.title; document.title = M.title + "（ループする ViT）";
$("lead").textContent = M.lead; $("expl").textContent = M.expl; $("credits").textContent = M.credits;
$("acc-note").textContent = M.accNote; $("acc-caveat").textContent = M.caveat;
$("cam").hidden = !M.camera; $("theme").hidden = !M.theme;

const worker = new Worker(new URL("../looped-vit-camera/worker.js", import.meta.url), { type: "module" });
let classes = [], busy = false, pending = false, frameId = 0, fpsT = [];
const pad = $("pad"), pctx = pad.getContext("2d"), small = $("small"), sctx = small.getContext("2d");
let strokes = [], drawing = null;
let stream = null;
let theme = null, last = null, shownLoop = null;

function showEvidence() {
  const on = $("ev-on").checked && last;
  $("ev-small").hidden = !on;
  if (!on) return;
  const t = shownLoop !== null && shownLoop < last.perLoop.length ? shownLoop : last.perLoop.length - 1;
  paint($("ev-small"), evidence(last.tokenLogits[t], classes.length, argmax(last.perLoop[t])), last.grid);
  document.querySelectorAll(".loop-card").forEach((el, i) => el.classList.toggle("shown", i === t));
}

const opts = () => {
  const fixed = document.querySelector('input[name="mode"]:checked').value === "fixed";
  return fixed ? { maxLoops: +$("fixed").value, tau: 2, fixed } : { maxLoops: 4, tau: +$("tau").value, fixed };
};
const argmax = (p) => p.reduce((b, v, i) => (v > p[b] ? i : b), 0);
const pct = (x) => `${(100 * x).toFixed(0)}%`;
const nm = (k) => M.name(classes[k]);

worker.onmessage = ({ data }) => {
  if (data.type === "loaded") {
    classes = data.manifest.classes;
    fillTables(data.manifest);
    $("clear").disabled = $("undo").disabled = false;
    $("status").textContent = `モデルを読み込みました（${(data.manifest.bytes / 1e6).toFixed(1)} MB、計算: ${data.backend === "wasm-simd" ? "WebAssembly SIMD" : "JavaScript"}）。`;
    if (M.theme) $("status").textContent += ` 描けるもの: ${classes.map(M.name).join("・")}`;
  } else if (data.type === "result") {
    busy = false;
    if (data.id === frameId) show(data);
    if (pending || stream) { pending = false; requestAnimationFrame(classify); }
  } else if (data.type === "error") {
    busy = false;
    $("status").textContent = `エラー: ${data.message}`;
  }
};
worker.postMessage({ type: "load", manifestUrl: new URL(M.model + ".json", location.href).href,
  weightsUrl: new URL(M.model + ".bin", location.href).href });

// ---- input ----
function currentInput() {
  if (stream) {
    const r = fromPaper($("video"), $("video").videoWidth, $("video").videoHeight, M.style);
    return r.input;
  }
  return fromStrokes(strokes, M.style);
}

function classify() {
  if (!classes.length) return;
  if (busy) { pending = true; return; }
  const px = currentInput();
  if (!px) {
    clearResult();
    if (stream) requestAnimationFrame(classify);
    return;
  }
  const img = sctx.createImageData(32, 32); img.data.set(px); sctx.putImageData(img, 0, 0);
  busy = true;
  const o = opts();
  worker.postMessage({ type: "frame", id: ++frameId, pixels: px, maxLoops: o.maxLoops, tau: o.tau });
}

function redraw() {
  pctx.fillStyle = "#000"; pctx.fillRect(0, 0, pad.width, pad.height);
  pctx.strokeStyle = "#fff"; pctx.fillStyle = "#fff"; pctx.lineWidth = M.style === "mnist" ? 34 : 14;
  pctx.lineCap = "round"; pctx.lineJoin = "round";
  for (const s of strokes) {
    pctx.beginPath(); pctx.moveTo(s[0].x, s[0].y);
    for (const p of s.slice(1)) pctx.lineTo(p.x, p.y);
    if (s.length === 1) pctx.lineTo(s[0].x + 0.1, s[0].y);
    pctx.stroke();
  }
  $("pad-hint").hidden = strokes.length > 0;
}
const pos = (ev) => { const r = pad.getBoundingClientRect(); return { x: ((ev.clientX - r.left) / r.width) * pad.width, y: ((ev.clientY - r.top) / r.height) * pad.height }; };
pad.addEventListener("pointerdown", (ev) => {
  if (stream) return;
  pad.setPointerCapture(ev.pointerId);
  drawing = [pos(ev)]; strokes.push(drawing); redraw(); classify();
});
pad.addEventListener("pointermove", (ev) => {
  if (!drawing) return;
  const p = pos(ev), q = drawing[drawing.length - 1];
  if (Math.hypot(p.x - q.x, p.y - q.y) < 3) return;
  drawing.push(p); redraw(); classify();
});
const end = () => { if (drawing) { drawing = null; classify(); } };
pad.addEventListener("pointerup", end); pad.addEventListener("pointercancel", end);
$("clear").onclick = () => { strokes = []; redraw(); clearResult(); };
$("undo").onclick = () => { strokes.pop(); redraw(); strokes.length ? classify() : clearResult(); };

function clearResult() {
  ++frameId; last = null; $("ev-small").hidden = true;
  $("badge").hidden = true; $("top5").innerHTML = ""; $("loops").innerHTML = "";
  for (const id of ["s-loops", "s-ms", "s-fps"]) $(id).textContent = "–";
  sctx.fillStyle = "#000"; sctx.fillRect(0, 0, 32, 32);
  if (theme !== null) $("theme-line").innerHTML = `お題: <b>${nm(theme)}</b> を描いてください`;
}

// ---- output ----
function show({ perLoop, ms, tokenLogits, grid }) {
  last = { perLoop, tokenLogits, grid };
  const o = opts(), final = perLoop[perLoop.length - 1], k = argmax(final), now = performance.now();
  fpsT.push(now); while (fpsT.length && now - fpsT[0] > 2000) fpsT.shift();
  const fps = fpsT.length > 2 ? ((fpsT.length - 1) * 1000) / (fpsT[fpsT.length - 1] - fpsT[0]) : null;
  $("badge").hidden = false;
  $("badge-label").textContent = `${nm(k)} ${pct(final[k])}`;
  $("badge-meta").textContent = `${perLoop.length}ループ · ${ms.toFixed(0)} ms`;
  $("s-loops").textContent = `${perLoop.length} / ${o.maxLoops}`;
  $("s-ms").textContent = `${ms.toFixed(1)} ms`;
  $("s-fps").textContent = stream && fps ? fps.toFixed(1) : "–";
  const order = final.map((v, i) => i).sort((a, b) => final[b] - final[a]).slice(0, 5);
  $("top5").innerHTML = order.map((i) =>
    `<li><span>${nm(i)}</span><span class="track"><span class="fill" style="width:${(100 * final[i]).toFixed(1)}%"></span></span><span>${pct(final[i])}</span></li>`).join("");
  const cards = [];
  for (let t = 0; t < o.maxLoops; t++) {
    if (t < perLoop.length) {
      const p = perLoop[t], j = argmax(p), fin = t === perLoop.length - 1;
      cards.push(`<div class="loop-card${fin ? " final" : ""}"><div class="k">ループ ${t + 1}${fin ? "（採用）" : ""}</div>
        <div class="c">${nm(j)} ${pct(p[j])}</div><div class="track"><div class="fill" style="width:${(100 * p[j]).toFixed(1)}%"></div></div></div>`);
    } else cards.push(`<div class="loop-card skipped"><div class="k">ループ ${t + 1}</div><div class="c">計算せず</div><div class="track"></div></div>`);
  }
  $("loops").innerHTML = cards.join("");
  showEvidence();
  if (theme !== null) {
    const hit = k === theme && final[k] >= 0.5;
    $("theme-line").innerHTML = `お題: <b>${nm(theme)}</b>${hit ? `<span class="ok">正解！（${perLoop.length}ループで ${pct(final[k])}）</span>` : ""}`;
  }
}

// ---- camera (digits on paper) ----
$("cam").onclick = async () => {
  if (stream) { stopCam(); return; }
  if (!navigator.mediaDevices?.getUserMedia) { $("status").textContent = "このブラウザではカメラを使えません。"; return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false });
  } catch (err) {
    stream = null;
    $("status").textContent = `カメラを起動できませんでした: ${err.name === "NotAllowedError" ? "カメラの使用が許可されていません" : err.message}`;
    return;
  }
  const v = $("video"); v.srcObject = stream; await v.play().catch(() => {});
  v.hidden = false; pad.hidden = true; $("pad-hint").hidden = true;
  $("cam").textContent = "カメラをやめて描く";
  $("seen-hint").textContent = "モデルが見ている画像（枠の中の黒っぽい部分をインクとみなし、20×20 に収めて重心を中央に置いたもの）";
  $("status").textContent = "白い紙に黒いペンで大きめに書いた数字1つを、枠いっぱいに写してください。";
  fpsT = []; requestAnimationFrame(classify);
};
function stopCam() {
  stream.getTracks().forEach((t) => t.stop()); stream = null;
  $("video").hidden = true; pad.hidden = false; redraw();
  $("cam").textContent = "紙に書いた数字をカメラで読む";
  strokes.length ? classify() : clearResult();
}

// ---- theme game (sketch) ----
$("theme").onclick = () => {
  let t; do { t = Math.floor(Math.random() * classes.length); } while (t === theme && classes.length > 1);
  theme = t; strokes = []; redraw(); clearResult();
  $("theme-line").hidden = false;
};

// ---- settings ----
$("ev-on").onchange = showEvidence;
$("loops").onclick = (ev) => {
  const card = ev.target.closest(".loop-card");
  if (!card || card.classList.contains("skipped") || !last) return;
  const i = [...$("loops").children].indexOf(card);
  shownLoop = i === last.perLoop.length - 1 ? null : i;
  showEvidence();
};
document.querySelectorAll('input[name="mode"]').forEach((r) => (r.onchange = () => {
  $("tau-ctl").hidden = opts().fixed; $("fixed-ctl").hidden = !opts().fixed; classify();
}));
$("tau").oninput = () => { $("tau-out").textContent = (+$("tau").value).toFixed(2); classify(); };
$("fixed").oninput = () => { $("fixed-out").textContent = $("fixed").value; classify(); };

function fillTables(m) {
  const acc = m.test_fp16.acc_by_loops;
  $("acc-table").tHead.innerHTML = "<tr><th>ループ回数</th><th>正解率</th></tr>";
  $("acc-table").tBodies[0].innerHTML = Object.keys(acc).map((k) =>
    `<tr${+k > 4 ? ' class="untrained"' : ""}><td>${k}${+k === 4 ? "（学習時）" : +k > 4 ? "（学習していない回数）" : ""}</td><td>${(100 * acc[k]).toFixed(1)}%</td></tr>`).join("");
  $("ee-table").tHead.innerHTML = "<tr><th>しきい値 τ</th><th>正解率</th><th>平均ループ数</th></tr>";
  $("ee-table").tBodies[0].innerHTML = m.test_fp16.early_exit_max4.map((r) =>
    `<tr><td>${r.tau}</td><td>${(100 * r.acc).toFixed(1)}%</td><td>${r.mean_loops.toFixed(2)}</td></tr>`).join("");
}
redraw();
