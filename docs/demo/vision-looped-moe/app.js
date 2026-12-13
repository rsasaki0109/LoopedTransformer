const DEFAULT_MODEL_URL = "https://huggingface.co/alfredplpl/Vision-Looped-MoE-Transfomer-100M/resolve/main/visualatom-inference.pt";
// ?model=<same-origin path> loads a local copy instead (for testing).
const MODEL_URL = (() => {
  const q = new URLSearchParams(location.search).get("model");
  return q && new URL(q, location.href).origin === location.origin ? q : DEFAULT_MODEL_URL;
})();
const SAMPLES = ["00066_66172.jpg", "00123_123646.jpg", "00140_140891.jpg", "00220_220153.jpg",
  "00267_267459.jpg", "00398_398055.jpg", "00471_471325.jpg", "00495_495185.jpg", "00519_519501.jpg",
  "00596_596853.jpg", "00683_683244.jpg", "00797_797926.jpg", "00800_800875.jpg", "00827_827036.jpg",
  "00841_841235.jpg", "00888_888598.jpg"];
const P = 16; // 16 x 16 patches; token 0 is the class token

const $ = (id) => document.getElementById(id);
const state = {
  model: null, image: null, imageEl: null, label: null, results: [], runId: 0, running: false,
  viewLoop: 0, overlay: "changed", expert: null, hover: -1,
};
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const pct = (p) => (p * 100).toFixed(p >= 0.9995 || p < 0.001 ? 1 : 2) + "%";

// ---------- model loading ----------
$("load-btn").onclick = () => {
  $("load-btn").disabled = true;
  document.querySelector("#load-panel .progress").hidden = false;
  $("load-status").textContent = "ダウンロードを開始しています…";
  worker.postMessage({ type: "load", url: MODEL_URL });
};

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    const bar = document.querySelector("#load-panel .bar");
    if (data.phase === "download") {
      const f = data.total ? data.loaded / data.total : 0;
      bar.style.width = `${(f * 100).toFixed(1)}%`;
      $("load-status").textContent = `ダウンロード中: ${(data.loaded / 1e6).toFixed(0)} MB` +
        (data.total ? ` / ${(data.total / 1e6).toFixed(0)} MB` : "");
    } else if (data.phase === "cache") {
      bar.style.width = "100%";
      $("load-status").textContent = "キャッシュから読み込みました。";
    } else if (data.phase === "parse") {
      bar.style.width = "100%";
      $("load-status").textContent = "重みを展開しています…";
    }
  } else if (data.type === "loaded") {
    state.model = data;
    $("load-status").textContent =
      `読み込み完了: ${data.size} 構成、${data.epoch} エポック目、専門家 ${data.experts} 個、学習時のループ回数 ${data.trainedLoops}。`;
    $("load-btn").textContent = "読み込み済み";
    updateRunButton();
    if (state.image) run();
  } else if (data.type === "loop") {
    if (data.runId !== state.runId) return;
    if (state.pendingImage) { // first loop of a new run: swap in its image and results
      state.results = [];
      state.imageEl = state.pendingImage;
      state.pendingImage = null;
      state.shownLabel = state.runLabel;
      state.hover = -1;
    }
    state.results.push(data);
    state.viewLoop = state.results.length - 1;
    $("run-status").textContent = `ループ ${data.loop} / ${$("loops").value} 完了（${data.ms.toFixed(0)} ms）`;
    render();
  } else if (data.type === "done") {
    if (data.runId !== state.runId) return;
    state.running = false;
    const total = state.results.reduce((s, r) => s + r.ms, data.stemMs);
    $("run-status").textContent = `完了: 合計 ${(total / 1000).toFixed(1)} 秒（パッチ化 ${data.stemMs.toFixed(0)} ms + ループ ${state.results.length} 回）`;
    updateRunButton();
    if (cam.stream) {
      const last = state.results[state.results.length - 1];
      $("cam-result").textContent = `予測（ループ ${last.loop} の後）: ${state.model.classes[last.top[0].index]}（${pct(last.top[0].p)}）、` +
        `2位 ${state.model.classes[last.top[1].index]}（${pct(last.top[1].p)}）`;
    }
    if (cam.live && cam.stream) setTimeout(shoot, 50);
    else if (state.queued) { state.queued = false; run(); }
  } else if (data.type === "error") {
    state.running = false;
    $("load-status").textContent = $("run-status").textContent = `エラー: ${data.message}`;
    $("load-btn").disabled = !!state.model;
    updateRunButton();
  }
};

// ---------- inputs ----------
// c: a 512x512 canvas holding the input image
function setCanvas(c, label, button) {
  state.image = c.getContext("2d").getImageData(0, 0, 512, 512);
  state.inputEl = c;
  state.label = label;
  document.querySelectorAll(".gallery button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  updateRunButton();
  if (state.model) { if (state.running) state.queued = true; else run(); }
}

function setImage(src, label, button) {
  const img = new Image();
  img.onload = () => {
    const c = document.createElement("canvas");
    c.width = c.height = 512;
    c.getContext("2d").drawImage(img, 0, 0, 512, 512); // resized to 512x512 like the training code
    setCanvas(c, label, button);
  };
  img.src = src;
}

for (const f of SAMPLES) {
  const b = document.createElement("button");
  b.type = "button";
  b.setAttribute("aria-pressed", "false");
  const label = f.slice(0, 5);
  b.innerHTML = `<img src="samples/${f}" alt="VisualAtom クラス ${label} の画像" loading="lazy"><span>${label}</span>`;
  b.onclick = () => setImage(`samples/${f}`, label, b);
  $("gallery").appendChild(b);
}
$("file").onchange = $("file-cam").onchange = (e) => {
  const f = e.target.files[0];
  if (f) setImage(URL.createObjectURL(f), null, null);
};

// ---------- camera ----------
const cam = { stream: null, facing: "environment", live: false };
const video = $("cam");

async function startCamera() {
  stopCamera();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("cam-status").textContent = "このブラウザではカメラを使えません（HTTPS のページで開いているか確認してください）。下の「カメラアプリで撮る」を使えます。";
    return;
  }
  try {
    cam.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: cam.facing }, width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false,
    });
  } catch (err) {
    $("cam-status").textContent = `カメラを起動できませんでした: ${err.name === "NotAllowedError" ? "カメラの使用が許可されていません" : err.message}`;
    return;
  }
  video.srcObject = cam.stream;
  await video.play().catch(() => {});
  const settings = cam.stream.getVideoTracks()[0].getSettings();
  // front cameras are shown mirrored, like a mirror; the captured image is not mirrored
  $("camera-wrap").classList.toggle("mirror", settings.facingMode === "user" || (!settings.facingMode && cam.facing === "user"));
  $("camera-wrap").hidden = false;
  $("cam-stop").hidden = false;
  $("cam-start").hidden = true;
  const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
  $("cam-switch").hidden = devices.filter((d) => d.kind === "videoinput").length < 2;
  $("cam-shot").disabled = false;
  $("cam-live").disabled = false;
  $("cam-status").textContent = state.model ? "破線の枠の中が分類されます。" : "破線の枠の中が分類されます。先に「モデルを読み込む」を押してください。";
}

function stopCamera() {
  if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
  cam.stream = null;
  cam.live = false;
  $("cam-live").checked = false;
  $("cam-live").disabled = true;
  $("cam-shot").disabled = true;
  $("cam-stop").hidden = true;
  $("cam-switch").hidden = true;
  $("cam-start").hidden = false;
  $("camera-wrap").hidden = true;
}

// the central square of the current frame, scaled to 512x512
function captureFrame() {
  const w = video.videoWidth, h = video.videoHeight;
  if (!w || !h) return null;
  const side = Math.min(w, h);
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  c.getContext("2d").drawImage(video, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 512, 512);
  return c;
}

function shoot() {
  const c = captureFrame();
  if (!c) { $("cam-status").textContent = "映像の準備中です。少し待ってからもう一度押してください。"; return; }
  if (!state.model) { $("cam-status").textContent = "先に「モデルを読み込む」を押してください。"; }
  setCanvas(c, null, null);
}

$("cam-start").onclick = startCamera;
$("cam-stop").onclick = stopCamera;
$("cam-switch").onclick = () => { cam.facing = cam.facing === "environment" ? "user" : "environment"; startCamera(); };
$("cam-shot").onclick = shoot;
$("cam-live").onchange = (e) => {
  cam.live = e.target.checked;
  if (cam.live && !state.running) shoot();
};
$("loops").oninput = () => { $("loops-out").textContent = $("loops").value; };
$("run-btn").onclick = () => run();
function updateRunButton() { $("run-btn").disabled = !(state.model && state.image) || state.running; }

function run() {
  if (!state.model || !state.image || state.running) return;
  state.running = true;
  state.runId++;
  state.queued = false;
  state.pendingImage = state.inputEl;
  state.runLabel = state.label;
  updateRunButton();
  $("results").hidden = false;
  $("run-status").textContent = "パッチ化しています…";
  const rgba = state.image.data.slice().buffer;
  worker.postMessage({ type: "run", runId: state.runId, rgba, loops: Number($("loops").value) }, [rgba]);
}

// ---------- rendering ----------
document.querySelectorAll('input[name="ov"]').forEach((r) => {
  r.onchange = () => { state.overlay = r.value; drawCanvas(); };
});

function render() {
  renderTabs();
  drawCanvas();
  renderPredictions();
  renderTable();
  renderUsage();
}

function renderTabs() {
  const tabs = $("loop-tabs");
  tabs.innerHTML = "";
  state.results.forEach((r, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(i === state.viewLoop));
    b.textContent = `ループ ${r.loop}${r.loop > state.model.trainedLoops ? "（未学習）" : ""}`;
    b.onclick = () => { state.viewLoop = i; render(); };
    tabs.appendChild(b);
  });
}

function drawCanvas() {
  const cv = $("view"), ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, 512, 512);
  if (state.imageEl) ctx.drawImage(state.imageEl, 0, 0);
  const r = state.results[state.viewLoop];
  const s = 512 / P;
  if (r && state.overlay !== "none") {
    const prev = state.results[state.viewLoop - 1];
    ctx.globalAlpha = 0.45;
    for (let i = 0; i < P * P; i++) {
      const e = r.routes[i + 1];
      let on = false;
      if (state.overlay === "changed") {
        on = prev ? prev.routes[i + 1] !== e : false;
        ctx.fillStyle = css("--changed");
      } else if (state.overlay === "expert" && state.expert !== null) {
        on = e === state.expert;
        ctx.fillStyle = css("--accent");
      }
      if (on) ctx.fillRect((i % P) * s, Math.floor(i / P) * s, s, s);
    }
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = "rgba(128,128,128,0.35)";
  ctx.lineWidth = 1;
  for (let k = 1; k < P; k++) {
    ctx.beginPath(); ctx.moveTo(k * s + 0.5, 0); ctx.lineTo(k * s + 0.5, 512); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, k * s + 0.5); ctx.lineTo(512, k * s + 0.5); ctx.stroke();
  }
  if (state.hover >= 0) {
    ctx.strokeStyle = css("--accent");
    ctx.lineWidth = 3;
    ctx.strokeRect((state.hover % P) * s + 1.5, Math.floor(state.hover / P) * s + 1.5, s - 3, s - 3);
  }
}

$("view").onmousemove = (ev) => {
  if (!state.results.length) return;
  const rect = ev.target.getBoundingClientRect();
  const x = Math.floor(((ev.clientX - rect.left) / rect.width) * P);
  const y = Math.floor(((ev.clientY - rect.top) / rect.height) * P);
  if (x < 0 || y < 0 || x >= P || y >= P) return;
  const i = y * P + x;
  state.hover = i;
  const path = state.results.map((r) => r.routes[i + 1]);
  const cur = state.results[state.viewLoop];
  const tip = $("tip");
  tip.hidden = false;
  tip.innerHTML = `パッチ（行 ${y + 1}, 列 ${x + 1}）<br>専門家: ${path.map((e, k) =>
    k === state.viewLoop ? `<b>${e}</b>` : e).join(" → ")}<br>ループ ${cur.loop} の重み: ${cur.gates[i + 1].toFixed(3)}`;
  const px = ev.clientX - rect.left, py = ev.clientY - rect.top;
  tip.style.left = `${Math.min(px + 14, rect.width - 190)}px`;
  tip.style.top = `${py + 14}px`;
  drawCanvas();
};
$("view").onmouseleave = () => { $("tip").hidden = true; state.hover = -1; drawCanvas(); };

function renderPredictions() {
  const r = state.results[state.viewLoop];
  const ol = $("top5");
  ol.innerHTML = "";
  if (!r) return;
  $("pred-title").textContent = `予測（ループ ${r.loop} の後、上位5クラス）`;
  for (const { index, p } of r.top) {
    const name = state.model.classes[index];
    const li = document.createElement("li");
    if (state.shownLabel && name === state.shownLabel) li.className = "correct";
    li.innerHTML = `<span>${name}${state.shownLabel && name === state.shownLabel ? ' <span class="tag">正解</span>' : ""}</span>` +
      `<span class="track"><span class="fill" style="display:block;width:${Math.max(p * 100, 0.5)}%"></span></span>` +
      `<span style="text-align:right">${pct(p)}</span>`;
    ol.appendChild(li);
  }
}

function renderTable() {
  const tb = $("by-loop");
  tb.innerHTML = "";
  const last = state.results[state.results.length - 1];
  const finalTop = last ? last.top[0].index : null;
  const ref = state.shownLabel !== null ? state.model.classes.indexOf(state.shownLabel) : finalTop;
  $("final-col").textContent = state.shownLabel !== null ? "正解クラスの確率" : "最終1位の確率";
  state.results.forEach((r, i) => {
    const prev = state.results[i - 1];
    let same = "—";
    if (prev) {
      let n = 0;
      for (let k = 1; k <= P * P; k++) if (r.routes[k] === prev.routes[k]) n++;
      same = pct(n / (P * P));
    }
    const tr = document.createElement("tr");
    tr.className = (i === state.viewLoop ? "active " : "") + (r.loop > state.model.trainedLoops ? "untrained" : "");
    tr.innerHTML = `<td>${r.loop}${r.loop > state.model.trainedLoops ? "（未学習）" : ""}</td>` +
      `<td>${state.model.classes[r.top[0].index]}</td><td>${pct(r.top[0].p)}</td>` +
      `<td>${ref >= 0 ? pct(r.probs[ref]) : "—"}</td><td>${same}</td><td>${r.ms.toFixed(0)} ms</td>`;
    tr.onclick = () => { state.viewLoop = i; render(); };
    tb.appendChild(tr);
  });
}

function renderUsage() {
  const r = state.results[state.viewLoop];
  const box = $("usage");
  box.innerHTML = "";
  if (!r) return;
  const E = state.model.experts;
  const counts = new Array(E).fill(0);
  for (let k = 1; k <= P * P; k++) counts[r.routes[k]]++;
  const used = counts.filter((c) => c > 0).length;
  const maxC = Math.max(...counts);
  const top = counts.indexOf(maxC);
  $("usage-title").textContent =
    `専門家ごとの担当パッチ数（ループ ${r.loop}、256パッチ中、使われた専門家 ${used} / ${E}、最多は専門家 ${top} の ${maxC} パッチ）`;
  const W = 820, H = 170, L = 34, B = 22, T = 8, bw = (W - L) / E;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "専門家ごとの担当パッチ数の棒グラフ");
  const yMax = Math.max(4, Math.ceil(maxC / 4) * 4);
  const y = (v) => H - B - (v / yMax) * (H - B - T);
  for (const v of [0, yMax / 2, yMax]) {
    const ln = document.createElementNS(ns, "line");
    ln.setAttribute("x1", L); ln.setAttribute("x2", W); ln.setAttribute("y1", y(v)); ln.setAttribute("y2", y(v));
    svg.appendChild(ln);
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", L - 6); t.setAttribute("y", y(v) + 4); t.setAttribute("text-anchor", "end");
    t.textContent = v;
    svg.appendChild(t);
  }
  counts.forEach((c, e) => {
    const x = L + e * bw;
    if (c > 0) {
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("class", `bar${e === state.expert ? " sel" : ""}`);
      rect.setAttribute("x", x + 1); rect.setAttribute("width", Math.max(bw - 2, 1));
      rect.setAttribute("y", y(c)); rect.setAttribute("height", y(0) - y(c));
      rect.setAttribute("rx", 2);
      svg.appendChild(rect);
    }
    const hit = document.createElementNS(ns, "rect");
    hit.setAttribute("class", "hit");
    hit.setAttribute("x", x); hit.setAttribute("width", bw); hit.setAttribute("y", T); hit.setAttribute("height", H - B - T);
    const title = document.createElementNS(ns, "title");
    title.textContent = `専門家 ${e}: ${c} パッチ`;
    hit.appendChild(title);
    hit.onclick = () => {
      state.expert = e;
      state.overlay = "expert";
      document.querySelector('input[name="ov"][value="expert"]').checked = true;
      render();
    };
    svg.appendChild(hit);
    if (e % 8 === 0) {
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", x + bw / 2); t.setAttribute("y", H - 6); t.setAttribute("text-anchor", "middle");
      t.textContent = e;
      svg.appendChild(t);
    }
  });
  box.appendChild(svg);
}
