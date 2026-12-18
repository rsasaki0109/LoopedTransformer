// "Teach it anything": nearest-class-mean classification on the looped ViT's pooled
// features, taught from the camera (or photos) in the page. No weights are changed.
const $ = (id) => document.getElementById(id);
const BACKBONES = {
  cifar100: { model: "../looped-vit-camera/models/cifar100_loop_sup_lin_d128", fewshot: "fewshot_cifar100.json",
    expl: "CIFAR-100（身近なもの・動物・植物など100種類）で学習したループする ViT（61万パラメータ）",
    note: "モデルが学習していない CIFAR-10 の10種類（飛行機・車・鳥・猫…）から、ランダムに選んだ種類を少ない例で見分けた正解率です（各条件600回の平均）。" },
  cifar10: { model: "../looped-vit-camera/models/loop_sup_lin_d128", fewshot: "fewshot_cifar10.json",
    expl: "CIFAR-10（10種類）で学習したループする ViT（61万パラメータ）",
    note: "モデルが学習していない CIFAR-100 の100種類から、ランダムに選んだ種類を少ない例で見分けた正解率です（各条件600回の平均）。" },
};
const TEMP = 10; // softmax temperature on cosine similarity (display and early exit only)
const LOOPS = 4;
const STORE = "looped-vit-teach-v1";

let backbone = "cifar100";
let worker = null, ready = false, busy = false, frameId = 0, fpsT = [];
let stream = null, facing = "environment", photoTest = null;
let classes = []; // {name, feats: [[Float32Array per loop]], thumbs: [dataURL]}
let teaching = -1, lastTeach = 0;
let pendingTeach = []; // {cls, pixels, thumb} from photo files

const video = $("video");
const mid = document.createElement("canvas"); mid.width = mid.height = 128;
const mctx = mid.getContext("2d");
const small = document.createElement("canvas"); small.width = small.height = 32;
const sctx = small.getContext("2d", { willReadFrequently: true });

function grab(el, w, h) {
  if (!w || !h) return null;
  const s = Math.min(w, h);
  mctx.imageSmoothingEnabled = true; mctx.imageSmoothingQuality = "high";
  mctx.drawImage(el, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 128, 128);
  sctx.imageSmoothingEnabled = true; sctx.imageSmoothingQuality = "high";
  sctx.drawImage(mid, 0, 0, 128, 128, 0, 0, 32, 32);
  return { pixels: sctx.getImageData(0, 0, 32, 32).data, thumb: small.toDataURL() };
}

// ---- storage ----
function save() {
  try {
    localStorage.setItem(`${STORE}:${backbone}`, JSON.stringify(classes.map((c) => ({
      name: c.name, thumbs: c.thumbs.slice(-8), feats: c.feats.map((f) => f.map((v) => Array.from(v, (x) => +x.toFixed(4)))) }))));
  } catch { /* storage full or unavailable: keep in memory only */ }
}
function load() {
  try {
    const s = JSON.parse(localStorage.getItem(`${STORE}:${backbone}`) || "null");
    if (s && s.length) return s.map((c) => ({ name: c.name, thumbs: c.thumbs, feats: c.feats.map((f) => f.map((v) => Float32Array.from(v))) }));
  } catch { /* ignore */ }
  return [{ name: "A", feats: [], thumbs: [] }, { name: "B", feats: [], thumbs: [] }];
}

// ---- prototypes: per loop, the normalised mean of the normalised features ----
const unit = (v) => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return v.map((x) => x / n); };
function prototypes() {
  const taught = classes.map((c, i) => [c, i]).filter(([c]) => c.feats.length > 0);
  if (taught.length < 2) return null;
  const protos = [];
  for (let t = 0; t < LOOPS; t++) {
    protos.push(taught.map(([c]) => {
      const m = new Float32Array(c.feats[0][t].length);
      for (const f of c.feats) { const u = unit(f[t]); for (let i = 0; i < m.length; i++) m[i] += u[i]; }
      return unit(m);
    }));
  }
  return { protos, index: taught.map(([, i]) => i) };
}

// ---- worker ----
function startWorker() {
  if (worker) worker.terminate();
  ready = false; busy = false;
  $("cam-start").disabled = true;
  worker = new Worker(new URL("../looped-vit-camera/worker.js", import.meta.url), { type: "module" });
  worker.onmessage = onMessage;
  const m = BACKBONES[backbone].model;
  worker.postMessage({ type: "load", manifestUrl: new URL(m + ".json", location.href).href, weightsUrl: new URL(m + ".bin", location.href).href });
}
let inflight = null; // what the in-flight frame is for
function onMessage({ data }) {
  if (data.type === "loaded") {
    ready = true;
    $("cam-start").disabled = false;
    $("cam-start").textContent = stream ? "カメラを止める" : "カメラを起動";
    $("status").textContent = `モデルを読み込みました（${(data.manifest.bytes / 1e6).toFixed(1)} MB、計算: ${data.backend === "wasm-simd" ? "WebAssembly SIMD" : "JavaScript"}）。カメラを起動して、まず A と B に何かを教えてください。`;
    pump();
  } else if (data.type === "result") {
    busy = false;
    const job = inflight; inflight = null;
    if (job && job.kind === "teach") addSample(job.cls, data.pooled, job.thumb);
    else if (job && job.kind === "predict" && job.id === frameId) show(data, job.map);
    pump();
  } else if (data.type === "error") {
    busy = false;
    $("status").textContent = `エラー: ${data.message}`;
  }
}

function addSample(ci, pooled, thumb) {
  if (!classes[ci]) return;
  classes[ci].feats.push(pooled.map((p) => Float32Array.from(p)));
  classes[ci].thumbs.push(thumb);
  if (classes[ci].thumbs.length > 8) classes[ci].thumbs.shift();
  save();
  renderClasses();
}

// one job at a time: queued photo samples, then a held teach button, then prediction
function pump() {
  if (!ready || busy) return;
  if (pendingTeach.length) {
    const j = pendingTeach.shift();
    busy = true; inflight = { kind: "teach", cls: j.cls, thumb: j.thumb };
    worker.postMessage({ type: "frame", id: ++frameId, pixels: j.pixels, maxLoops: LOOPS, tau: 2 });
    return;
  }
  const src = stream ? grab(video, video.videoWidth, video.videoHeight) : photoTest;
  if (!src) { if (stream) requestAnimationFrame(pump); return; }
  const now = performance.now();
  if (teaching >= 0 && stream && now - lastTeach > 120) {
    lastTeach = now;
    busy = true; inflight = { kind: "teach", cls: teaching, thumb: src.thumb };
    worker.postMessage({ type: "frame", id: ++frameId, pixels: src.pixels, maxLoops: LOOPS, tau: 2 });
    return;
  }
  const P = prototypes();
  if (!P) { showNeedTeaching(); if (stream) requestAnimationFrame(pump); return; }
  busy = true; inflight = { kind: "predict", id: ++frameId, map: P.index };
  worker.postMessage({ type: "frame", id: frameId, pixels: src.pixels, maxLoops: LOOPS, tau: +$("tau").value,
    prototypes: P.protos, temp: TEMP });
  if (!stream) photoTest = null; // a still photo is classified once
}

// ---- display ----
const pct = (x) => `${(100 * x).toFixed(0)}%`;
function showNeedTeaching() {
  $("badge").hidden = true;
  $("loops").innerHTML = "";
  for (const id of ["s-loops", "s-ms", "s-fps"]) $(id).textContent = "–";
  document.querySelectorAll(".cls").forEach((el) => { el.classList.remove("top"); el.querySelector(".bar div").style.width = "0"; });
}
function show(data, map) {
  const per = data.protoProbs, final = per[per.length - 1];
  const k = final.indexOf(Math.max(...final));
  const now = performance.now();
  fpsT.push(now); while (fpsT.length && now - fpsT[0] > 2000) fpsT.shift();
  const fps = fpsT.length > 2 ? ((fpsT.length - 1) * 1000) / (fpsT[fpsT.length - 1] - fpsT[0]) : null;
  $("badge").hidden = false;
  $("badge-label").textContent = `${classes[map[k]].name} ${pct(final[k])}`;
  $("badge-meta").textContent = `${per.length}ループ · ${data.ms.toFixed(0)} ms`;
  $("s-loops").textContent = `${per.length} / ${LOOPS}`;
  $("s-ms").textContent = `${data.ms.toFixed(1)} ms`;
  $("s-fps").textContent = stream && fps ? fps.toFixed(1) : "–";
  document.querySelectorAll(".cls").forEach((el, i) => {
    const j = map.indexOf(i), p = j >= 0 ? final[j] : 0;
    el.classList.toggle("top", j === k);
    el.querySelector(".bar div").style.width = `${(100 * p).toFixed(1)}%`;
  });
  const cards = [];
  for (let t = 0; t < LOOPS; t++) {
    if (t < per.length) {
      const p = per[t], j = p.indexOf(Math.max(...p)), fin = t === per.length - 1;
      cards.push(`<div class="loop-card${fin ? " final" : ""}"><div class="k">ループ ${t + 1}${fin ? "（採用）" : ""}</div>
        <div class="c">${esc(classes[map[j]].name)} ${pct(p[j])}</div><div class="track"><div class="fill" style="width:${(100 * p[j]).toFixed(1)}%"></div></div></div>`);
    } else cards.push(`<div class="loop-card skipped"><div class="k">ループ ${t + 1}</div><div class="c">計算せず</div><div class="track"></div></div>`);
  }
  $("loops").innerHTML = cards.join("");
}
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function renderClasses() {
  $("classes").innerHTML = classes.map((c, i) => `
    <div class="cls" data-i="${i}">
      <input class="name" value="${esc(c.name)}" aria-label="名前" maxlength="20">
      <button class="teach" type="button">これを覚える</button>
      <div class="row2"><span>${c.feats.length} 枚</span><span class="thumbs">${c.thumbs.map((u) => `<img src="${u}" alt="">`).join("")}</span>
        <label class="file secondary-btn">写真から<input type="file" accept="image/*" multiple></label>
        <button class="del secondary" type="button">消す</button></div>
      <div class="bar"><div></div></div>
    </div>`).join("");
}
$("classes").addEventListener("input", (ev) => {
  const el = ev.target.closest(".cls");
  if (ev.target.classList.contains("name")) { classes[+el.dataset.i].name = ev.target.value || "?"; save(); }
});
$("classes").addEventListener("click", (ev) => {
  const el = ev.target.closest(".cls");
  if (!el || !ev.target.classList.contains("del")) return;
  classes.splice(+el.dataset.i, 1);
  save(); renderClasses();
});
$("classes").addEventListener("change", (ev) => {
  const el = ev.target.closest(".cls");
  if (!el || ev.target.type !== "file") return;
  const ci = +el.dataset.i;
  for (const f of ev.target.files) {
    const img = new Image();
    img.onload = () => { const g = grab(img, img.naturalWidth, img.naturalHeight); if (g) { pendingTeach.push({ cls: ci, ...g }); pump(); } };
    img.src = URL.createObjectURL(f);
  }
  ev.target.value = "";
});
const startTeach = (ev) => {
  const b = ev.target.closest(".teach");
  if (!b) return;
  ev.preventDefault();
  if (!stream) { $("status").textContent = "先にカメラを起動してください（カメラがないときは「写真から」で教えられます）。"; return; }
  teaching = +b.closest(".cls").dataset.i; lastTeach = 0;
  b.classList.add("on");
};
const stopTeach = () => { teaching = -1; document.querySelectorAll(".teach.on").forEach((b) => b.classList.remove("on")); };
$("classes").addEventListener("pointerdown", startTeach);
window.addEventListener("pointerup", stopTeach);
window.addEventListener("pointercancel", stopTeach);

$("add-class").onclick = () => {
  classes.push({ name: String.fromCharCode(65 + (classes.length % 26)), feats: [], thumbs: [] });
  save(); renderClasses();
};
$("reset").onclick = () => {
  if (!confirm("教えた内容をぜんぶ忘れますか？")) return;
  classes = [{ name: "A", feats: [], thumbs: [] }, { name: "B", feats: [], thumbs: [] }];
  save(); renderClasses(); showNeedTeaching();
};
$("tau").oninput = () => { $("tau-out").textContent = (+$("tau").value).toFixed(2); };

// ---- camera ----
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) { $("status").textContent = "このブラウザではカメラを使えません（HTTPS で開いているか確認してください）。「写真から」で教えることはできます。"; return; }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 640 } }, audio: false });
  } catch (err) {
    stream = null;
    $("status").textContent = `カメラを起動できませんでした: ${err.name === "NotAllowedError" ? "カメラの使用が許可されていません" : err.message}`;
    return;
  }
  video.srcObject = stream; await video.play().catch(() => {});
  video.hidden = false; $("photo").hidden = true;
  const st = stream.getVideoTracks()[0].getSettings();
  $("camera-wrap").classList.toggle("mirror", st.facingMode === "user" || (!st.facingMode && facing === "user"));
  $("cam-start").textContent = "カメラを止める";
  const devs = await navigator.mediaDevices.enumerateDevices().catch(() => []);
  $("cam-switch").hidden = devs.filter((d) => d.kind === "videoinput").length < 2;
  fpsT = [];
  pump();
}
function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null; video.srcObject = null;
  $("cam-start").textContent = "カメラを起動"; $("cam-switch").hidden = true;
}
$("cam-start").onclick = () => (stream ? stopCamera() : startCamera());
$("cam-switch").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };

// test with a photo (e.g. without a camera)
window.testPhoto = (img) => { const g = grab(img, img.naturalWidth, img.naturalHeight); photoTest = g; pump(); };
$("test-file").onchange = (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  stopCamera();
  const img = $("photo");
  img.onload = () => { img.hidden = false; video.hidden = true; $("camera-wrap").classList.remove("mirror"); window.testPhoto(img); };
  img.src = URL.createObjectURL(f);
  ev.target.value = "";
};

// ---- few-shot table (measured offline) ----
async function fillFewshot() {
  $("fs-note").textContent = BACKBONES[backbone].note;
  $("expl-model").textContent = BACKBONES[backbone].expl;
  try {
    const r = await (await fetch(BACKBONES[backbone].fewshot)).json();
    const rows = r.results;
    $("fs-table").tHead.innerHTML = `<tr><th>種類の数</th><th>1種類あたりの例</th>${[1, 2, 3, 4].map((t) => `<th>ループ${t}</th>`).join("")}</tr>`;
    $("fs-table").tBodies[0].innerHTML = rows.map((x) => `<tr><td>${x.n_way}</td><td>${x.k_shot}枚</td>${x.acc_by_loops.map((a) => `<td>${(100 * a).toFixed(1)}%</td>`).join("")}</tr>`).join("");
    const ee = (r.early_exit_5way_5shot || []).find((e) => e.temp === TEMP && e.tau === 0.9);
    const fixed = rows.find((x) => x.n_way === 5 && x.k_shot === 5);
    $("fs-ee").textContent = ee && fixed ? `早期終了（τ=0.9、このページの設定）: 5種類×5枚で正解率 ${(100 * ee.acc).toFixed(1)}%、平均 ${ee.mean_loops.toFixed(2)} ループ（4ループ固定なら ${(100 * fixed.acc_by_loops[3]).toFixed(1)}%）。` : "";
  } catch { $("fs-table").hidden = true; }
}

$("backbone").onchange = () => { backbone = $("backbone").value; classes = load(); renderClasses(); showNeedTeaching(); startWorker(); fillFewshot(); };
classes = load(); renderClasses(); startWorker(); fillFewshot();
