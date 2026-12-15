// Page logic: model loading, single generation, the T=1..4 comparison, the loss table.
const MODELS = {
  loop_moe_E16_supmid: "深層監視あり",
  loop_moe_E16: "深層監視なし",
};
const PROMPTS = [
  "Once upon a time, there was a little",
  "The cat was sad because",
  "Tom and his mom went to the",
  "One day, a big red ball",
];
const MAX_T = 8;

const $ = (id) => document.getElementById(id);
const worker = new Worker("worker.js", { type: "module" });
let loaded = null;       // info of the loaded model
let loops = 4;
let runSeq = 0;          // id of the current generation
let pending = null;      // resolve() of the generation in flight
let target = null;       // { text element, stats element, title } receiving tokens
let busy = false;
let selectedTok = null;

// ---- controls -------------------------------------------------------------------------
for (const p of PROMPTS) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "secondary chip"; b.textContent = p;
  b.onclick = () => { $("prompt").value = p; };
  $("chips").append(b);
}
for (let t = 1; t <= MAX_T; t++) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = t; b.setAttribute("role", "radio");
  b.title = t === 4 ? "学習時のループ回数" : t > 4 ? "学習時より多いループ" : "";
  b.onclick = () => { loops = t; syncTabs(); };
  $("loop-tabs").append(b);
}
function syncTabs() {
  [...$("loop-tabs").children].forEach((b, i) => {
    const on = i + 1 === loops;
    b.setAttribute("aria-checked", on); b.setAttribute("aria-selected", on);
  });
}
syncTabs();
$("temp").oninput = () => {
  const v = Number($("temp").value);
  $("temp-out").textContent = v === 0 ? "0（貪欲）" : v.toFixed(1);
};

function setBusy(b) {
  busy = b;
  $("gen-btn").disabled = b || !loaded;
  $("compare-btn").disabled = b || !loaded;
  $("stop-btn").disabled = !b;
  $("load-btn").disabled = b;
}

// ---- loss table (measured values from the manifests) --------------------------------
async function fillLossTable() {
  const body = $("loss-table").tBodies[0];
  for (const [name, label] of Object.entries(MODELS)) {
    try {
      const man = await (await fetch(`models/${name}.json`)).json();
      const tr = document.createElement("tr");
      tr.dataset.model = name;
      tr.innerHTML = `<td>${label}</td>` + [1, 2, 3, 4].map((t) => `<td>${man.val_loss_by_loops_fp16[t].toFixed(3)}</td>`).join("");
      body.append(tr);
    } catch { /* offline: leave the table empty */ }
  }
  markActiveRow();
}
function markActiveRow() {
  for (const tr of $("loss-table").tBodies[0].rows) tr.classList.toggle("active", !!loaded && tr.dataset.model === loaded.name);
}
fillLossTable();

// ---- loading -------------------------------------------------------------------------
const fmtMB = (b) => (b / 2 ** 20).toFixed(1) + " MB";
$("load-btn").onclick = () => {
  const name = document.querySelector('input[name="model"]:checked').value;
  loaded = null;
  setBusy(true);
  $("stop-btn").disabled = true;
  $("load-status").textContent = "読み込み中…";
  document.querySelector(".progress").hidden = false;
  worker.postMessage({ type: "load", tokenizerUrl: "models/tokenizer.json",
    manifestUrl: `models/${name}.json`, weightsUrl: `models/${name}.bin` });
};

worker.onmessage = ({ data }) => {
  switch (data.type) {
    case "progress": {
      if (data.what !== "weights") break;
      const frac = data.total ? data.loaded / data.total : 0;
      document.querySelector(".progress .bar").style.width = `${(frac * 100).toFixed(1)}%`;
      $("load-status").textContent = data.cached ? "キャッシュから読み込み中…" :
        `ダウンロード中… ${fmtMB(data.loaded)}${data.total ? " / " + fmtMB(data.total) : ""}`;
      break;
    }
    case "loaded":
      loaded = data;
      document.querySelector(".progress .bar").style.width = "100%";
      $("load-status").textContent = `${MODELS[data.name]}のモデルを読み込みました（${(data.params / 1e6).toFixed(2)}M パラメータ、` +
        `専門家 ${data.experts} 個、学習時のループ回数 ${data.trainedLoops}、文脈 ${data.maxLen} トークン）。`;
      markActiveRow();
      setBusy(false);
      break;
    case "start":
      if (data.id !== runSeq || !target) break;
      target.stats.textContent = `プロンプト ${data.promptTokens} トークン`;
      break;
    case "token":
      if (data.id !== runSeq || !target) break;
      appendToken(target, data);
      target.stats.textContent = `${data.n} トークン · ${data.msPerToken.toFixed(1)} ms/トークン`;
      break;
    case "done":
      if (data.id !== runSeq) break;
      if (target) {
        const why = { eos: "物語の終わり（<|endoftext|>）", length: "最大トークン数", context: `文脈の上限（${loaded.maxLen} トークン）`, stopped: "停止" }[data.reason];
        target.stats.textContent = (data.n ? `${data.n} トークン · ${data.msPerToken.toFixed(1)} ms/トークン · ` : "") + `終了: ${why}`;
        target.ms = data.msPerToken;
      }
      if (pending) { const r = pending; pending = null; r(data); }
      break;
    case "error":
      $("load-status").textContent = `エラー: ${data.message}`;
      if (target) target.stats.textContent = `エラー: ${data.message}`;
      if (pending) { const r = pending; pending = null; r(null); }
      else setBusy(false);
      break;
  }
};

// ---- generation ----------------------------------------------------------------------
function appendToken(tgt, d) {
  const s = document.createElement("span");
  s.className = "tok";
  s.textContent = d.text;
  s.tabIndex = 0;
  const experts = d.routes.map((r) => r[0]);
  s.dataset.experts = experts.join(",");
  if (experts.length > 1 && experts.some((e) => e !== experts[0])) s.classList.add("switched");
  tgt.text.append(s);
}

function describeToken(s) {
  if (selectedTok) selectedTok.classList.remove("sel");
  selectedTok = s;
  s.classList.add("sel");
  const ex = s.dataset.experts.split(",");
  const shown = JSON.stringify(s.textContent);
  $("token-info").textContent = `トークン ${shown}: ` + ex.map((e, t) => `ループ${t + 1}→専門家${Number(e) + 1}`).join("、") +
    (ex.length > 1 && new Set(ex).size === 1 ? "（全ループで同じ専門家）" : "");
}
document.addEventListener("pointerover", (e) => { if (e.target.classList?.contains("tok")) describeToken(e.target); });
document.addEventListener("focusin", (e) => { if (e.target.classList?.contains("tok")) describeToken(e.target); });
document.addEventListener("click", (e) => { if (e.target.classList?.contains("tok")) describeToken(e.target); });

function run(tgt, T) {
  target = tgt;
  tgt.text.textContent = "";
  const prompt = $("prompt").value;
  const p = document.createElement("span");
  p.className = "prompt-text";
  p.textContent = prompt;
  tgt.text.append(p);
  runSeq += 1;
  return new Promise((resolve) => {
    pending = resolve;
    worker.postMessage({ type: "generate", id: runSeq, prompt, loops: T,
      temperature: Number($("temp").value), topK: 40,
      maxNew: Math.max(1, Math.min(250, Number($("max-new").value) || 80)) });
  });
}

let stopAll = false;
$("gen-btn").onclick = async () => {
  stopAll = false;
  setBusy(true);
  $("compare").hidden = true;
  $("single").hidden = false;
  $("single-title").textContent = `T=${loops}${loops === 4 ? "（学習時と同じ）" : ""}`;
  await run({ text: $("single-text"), stats: $("single-stats") }, loops);
  setBusy(false);
};

$("compare-btn").onclick = async () => {
  stopAll = false;
  setBusy(true);
  $("single").hidden = true;
  const grid = $("compare");
  grid.hidden = false;
  grid.textContent = "";
  const loss = loaded.lossFp16 || {};
  const cards = [1, 2, 3, 4].map((T) => {
    const card = document.createElement("div");
    card.className = "out-card";
    card.innerHTML = `<div class="out-head"><b>T=${T}</b><span class="loss">検証 loss ${loss[T] ? loss[T].toFixed(3) : "—"}</span></div>` +
      `<div class="stats">待機中</div><div class="gen-text"></div>`;
    grid.append(card);
    return { text: card.querySelector(".gen-text"), stats: card.querySelector(".stats") };
  });
  for (let i = 0; i < 4 && !stopAll; i++) await run(cards[i], i + 1);
  setBusy(false);
};

$("stop-btn").onclick = () => {
  stopAll = true;
  worker.postMessage({ type: "stop" });
};
