// node check_against_pytorch.mjs <checkpoint.pt> <ref.json>
// ref.json: {rgbPath: {logits_by_loop: [[...]], routes: [[...]]}} written from PyTorch.
import { readFileSync } from "node:fs";
import { loadTorchCheckpoint } from "../torchzip.js";
import { VisionLoopedMoE } from "../engine.js";

const [ckPath, refPath] = process.argv.slice(2);
const b = readFileSync(ckPath);
const ck = loadTorchCheckpoint(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const model = new VisionLoopedMoE(ck.model, { loops: ck.loops, classes: ck.classes });
const ref = JSON.parse(readFileSync(refPath, "utf8"));
let worst = 0, routeMismatch = 0, routeTotal = 0;
for (const [raw, r] of Object.entries(ref)) {
  const rgb = new Uint8Array(readFileSync(raw));
  const t0 = performance.now();
  const { stemMs, perLoop } = await model.run(rgb, { loops: r.logits_by_loop.length, channels: 3 });
  const ms = performance.now() - t0;
  perLoop.forEach((pl, l) => {
    const want = r.logits_by_loop[l];
    let d = 0;
    for (let i = 0; i < want.length; i++) d = Math.max(d, Math.abs(pl.logits[i] - want[i]));
    worst = Math.max(worst, d);
    if (r.routes[l]) r.routes[l].forEach((e, i) => { routeTotal++; if (e !== pl.routes[i]) routeMismatch++; });
  });
  const last = perLoop[2].logits;
  const top = last.indexOf(Math.max(...last));
  console.log(raw.split("/").pop(), "top1", ck.classes[top], `stem ${stemMs.toFixed(0)} ms, total ${ms.toFixed(0)} ms (${perLoop.length} loops)`);
}
console.log(`max |logit diff| ${worst.toExponential(2)}, route mismatches ${routeMismatch}/${routeTotal}`);
if (worst > 1e-2 || routeMismatch > 0) process.exit(1);
