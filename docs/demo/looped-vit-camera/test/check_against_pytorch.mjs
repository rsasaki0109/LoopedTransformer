// Compares vit.js with PyTorch (reference.json from make_reference.py): per-loop logits
// on synthetic images, and early exit. Optionally (--cifar <dir of cifar-10-batches-py>)
// measures accuracy on the first N CIFAR-10 test images in JS.
//   node docs/demo/looped-vit-camera/test/check_against_pytorch.mjs [--cifar DIR] [--n 1000]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { LoopedViT } from "../vit.js";

const here = dirname(fileURLToPath(import.meta.url));
const name = "loop_sup_lin_d128";
const manifest = JSON.parse(readFileSync(join(here, "..", "models", name + ".json"), "utf8"));
const bin = readFileSync(join(here, "..", "models", name + ".bin"));
const buf = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const ref = JSON.parse(readFileSync(join(here, "reference.json"), "utf8"));
function toHWC(chw) {
  const rgba = new Uint8ClampedArray(32 * 32 * 4);
  for (let i = 0; i < 1024; i++) { for (let c = 0; c < 3; c++) rgba[i * 4 + c] = chw[c * 1024 + i]; rgba[i * 4 + 3] = 255; }
  return rgba;
}
for (const simd of [true, false]) {
const model = new LoopedViT(manifest, buf, { simd });
let maxDiff = 0, argmaxMis = 0, total = 0;

for (let i = 0; i < ref.logits.length; i++) {
  const per = model.run(toHWC(ref.images_chw_uint8[i]), { maxLoops: ref.loops });
  for (let t = 0; t < ref.loops; t++) {
    const a = per[t].logits, b = ref.logits[i][t];
    let am = 0, bm = 0;
    for (let k = 0; k < a.length; k++) {
      maxDiff = Math.max(maxDiff, Math.abs(a[k] - b[k]));
      if (a[k] > a[am]) am = k; if (b[k] > b[bm]) bm = k;
    }
    argmaxMis += am !== bm; total++;
  }
  const early = model.run(toHWC(ref.images_chw_uint8[i]), { maxLoops: 4, tau: 0.9 });
  const want = ref.logits[i].slice(0, 4).findIndex((l) => { const m = Math.max(...l); const s = l.reduce((a, v) => a + Math.exp(v - m), 0); return 1 / s >= 0.9; });
  if (early.length !== (want < 0 ? 4 : want + 1)) { console.log("early-exit mismatch on image", i); process.exitCode = 1; }
}
{ // per-patch logits average to the logits (head has no bias in this model)
  const per = model.run(toHWC(ref.images_chw_uint8[0]), { maxLoops: 3 });
  let dec = 0;
  for (const r of per) for (let k = 0; k < model.C; k++) {
    let m = 0; for (let i = 0; i < model.N; i++) m += r.tokenLogits[i * model.C + k];
    dec = Math.max(dec, Math.abs(m / model.N + (model.headL.b ? model.headL.b[k] : 0) - r.logits[k]));
  }
  console.log(`[${model.backend}] per-patch logit decomposition: max |mean - logit| ${dec.toExponential(2)}`);
  if (dec > 1e-4) process.exitCode = 1;
}
console.log(`[${model.backend}] logits: max |diff| ${maxDiff.toExponential(2)} over ${total} (image, loop) pairs, argmax mismatches ${argmaxMis}`);
if (maxDiff > 1e-3 || argmaxMis) process.exitCode = 1;
}
const model = new LoopedViT(manifest, buf);

const ai = process.argv.indexOf("--cifar");
if (ai > 0) {
  const ni = process.argv.indexOf("--n");
  const N = ni > 0 ? +process.argv[ni + 1] : 1000;
  const raw = readFileSync(join(process.argv[ai + 1], "test_batch"));
  // Python pickle of a dict; the image data is one contiguous 10000*3072 uint8 block and the
  // labels a list of ints. Find the data block by its length marker and labels by order.
  const { data, labels } = parseCifarPickle(raw);
  const correct = new Array(8).fill(0); let t0 = performance.now(), early = { c: 0, loops: 0 };
  for (let i = 0; i < N; i++) {
    const img = toHWC(data.subarray(i * 3072, (i + 1) * 3072));
    const per = model.run(img, { maxLoops: 8 });
    per.forEach((p, t) => { correct[t] += argmax(p.probs) === labels[i]; });
    let k = per.slice(0, 4).findIndex((p) => Math.max(...p.probs) >= 0.9); k = k < 0 ? 3 : k;
    early.c += argmax(per[k].probs) === labels[i]; early.loops += k + 1;
  }
  console.log(`CIFAR-10 test, first ${N} images, JS fp16 weights (${model.backend}, ${((performance.now() - t0) / N).toFixed(1)} ms/image for 8 loops):`);
  console.log("  acc by loops:", correct.map((c) => (c / N).toFixed(4)).join(" "));
  console.log(`  early exit tau=0.9 max 4: acc ${(early.c / N).toFixed(4)}, mean loops ${(early.loops / N).toFixed(2)}`);
}
function argmax(a) { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; }
function parseCifarPickle(buf) {
  // data: numpy array bytes appear as a single SHORT_BINBYTES/BINBYTES/BINSTRING of 30720000 bytes.
  const L = 10000 * 3072;
  let off = -1;
  for (let i = 0; i < buf.length - 5; i++) if (buf.readUInt32LE(i + 1) === L && (buf[i] === 0x42 || buf[i] === 0x54)) { off = i + 5; break; }
  if (off < 0) throw new Error("data block not found");
  const data = new Uint8Array(buf.buffer, buf.byteOffset + off, L);
  const s = buf.indexOf(Buffer.from("labels"));
  const labels = [];
  for (let i = s; labels.length < 10000 && i < buf.length; i++) {
    if (buf[i] === 0x4b) { labels.push(buf[i + 1]); i++; } // BININT1
  }
  return { data, labels };
}
