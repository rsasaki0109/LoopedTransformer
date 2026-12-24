// CLIP image embeddings (L2-normalised, float32) for a raw HWC uint8 square image file,
// one image at a time with the same processor and ONNX files as the page.
// Usage: node embed_images.mjs <in.u8> <out.f32> <q8|fp16> [shard] [shards] [size]
import { AutoProcessor, CLIPVisionModelWithProjection, RawImage } from '@huggingface/transformers';
import fs from 'fs';
const [,, inp, out, dtype, shard = '0', shards = '1', size = '32'] = process.argv;
const M = 'Xenova/clip-vit-base-patch32', D = 512, S = +size, B = S * S * 3;
const proc = await AutoProcessor.from_pretrained(M);
const vm = await CLIPVisionModelWithProjection.from_pretrained(M, { dtype, session_options: { intraOpNumThreads: +shards > 1 ? 1 : 0 } });
const all = fs.readFileSync(inp), N = all.length / B;
const lo = Math.floor(N * shard / shards), hi = Math.floor(N * (+shard + 1) / shards);
const X = all.subarray(lo * B, hi * B), n = hi - lo, E = new Float32Array(n * D);
for (let i = 0; i < n; i++) {
  if (i % 500 === 0) console.log(shard, i, n);
  const img = new RawImage(new Uint8ClampedArray(X.subarray(i * B, (i + 1) * B)), S, S, 3);
  const e = (await vm(await proc(img))).image_embeds.data;
  let s = 0; for (const v of e) s += v * v; s = Math.sqrt(s);
  for (let j = 0; j < D; j++) E[i * D + j] = e[j] / s;
}
fs.writeFileSync(out, Buffer.from(E.buffer));
console.log('done', inp, dtype, n);
