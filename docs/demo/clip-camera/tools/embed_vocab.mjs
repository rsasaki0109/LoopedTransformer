// Precompute CLIP text embeddings for vocab.json (fp32 text model, 8-template ensemble),
// written as fp16 so the page needs no text model for the built-in words.
// Usage (from a folder where @huggingface/transformers@4.3.2 is installed):
//   node embed_vocab.mjs <path/to/clip-camera>
import { AutoTokenizer, CLIPTextModelWithProjection } from '@huggingface/transformers';
import fs from 'fs';
import path from 'path';
const dir = process.argv[2];
const M = 'Xenova/clip-vit-base-patch32';
export const TEMPLATES = ['a photo of a {}.', 'a blurry photo of a {}.', 'a photo of the large {}.',
  'a photo of the small {}.', 'a close-up photo of a {}.', 'a bright photo of a {}.', 'itap of a {}.', 'a good photo of a {}.'];
const vocab = JSON.parse(fs.readFileSync(path.join(dir, 'tools/vocab.json')));
const tok = await AutoTokenizer.from_pretrained(M);
const tm = await CLIPTextModelWithProjection.from_pretrained(M, { dtype: 'fp32' });
const D = 512, n = vocab.length, E = new Float32Array(n * D);
const norm = (a, off) => { let s = 0; for (let j = 0; j < D; j++) s += a[off + j] ** 2; s = Math.sqrt(s); for (let j = 0; j < D; j++) a[off + j] /= s; };
for (const t of TEMPLATES) {
  const out = (await tm(tok(vocab.map(v => t.replace('{}', v.en)), { padding: true, truncation: true }))).text_embeds.data;
  const e = Float32Array.from(out);
  for (let i = 0; i < n; i++) { norm(e, i * D); for (let j = 0; j < D; j++) E[i * D + j] += e[i * D + j]; }
}
for (let i = 0; i < n; i++) norm(E, i * D);
const f16 = new Uint16Array(n * D), f = new Float32Array(1), u = new Uint32Array(f.buffer);
for (let i = 0; i < E.length; i++) {           // round-to-nearest fp16 (values are in [-1, 1])
  f[0] = E[i]; const x = u[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e <= 0) f16[i] = s | Math.round((m | 0x800000) / 2 ** (14 - e)); else f16[i] = s | ((e << 10) + Math.round(m / 8192));
}
fs.writeFileSync(path.join(dir, 'vocab_embeds.bin'), Buffer.from(f16.buffer));
fs.writeFileSync(path.join(dir, 'vocab.json'), JSON.stringify({ model: M, dim: D, templates: TEMPLATES, words: vocab }));
console.log('wrote', n, 'words');
