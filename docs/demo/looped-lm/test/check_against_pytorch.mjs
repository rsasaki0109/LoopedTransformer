// Compares the JS tokenizer and forward pass with PyTorch (reference.json from
// make_reference.py): token ids of the prompts, greedy continuations, the first 64 logits
// of every generated step, and the expert chosen at every loop.
//   node docs/demo/looped-lm/test/check_against_pytorch.mjs [model name]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ByteLevelBPE } from "../tokenizer.js";
import { LoopedLM } from "../lm.js";

const here = dirname(fileURLToPath(import.meta.url));
const ref = JSON.parse(readFileSync(join(here, "reference.json"), "utf8"));
const models = join(here, "..", "models");
const name = process.argv[2] || ref.model;
const tok = new ByteLevelBPE(JSON.parse(readFileSync(join(models, "tokenizer.json"), "utf8")));
const man = JSON.parse(readFileSync(join(models, `${name}.json`), "utf8"));
const bin = readFileSync(join(models, `${name}.bin`));
const buf = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const lm = new LoopedLM(man, buf);

let maxDiff = 0, tokMismatch = 0, tokTotal = 0, routeMismatch = 0, routeTotal = 0, idMismatch = 0;
const t0 = performance.now();
let steps = 0;
for (const c of ref.cases) {
  const ids = tok.encode(c.prompt);
  if (JSON.stringify(ids) !== JSON.stringify(c.prompt_ids)) idMismatch++;
  lm.reset(c.T);
  const seq = c.prompt_ids.slice();
  let g = 0;
  for (let i = 0; i < c.routes.length; i++) {
    const { logits, routes } = lm.step(seq[i]);
    steps++;
    routes.forEach((r, t) => { routeTotal++; if (r[0] !== c.routes[i][t]) routeMismatch++; });
    if (i >= c.prompt_ids.length - 1) {
      for (let j = 0; j < 64; j++) maxDiff = Math.max(maxDiff, Math.abs(logits[j] - c.logits_head64[g][j]));
      let best = 0;
      for (let j = 1; j < logits.length; j++) if (logits[j] > logits[best]) best = j;
      tokTotal++;
      if (best !== c.greedy[g]) tokMismatch++;
      seq.push(c.greedy[g]); // teacher-force PyTorch's choice so one tie cannot derail the rest
      g++;
    }
  }
  if (c.T === 4) console.log(JSON.stringify(tok.decode(seq).slice(0, 90)));
}
const ms = (performance.now() - t0) / steps;
console.log({ model: name, prompt_id_mismatches: idMismatch, max_abs_logit_diff: maxDiff, greedy_mismatches: `${tokMismatch}/${tokTotal}`,
  route_mismatches: `${routeMismatch}/${routeTotal}`, ms_per_step_mixed_T: +ms.toFixed(2) });
const ok = idMismatch === 0 && tokMismatch === 0 && routeMismatch === 0 && maxDiff < 1e-3;
console.log(ok ? "OK" : "MISMATCH");
process.exit(ok ? 0 : 1);
