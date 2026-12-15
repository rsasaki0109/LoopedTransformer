# Looped language model in the browser

A page that runs the Phase 9 looped MoE language model (`loop_moe_E16_supmid` and
`loop_moe_E16`, seed 0; see [docs/phase9_lm.md](../../phase9_lm.md) §5b and §5c) in plain
JavaScript, one token at a time with a KV cache, inside a Web Worker. The number of
loops T can be set from 1 to 8, and T=1–4 can be compared side by side.

Files:
- `lm.js`: the forward pass (prelude → shared block × T with input injection → coda →
  tied head; LayerNorm, RoPE attention, GELU MLP, top-1 MoE with gate).
- `tokenizer.js`: byte-level BPE reading the `tokenizers` JSON.
- `worker.js`, `app.js`, `index.html`, `style.css`: the page (it reuses the stylesheet of
  `../vision-looped-moe/`).
- `models/`: float16 weights and manifests written by `scripts/export_lm_demo.py`, and
  the tokenizer. 21.6 MB per model.

Checks (run in this repository):
- `scripts/export_lm_demo.py` measures the validation loss (512 windows) with fp32 and
  with the fp16-rounded weights. The difference is at most 0.0001 at T=1–4; both are
  stored in the manifests.
- `python docs/demo/looped-lm/test/make_reference.py --run <run dir>` writes greedy
  decodes from PyTorch with the same fp16 weights (3 prompts × T = 1, 2, 4, 24 tokens).
  `node docs/demo/looped-lm/test/check_against_pytorch.mjs` compares them with the JS
  code. For `loop_moe_E16_supmid`: prompt token ids identical, 0 / 216 greedy tokens
  different, 0 / 630 expert choices different, max |logit difference| 5.7e-6 (first 64
  logits of every step).
- The tokenizer also matched `tokenizers` on 5 harder strings (non-ASCII, emoji, tabs,
  repeated spaces and newlines).

Training data: TinyStories (CDLA-Sharing-1.0), English only.
