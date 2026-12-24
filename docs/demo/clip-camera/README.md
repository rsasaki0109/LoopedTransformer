# 名前で当てるカメラ (CLIP zero-shot) — baseline, not looped

Live: https://rsasaki0109.github.io/LoopedTransformer/demo/clip-camera/

You pick a list of names (or type English ones). The camera frame's CLIP image embedding is compared with each name's
text embedding (cosine × 100 → softmax) and the nearest name is shown. Nothing is trained.

* Model: [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32) (ONNX export of OpenAI CLIP ViT-B/32, MIT),
  run with transformers.js 4.3.2 / ONNX Runtime Web (WebAssembly) in a Web Worker. Weights are fetched from the Hugging Face hub
  at first use and cached by the browser; nothing is committed here.
* Vision model: `q8` (≈89 MB, default "軽量"; `q4f16` ≈53 MB on the GPU) or `fp16` (≈176 MB, "高精度").
* Built-in vocabulary: 347 everyday words with Japanese names, readings and English prompts (`tools/vocab.json`).
  Their text embeddings are precomputed with the fp32 text model, averaged over 8 prompt templates, stored as fp16
  (`vocab_embeds.bin`, 355 KB) by `tools/embed_vocab.mjs`. The page loads no text model for them.
* Free English words load the `q4f16` text model (≈72 MB) on first use and use the same 8 templates.

This is **not a looped model**. It is the reference point (and a possible teacher for distillation) for the looped ViTs in this repo.

## Measured

Zero-shot accuracy on the first 1000 test images (32×32, upscaled to 224 by the CLIP processor), class names only,
Node.js with the same ONNX files (`tools/eval_cifar.mjs`):

| vision | text | prompts | CIFAR-10 | CIFAR-100 |
|---|---|---|---|---|
| fp32 | fp32 | 1 | 87.4 % | 63.3 % |
| q8 | q8 | 1 | 85.2 % | 51.9 % |
| q8 | fp32 | 1 | 82.8 % | 57.4 % |
| fp32 | q8 | 1 | – | 55.9 % |
| q4 | fp32 | 1 | – | 57.2 % |
| fp16 | fp32 | 1 | – | 63.3 % |
| q8 | fp16 / q4f16 / q4 | 1 | – | 57.4 / 57.5 / 57.5 % |
| **q8** | fp32 | 8 | **83.6 %** | **60.0 %** |
| **fp16** | fp32 | 8 | **88.1 %** | **64.8 %** |
| **q4f16** (GPU "軽量") | fp32 | 8 | **81.9 %** | **58.0 %** |

The bold rows are what the page does with the built-in vocabulary. q4f16 text matched fp32 text on CIFAR-100 (57.5 vs 57.4 %),
so it is used for free text.

Speed per image on a 4-core CPU: Node.js ≈30 ms (q8) / ≈40 ms (fp16). Headless Chromium on the same machine, this page's "速さくらべ", q8:
1 core 198 ms, 2 cores 119 ms, 4 cores 112 ms. Before multi-core support (one core, camera running) it was 162 ms (q8) and 327 ms (fp16).
How CPU cores / GPU are used and what was checked: `../clip-teach/README.md`. On the GPU, "軽量" uses `q4f16`. Phone and GPU speed have not been measured.

Browser checks (headless Chromium, Playwright): photos of a cat, a red apple and a cup of coffee (Wikimedia Commons) with all 347 words →
猫 79 %, りんご 87 %, コーヒー 62 %. Fake camera showing the cat → 猫. Custom list with "coffee mug" typed in English
(text model loaded in the browser) → the coffee photo was コップ 70 % / coffee mug 30 %. "ねこ", "イヌ" and "はし" are matched through readings.
