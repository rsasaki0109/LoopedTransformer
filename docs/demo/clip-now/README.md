# これなに？カメラ: point the camera, read the name (not looped)

Live: https://rsasaki0109.github.io/LoopedTransformer/demo/clip-now/

Made so that a visitor sees what it does at once: an example plays immediately (no download), one button starts the camera, and
everything downloads in the background meanwhile. No teaching, no word list to set up, no settings.

* **Model:** image side of [TinyCLIP ViT-40M/32 Text-19M](https://huggingface.co/wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M) (Microsoft, MIT), from the
  [onnx-community export](https://huggingface.co/onnx-community/TinyCLIP-ViT-40M-32-Text-19M-LAION400M-ONNX). `model.bin` is a gzipped ONNX file, 26.9 MB, built by `tools/build.py`.
* **Words:** 689 (the 347 of `../clip-camera/` plus `tools/words_extra.txt`), text embeddings precomputed (`words.bin`).
* **Answer:** one name when it clearly wins (`rank.js`), otherwise it is marked "もしかして…". Bars show the three highest probabilities (softmax over the 689 words, logit scale 100), and the model is named on the main screen.
* **First visit** runs on one CPU core and never reloads the page; from the second visit `../clip-sw.js` allows several cores. The model is kept in the Cache API.

MobileCLIP-S0 would be smaller (≈12 MB) but its licence allows research use only, so it was not used.

## Measured

**Choosing the model.** Caltech 101 photos, 10 per class, 8 prompts. "347 words": 290 photos of 29 things that are in the clip-camera list,
answered among all 347 words. Speed: headless Chromium, 4-core machine, ONNX Runtime Web 1.31.1, median of 12.

| image model | download | 347 words: top-1 | top-3 | 101 classes: top-1 | ms, 1 core | ms, 2 cores |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 q8 (clip-camera) | 89 MB | 84.1 % | 94.5 % | 88.1 % | – | – |
| TinyCLIP 40M/32, 8 bit per channel | 45 MB | 85.2 % | 94.8 % | 88.5 % | 97 | 55 |
| TinyCLIP 40M/32, 4 bit | 28 MB | 81.7 % | 94.5 % | 86.5 % | 312 | 162 |
| **TinyCLIP 40M/32, 8 bit rounded to multiples of 3, gzip** | **27 MB** | **84.8 %** | **94.8 %** | **87.6 %** | – | – |
| same, multiples of 5 / 7 | 24 / 21 MB | 80.7 / 76.6 % | 92.1 / 90.0 % | 85.1 / 80.0 % | – | – |
| TinyCLIP 39M/16, 8 bit per channel | 41 MB | 82.1 % | 94.1 % | 87.7 % | – | – |
| TinyCLIP 8M/16, 8 bit | 9 MB | 56.6 % | 77.2 % | 68.0 % | 99 | 58 |

The rounded model has the same operations as the 8-bit one. In the page: ≈160 ms for the first frame, 54 ms afterwards on 2 cores.

**The shipped files with all 689 words** (`tools/eval.py`, `results/demo_models/clip_now.json`; 770 photos of 77 covered things):
top-1 76.4 %, top-3 92.1 %. The page gives one name for 78.4 % (67.8 % right, 10.7 % wrong) and "もしかして…" for 21.6 %.
Near-synonyms count as wrong (cup / mug, face / man). For 240 photos of 24 things without a word in the list it still gives a single
(necessarily wrong) name for 29.6 %. The thresholds were chosen on these same photos, so the split is somewhat optimistic.

**Time to value**, headless Chromium with a fake camera: example visible after 0.1–0.3 s. First real answer 1.3 s from a local server,
13.6 s with the page's network limited to 20 Mbit/s, ≈1.0 s on the second visit.

**WebKitGTK 2.52.6** (closest to Safari available here): works on one and two cores; 111–114 ms / 69–76 ms per photo after the first; web process ≈0.6 GB.

Not measured: any phone, and accuracy on real camera frames.
