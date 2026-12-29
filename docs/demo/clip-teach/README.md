# 見せて覚えるカメラ: few-shot with CLIP features and a "none of these" answer (not looped)

Live: https://rsasaki0109.github.io/LoopedTransformer/demo/clip-teach/

The user shows a few examples of each thing (hold "覚える", or photos). Each is turned into a 512-number CLIP ViT-B/32
image embedding (`q8`, ≈89 MB, `../clip-camera/worker.js`; downloaded when first used). Nothing is trained; embeddings and
small thumbnails are kept in `localStorage`. The looped counterpart is `../looped-vit-teach/`.

`classify.js` (used by the page and by the evaluation):
1. subtract the average image embedding (`mean_image.bin`) and L2-normalise;
2. take the class whose mean is nearest (cosine);
3. answer "どれでもない" if the average similarity to that class's examples is below the threshold (0.30, slider),
   or if an example taught as "これ以外" is nearer than the class's nearest example.

`mean_image.bin` (and `mean_image_q4f16.bin` for the GPU model) is the mean of 51 class means of [Caltech 101](https://data.caltech.edu/records/mzrjq-6wc02) (CC BY 4.0, Li et al.; 30 images per class).

## Measured

All with the page's ONNX files in Node.js. Full output: `results/demo_models/fewshot_clip_q8.json`.

**No rejection** (`scripts/fewshot_clip_demo.py`, plain cosine to class means, 600 episodes, 15 queries per class).
The CIFAR-10 row uses the same episodes as `fewshot_vit_demo.py`; the looped CIFAR-100 ViT scores 0.574 at 5-way 5-shot there.

| data | 2-way 5-shot | 5-way 1-shot | 5-way 5-shot | 5-way 10-shot | 10-way 5-shot |
|---|---|---|---|---|---|
| Imagenette val (1000 photos) | 0.992 | 0.892 | **0.978** | 0.984 | 0.960 |
| Caltech 101 (3030 photos) | 0.995 | 0.923 | 0.980 | 0.984 | 0.963 |
| CIFAR-10 test | 0.953 | 0.697 | **0.867** | 0.892 | 0.794 |
| CIFAR-100 test | 0.950 | 0.687 | 0.867 | 0.892 | 0.787 |
| Imagewoof val (dog breeds, 1000 photos) | 0.891 | 0.474 | **0.733** | 0.805 | 0.609 |
| SVHN (3000 images) | 0.594 | 0.242 | 0.310 | 0.340 | 0.186 |

**With rejection** (`tools/eval_classify.mjs`, 5 taught + 5 untaught classes, threshold 0.30, 150 episodes; "others" = 5
examples of each untaught class taught as "これ以外"):

| data | shots | others | taught: right | wrong class | none | untaught: none |
|---|---|---|---|---|---|---|
| Imagenette | 1 | no | 77.0 % | 2.4 % | 20.6 % | 92.0 % |
| Imagenette | 5 | no | 85.1 % | 0.3 % | 14.6 % | 97.0 % |
| Imagenette | 10 | no | 85.0 % | 0.2 % | 14.8 % | 98.0 % |
| Imagenette | 5 | yes | 84.9 % | 0.3 % | 14.9 % | 99.6 % |
| Imagewoof | 5 | no | 70.3 % | 26.1 % | 3.6 % | 6.5 % |
| Imagewoof | 5 | yes | 50.8 % | 13.6 % | 35.6 % | 79.6 % |

**Choosing the score.** The threshold comes from the other 50 Caltech classes (keep 90 % of taught queries) and is tested
on other data. AUROC, 5-way 5-shot, Imagenette: raw cosine 0.961, centred cosine 0.977, centred average similarity 0.973.
The centred class-mean threshold moves with the number of examples (0.263 / 0.430 / 0.466 for 1 / 5 / 10 shots); the average
similarity barely does (0.263 / 0.311 / 0.314), so one slider value works, and it is what the page uses.
Calibrating on CIFAR-100 instead failed: with centred cosine only 0.7 % of untaught Imagenette queries were rejected
(an earlier run of the same script, mean and threshold from all 100 classes; not in the JSON).
In the other direction the Caltech-calibrated average-similarity threshold rejects only 3.2 % of untaught CIFAR-10 images, i.e. blurry images need a higher slider value.

**In the page** (headless Chromium, Imagenette photos, 3 classes × 5 taught): 26 / 30 taught photos right, the other 4 answered
"どれでもない"; 20 / 20 photos of two untaught classes answered "どれでもない". Holding the button on a fake camera, a short tap,
and reloading (examples kept) work. Phone speed and accuracy on real camera frames are not measured.

## Speed: CPU cores or GPU (`../clip-engine.js`, shared with clip-camera)

* **Several CPU cores.** WebAssembly threads need a cross-origin isolated page. GitHub Pages cannot send the headers, so a small
  service worker (`../clip-sw.js`, scope `/demo/clip-*`) adds them; the first visit reloads once. Default: half the cores, at most 4.
  Without a service worker the page still works on one core.
* **GPU (WebGPU).** Uses the `q4f16` file (≈53 MB; `q4`, ≈64 MB, if the GPU has no 16-bit floats).
* **"速さくらべ"** runs each option on the device (up to 12 frames each, median after the first 2) and keeps the fastest.
  If an option fails to load, or the tab crashed while loading it, the page falls back to a lighter one.

| headless Chromium, 4-core machine, clip-teach page | 1 core | 2 cores | 4 cores |
|---|---|---|---|
| "速さくらべ", ms per image | 206 | 124 | 95 |
| camera running, median ms (two runs) | – | 113, 159 | 79, 108 |

The second row varies between runs. **Not measured: any phone, any real GPU.** The GPU path was only checked for correct output
with software emulation (`q4` fallback; embeddings match Node.js, cosine 1.00000 on 2 photos); the `q4f16` file was run in Node.js only.
On the CPU, the browser's `q8` embeddings differ slightly from Node.js (cosine 0.991 and 0.992 on the same photos).

**iPhone / Safari (WebKit).** The first version did not start on an iPhone. Reproduced in WebKitGTK 2.52.6 (4-core machine), two causes:
* in a cross-origin isolated page WebKit does not start a module worker with a static import from another site; the worker now uses `import()`;
* the library's default engine build also contains the GPU code. Loading took 66 s with a 2.9 GB web process (once > 8 GB and killed);
  with the CPU-only build it takes 4 s and ≈0.8 GB. CPU mode now uses that build in every browser, and the GPU is not offered on WebKit.

"速さくらべ" in WebKitGTK afterwards: 263 / 164 / 122 ms for 1 / 2 / 4 cores, web process at most ≈0.9 GB. Not yet confirmed on an iPhone.

**Accuracy of the GPU model.** Its embeddings are offset from `q8`. With the `q8` average image only 71.5 % of untaught Imagenette
photos were rejected (`q8`: 97.0 %), so it has its own `mean_image_q4f16.bin` (same Caltech photos), and each example is centred with the
average image of the model that made it. `tools/eval_classify.mjs`, 5 shots, threshold 0.30, no "これ以外":

| data | taught on | recognised on | right | wrong class | none | untaught: none |
|---|---|---|---|---|---|---|
| Imagenette | q8 (CPU) | q8 | 85.1 % | 0.3 % | 14.6 % | 97.0 % |
| Imagenette | q4f16 (GPU) | q4f16 | 90.5 % | 0.5 % | 8.9 % | 94.5 % |
| Imagenette | q8 | q4f16 | 82.1 % | 0.3 % | 17.6 % | 98.3 % |
| Imagenette | q4f16 | q8 | 82.6 % | 0.2 % | 17.2 % | 98.4 % |
| Imagewoof | q8 | q8 | 70.3 % | 26.1 % | 3.6 % | 6.5 % |
| Imagewoof | q4f16 | q4f16 | 73.1 % | 24.2 % | 2.6 % | 4.4 % |
| Imagewoof | q8 | q4f16 | 70.3 % | 25.3 % | 4.4 % | 7.9 % |

Closed set, 5-way 5-shot with `q4f16`: Imagenette 97.5 %, Caltech 98.2 %, Imagewoof 74.2 %. Full output: `results/demo_models/fewshot_clip_q4f16.json`.
