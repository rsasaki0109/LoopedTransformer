# Real-time camera classification with the looped ViT

A page that classifies the phone or PC camera feed frame by frame with the Phase 8 looped
ViT (`loop_sup_lin`, d=128, 60 epochs, seed 0, 0.61M parameters, CIFAR-10; see
[docs/phase8_vit.md](../../phase8_vit.md)). The centre square of each frame is shrunk to
32×32 and run in a Web Worker. After every loop the coda and head give a prediction; with
early exit the run stops at the first loop whose top softmax probability is ≥ τ (at most
4 loops), otherwise a fixed number of loops (1–8) is run. A photo can also be chosen
instead of the camera. Nothing leaves the device.

Files:
- `vit.js`: the forward pass (4×4 patches → linear + learned positions → prelude →
  shared block × T with additive input injection → coda → LayerNorm → mean → linear;
  pre-norm blocks, bidirectional attention, exact-erf GELU).
- `kernel.c` → `kernel.wasm.js` (`./build_kernel.sh`, clang `--target=wasm32 -msimd128`):
  a WebAssembly SIMD matmul used for every linear layer and for the two attention
  products. Without WebAssembly SIMD `vit.js` falls back to plain JS.
- `worker.js`, `app.js`, `index.html`, `style.css` (reuses `../vision-looped-moe/style.css`).
- `models/`: float16 weights and manifest from `scripts/export_vit_demo.py` (1.2 MB). The
  manifest stores the CIFAR-10 test accuracy (10,000 images) measured in PyTorch with
  fp32 and with the fp16-rounded weights.

Checks (run in this repository):
- `python docs/demo/looped-vit-camera/test/make_reference.py --run <run dir>` writes
  per-loop logits from PyTorch (fp16-rounded weights) for 8 synthetic images (seeded noise
  and gradients; no dataset images are stored). `node docs/demo/looped-vit-camera/test/check_against_pytorch.mjs`
  compares: max |logit difference| 2.35e-6 (WASM SIMD) and 1.91e-6 (plain JS) over 64
  (image, loop) pairs, 0 argmax differences, early-exit loop counts identical.
- With `--cifar <cifar-10-batches-py dir> --n 1000` the same script measures accuracy in JS
  on the first 1000 CIFAR-10 test images: by loops 1–8
  0.784 0.807 0.811 0.813 0.809 0.805 0.802 0.792, identical to PyTorch on the same
  images; early exit τ=0.9 (max 4): 0.813 with 2.33 loops on average.

Speed (measured on this repository's 4-core cloud container, not on a phone):
- Node 22, WASM SIMD: 8.0 ms for 1 loop, 26.5 ms for 4, 44.1 ms for 8 (one image, after
  warm-up). Plain JS was 30 / 93 / 186 ms; before register blocking 60 / 182 / 354 ms.
- Headless Chromium with a fake camera: early exit τ=0.9 used 1 loop on the test pattern,
  7–8 ms per frame, 48 processed frames/s; fixed T=4: 22–25 ms, 31–34 frames/s.

Limits: CIFAR-10 has 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse,
ship, truck) of 32×32 images. Accuracy on real camera images was not measured and may be
much lower than on the CIFAR-10 test set.

Evidence map (added later): the classifier is linear after mean pooling, so the class
logits are exactly the mean over patches of per-patch logits (`vit.js` returns them as
`tokenLogits`; the test checks the decomposition to 2e-7). The page colours each 4×4
patch by its logit for the shown class minus its mean over classes, minus the mean over
patches; a loop card can be tapped to show that loop's map. 

`?m=svhn`: reading one digit with the camera. Model: `loop_sup_lin` layout, 3 channels,
0.61M parameters, trained with `scripts/train_vit_demo.py --dataset svhn` on SVHN
(68,257 train / 5,000 validation from the "train" split; "extra" not used), 8000 steps ×
128 (about 15 epochs), 71 minutes on this 4-core container, seed 0. Test accuracy (26,032
images, fp16 weights) by loops 1–4: 0.8354 / 0.8467 / 0.8486 / 0.8495; early exit τ=0.9
(max 4): 0.8495 with 2.85 loops on average. This is well below published SVHN results
for larger, longer-trained models.
Browser check with a fake camera showing a synthetic sign (one bold digit): when the digit
was about 45 % of the frame height, 7 and 5 were both read as "4"; when it filled the
frame height, 7, 5 and 2 were read correctly and a very wide 8 was read as "5". The page
therefore shows a tall guide box and asks for the digit to fill it. Not a measurement on
real photos.

`?m=c100`: 100 everyday classes. Model: CIFAR-100, `scripts/train_vit_demo.py --dataset
cifar100` (45k train / 5k validation, horizontal flips added to the augmentation), 12000
steps × 128 (about 34 epochs), 75 minutes, seed 0. Test (10,000 images, fp16 weights)
top-1 by loops 1–4: 0.4463 / 0.4804 / 0.4862 / 0.4836; top-5: 0.738 / 0.772 / 0.777 /
0.777 (`results/demo_models/cifar100_top5.json`); early exit τ=0.9 (max 4): 0.4836 at
3.74 loops. Photo check: a CIFAR-100 test apple, enlarged, was answered "りんご".
