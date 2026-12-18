# Teach it anything (few-shot, in the browser)

The user names a few classes and shows each of them to the camera (hold "これを覚える"),
or picks photos. Each frame is run through a looped ViT (here the Phase 8 CIFAR-10
`loop_sup_lin` model, shared with `../looped-vit-camera/`). The pooled feature after
every loop (the head's input: mean over patches of `norm_f(coda(state))`, 128 numbers) is
stored per example. A new frame is classified by cosine similarity to each class's mean
of the L2-normalised features, loop by loop; the run stops at the first loop where
softmax(10 × cosine) reaches τ (0.9 by default), otherwise after 4 loops. No weights are
trained; the taught features are kept in `localStorage` on the device.

Measured (`scripts/fewshot_vit_demo.py`, fp16-rounded weights, CIFAR-100 test images,
i.e. classes the model was not trained on; random N-way K-shot episodes, 15 queries per
class, 600 episodes per row; `fewshot_cifar10.json` here is a copy of the result):

| N-way | K-shot | loop 1 | loop 2 | loop 3 | loop 4 |
|---|---|---|---|---|---|
| 2 | 1 | 0.641 | 0.655 | 0.672 | 0.684 |
| 2 | 5 | 0.737 | 0.750 | 0.766 | 0.787 |
| 2 | 10 | 0.760 | 0.774 | 0.790 | 0.811 |
| 5 | 1 | 0.365 | 0.379 | 0.396 | 0.415 |
| 5 | 5 | 0.470 | 0.490 | 0.518 | 0.543 |
| 5 | 10 | 0.499 | 0.517 | 0.547 | 0.576 |
| 10 | 1 | 0.224 | 0.235 | 0.248 | 0.263 |
| 10 | 5 | 0.314 | 0.334 | 0.357 | 0.382 |
| 10 | 10 | 0.346 | 0.367 | 0.395 | 0.424 |

Every row improves with every loop. Early exit (5-way 5-shot, 300 episodes): with
temperature 10 and τ=0.9, accuracy 0.532 at 3.17 loops on average vs 0.535 with 4 fixed
loops (other settings are in the JSON; temperature 20 stopped too early, e.g. 0.518 at
2.22 loops for τ=0.9).

Browser check (headless Chromium, photo input, 3 classes × 5 CIFAR-100 test images taught,
20 other images per class tested): 38 / 60 correct with 4 loops, the same count as the
PyTorch features on the same images (38 / 60 at loop 4). Not measured on real camera
input; small 32×32 inputs and a model trained on 10 classes limit what it can separate.
