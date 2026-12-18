# Teach it anything (few-shot, in the browser)

The user names a few classes and shows each of them to the camera (hold "これを覚える"),
or picks photos. Each frame is run through a looped ViT: by default the CIFAR-100 model
(`results/demo_models/cifar100_loop_sup_lin`, 100 classes), or the Phase 8 CIFAR-10
`loop_sup_lin` model; both are the files of `../looped-vit-camera/models/`. The pooled feature after
every loop (the head's input: mean over patches of `norm_f(coda(state))`, 128 numbers) is
stored per example. A new frame is classified by cosine similarity to each class's mean
of the L2-normalised features, loop by loop; the run stops at the first loop where
softmax(10 × cosine) reaches τ (0.9 by default), otherwise after 4 loops. No weights are
trained; the taught features are kept in `localStorage` on the device.

CIFAR-100 model, measured on CIFAR-10 test images (classes it was not trained on; 600
episodes per row; `fewshot_cifar100.json`):

| N-way | K-shot | loop 1 | loop 2 | loop 3 | loop 4 |
|---|---|---|---|---|---|
| 2 | 1 | 0.686 | 0.703 | 0.707 | 0.714 |
| 2 | 5 | 0.800 | 0.814 | 0.821 | 0.826 |
| 2 | 10 | 0.826 | 0.837 | 0.843 | 0.847 |
| 5 | 1 | 0.402 | 0.427 | 0.435 | 0.439 |
| 5 | 5 | 0.533 | 0.557 | 0.567 | 0.574 |
| 5 | 10 | 0.587 | 0.611 | 0.622 | 0.628 |
| 10 | 1 | 0.256 | 0.274 | 0.281 | 0.284 |
| 10 | 5 | 0.371 | 0.395 | 0.406 | 0.411 |
| 10 | 10 | 0.415 | 0.438 | 0.451 | 0.460 |

Early exit (temperature 10, τ=0.9, 5-way 5-shot): 0.577 at 3.53 loops on average.

The two tables use different target classes, so they do not compare the models. On a
common target that neither model was trained on, SVHN digits (300 episodes per row,
`results/demo_models/fewshot_*model_on_svhn.json`), 5-way 5-shot at loop 4: CIFAR-100
model 0.273, CIFAR-10 model 0.234 (chance 0.2); 2-way 10-shot: 0.606 vs 0.541. Both are
weak on digits; there the CIFAR-100 features peak at loop 2 (0.279) instead of improving
to loop 4.

CIFAR-10 model, measured (`scripts/fewshot_vit_demo.py`, fp16-rounded weights, CIFAR-100 test images,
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

Every row improves with every loop (both models on CIFAR targets). Early exit (5-way 5-shot, 300 episodes): with
temperature 10 and τ=0.9, accuracy 0.532 at 3.17 loops on average vs 0.535 with 4 fixed
loops (other settings are in the JSON; temperature 20 stopped too early, e.g. 0.518 at
2.22 loops for τ=0.9).

Browser check (headless Chromium, photo input, 3 classes × 5 CIFAR-100 test images taught,
20 other images per class tested): with the CIFAR-10 model, 38 / 60 correct with 4 loops,
the same count as the PyTorch features on the same images (38 / 60 at loop 4); with the
CIFAR-100 model 55 / 60 (these classes are among its training classes, so this only checks
the pipeline). Not measured on real camera
input; small 32×32 inputs and a model trained on 10 classes limit what it can separate.
