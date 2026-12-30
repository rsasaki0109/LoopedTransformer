---
title: LoopedTransformer
---

# LoopedTransformer

CPU-first experiments with looped (recurrent-depth) Transformers. Source: [github.com/rsasaki0109/LoopedTransformer](https://github.com/rsasaki0109/LoopedTransformer).

## Demo

All demos: [demo/](demo/) (Japanese UI).

- [Point the camera, read the name](demo/clip-now/) (**not looped**): zero-setup recognition of ≈690 everyday things with a 27 MB TinyCLIP image model. On 770 Caltech 101 photos: 76.4 % top-1, 92.1 % top-3.
- [Show it and the camera remembers](demo/clip-teach/) (**not looped**): few-shot recognition on CLIP ViT-B/32 image features with a "none of these" answer. 5-way 5-shot: 97.8 % on Imagenette photos and 86.7 % on CIFAR-10 (57.4 % for the looped CIFAR-100 ViT on the same episodes). Untaught Imagenette classes are rejected 97.0 % of the time; untaught dog breeds only 6.5 %.
- [Name it and the camera finds it](demo/clip-camera/) (baseline, **not looped**): CLIP ViT-B/32 zero-shot classification in the browser over a candidate list you choose (≈350-word Japanese/English vocabulary with precomputed text embeddings, or free English text). Measured zero-shot on the first 1000 test images: CIFAR-10 83.6 % / CIFAR-100 60.0 % (8-bit, 89 MB) and 88.1 % / 64.8 % (fp16, 176 MB). The target for distilling into a small looped model later.
- [Teach it anything](demo/looped-vit-teach/): show a few examples of anything to the camera and it tells them apart, by nearest class mean on the looped ViT's per-loop features (no training). Features from the CIFAR-100 model by default. Measured on classes the model never saw (CIFAR-10): 5-way 5-shot 57.4 % at loop 4, improving with every loop.
- [Handwritten digits](demo/looped-vit-draw/?m=digits): draw a digit with your finger (or show one written on paper to the camera); a 0.61M-parameter looped ViT trained on MNIST answers while you draw, loop by loop, with an evidence heat map.
- [100 everyday things with the camera](demo/looped-vit-camera/?m=c100): CIFAR-100 looped ViT (48.4 % top-1, 77.7 % top-5 on the CIFAR-100 test set at 4 loops), showing the top 5.
- [Read a digit with the camera](demo/looped-vit-camera/?m=svhn): one digit filling a guide box, read every frame by a looped ViT trained on SVHN (84.9 % on the SVHN test set at 4 loops).
- [Sketch guessing, 30 classes](demo/looped-vit-draw/?m=sketch): draw an apple, a cat, a house…; a looped ViT trained on Quick, Draw! (30 classes, 85.3 % on held-out drawings at 4 loops) guesses while you draw, with a game mode.
- [Real-time camera classification with a looped ViT](demo/looped-vit-camera/): point your phone camera at something; this repo's 0.61M-parameter looped ViT (CIFAR-10, 10 classes) classifies every frame on the device, shows the answer after each loop and stops early once confident.
- [Looped language model in the browser](demo/looped-lm/): generate TinyStories text with this repo's looped MoE LM (11.3M parameters, 16 experts) and change the number of loops T from 1 to 8; compare T=1–4 side by side.
- [Vision Looped MoE Transformer in the browser](demo/vision-looped-moe/): classify images or your camera feed with the 100M model of alfredplpl/Vision-Looped-MoE-Transfomer, and watch the expert routing change from loop to loop.

## Reports (measured results)

- [Phase 1 report](phase1_report.md)
- [Phase 7: full-duplex streaming](phase7_duplex.md)
- [Phase 8: looped ViT on CIFAR-10](phase8_vit.md)
- [Phase 9: looped causal language models](phase9_lm.md)
- [Roadmap](ROADMAP.md) · [Related work](related_work.md) · [Reproducibility](reproducibility.md)
