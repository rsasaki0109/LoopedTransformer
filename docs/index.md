---
title: LoopedTransformer
---

# LoopedTransformer

CPU-first experiments with looped (recurrent-depth) Transformers. Source: [github.com/rsasaki0109/LoopedTransformer](https://github.com/rsasaki0109/LoopedTransformer).

## Demo

- [Looped language model in the browser](demo/looped-lm/): generate TinyStories text with this repo's looped MoE LM (11.3M parameters, 16 experts) and change the number of loops T from 1 to 8; compare T=1–4 side by side.
- [Vision Looped MoE Transformer in the browser](demo/vision-looped-moe/): classify images or your camera feed with the 100M model of alfredplpl/Vision-Looped-MoE-Transfomer, and watch the expert routing change from loop to loop.

## Reports (measured results)

- [Phase 1 report](phase1_report.md)
- [Phase 7: full-duplex streaming](phase7_duplex.md)
- [Phase 8: looped ViT on CIFAR-10](phase8_vit.md)
- [Phase 9: looped causal language models](phase9_lm.md)
- [Roadmap](ROADMAP.md) · [Related work](related_work.md) · [Reproducibility](reproducibility.md)
