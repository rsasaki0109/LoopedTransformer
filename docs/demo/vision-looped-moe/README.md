# Vision Looped MoE Transformer — browser demo

A static page that runs the 100M-parameter Vision Looped MoE Transformer of
[alfredplpl/Vision-Looped-MoE-Transfomer](https://github.com/alfredplpl/Vision-Looped-MoE-Transfomer)
(MIT) entirely in the browser. The model has one Transformer block (attention + top-1 mixture of
64 expert MLPs) applied 3 times. The page shows, for every loop:
- the expert each 32×32 patch is routed to (and which patches switched expert);
- the class predicted from the class token at that point;
- how many patches each expert handles.

- **Inputs:**
  - the samples, or your own image;
  - the phone / PC camera: the central square of the live video, with one shot or
    continuous classification. It needs HTTPS, which GitHub Pages provides.
  - On phones, a photo taken with the camera app also works.
- **Weights:** downloaded on demand, straight from
  [Hugging Face](https://huggingface.co/alfredplpl/Vision-Looped-MoE-Transfomer-100M)
  (`visualatom-inference.pt`, 399 MB, MIT). They are cached with the Cache API. Nothing is
  hosted here.
- **Samples:** 16 images from [VisualAtom-1k](https://huggingface.co/datasets/alfredplpl/VisualAtom-1k)
  (CC0), drawn at random. They are probably in the model's training split.
- **Code:**
  - `torchzip.js` reads the `torch.save` zip and pickle without executing anything.
  - `engine.js` is the forward pass in plain JavaScript.
  - `worker.js` runs it off the main thread.
  - `app.js`, `index.html` and `style.css` are the page.

## Check against PyTorch

`test/check_against_pytorch.mjs` compares the JavaScript forward pass with PyTorch. It checks
the logits after each loop and the expert of every token.

```
node test/check_against_pytorch.mjs visualatom-inference.pt ref.json
```

`ref.json` is written from the original PyTorch model. It maps each raw 512×512 RGB file to
`{"logits_by_loop": [...], "routes": [...]}`.

Measured on 3 sample images, 5 loops each (2,313 routing decisions):
- max |logit difference| 1.4e-5;
- 0 routing mismatches.

## Run locally

```
cd docs && python -m http.server 8000
# open http://localhost:8000/demo/vision-looped-moe/
# a local copy of the weights: ...?model=<same-origin path to the .pt>
```

Timing: one loop took about 1 s in headless Chromium on a busy 4-core Xeon (2.3 GHz).
