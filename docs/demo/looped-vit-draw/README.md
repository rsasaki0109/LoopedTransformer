# Draw (or show on paper) and classify in real time with a looped ViT

One page, two models (`?m=digits`, `?m=sketch`). The drawing is classified while it is
being drawn; each loop's prediction and an evidence heat map are shown, with confidence
early exit as in `../looped-vit-camera/`. The page reuses that demo's `vit.js` (now with
a 1-channel input), `worker.js` and `evidence.js`.

Models (both: `loop_sup_lin` layout, d=128, 4×4 patches of a 32×32 input, 1 channel,
0.61M parameters, trained with `scripts/train_vit_demo.py` on this repository's 4-core
CPU container, seed 0; exported with `scripts/export_vit_demo.py`):

- digits: MNIST, 3000 steps × 128 (about 7 epochs), 30 minutes.
- sketch: Quick, Draw! (CC BY 4.0), 30 classes, the first 10,000 drawings per class for
  training (500 validation, 1,000 test). Being trained; the page hides this mode until its model is exported.

`prep.js` puts the input in the form the training data has: strokes are rendered with
the bounding box scaled to 20×20 and the centre of mass moved to the centre (MNIST), or
the bounding box scaled to 26×26 and centred (QuickDraw); with the camera, pixels much
darker than the paper (80th percentile brightness) are taken as ink and then treated the
same way.

Evidence map: the classifier is linear after mean pooling, so the logits are exactly
the mean over patches of per-patch logits (checked in
`../looped-vit-camera/test/check_against_pytorch.mjs`). A patch's colour is its logit for
the shown class, minus its mean over classes, minus the mean over patches.
