"""Reference outputs for check_against_pytorch.mjs: per-loop logits of the looped ViT in
PyTorch, with the same fp16-rounded weights as the demo, on synthetic 32x32 images
(seeded random noise and smooth gradients; no dataset images are stored). Writes
reference.json here.

    python docs/demo/looped-vit-camera/test/make_reference.py --run results/phase8_vit_long/<mid>/loop_sup_lin__s0
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
import train_vit  # noqa: E402

from looped_transformer.models.config import ModelConfig  # noqa: E402
from looped_transformer.vision.model import build_vit  # noqa: E402

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--loops", type=int, default=8)
args = ap.parse_args()
run = Path(args.run)
res = json.loads((run / "result.json").read_text())
model = build_vit(ModelConfig.from_dict(res["config"]), patch=res["args"]["patch"]).eval()
model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
with torch.no_grad():
    for p in model.parameters():
        p.copy_(p.half().float())

g = torch.Generator().manual_seed(0)
imgs = [torch.randint(0, 256, (3, 32, 32), generator=g, dtype=torch.uint8) for _ in range(4)]
yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
for k in range(4):
    r = (xx * 8 + k * 40) % 256
    gch = (yy * 8 + k * 60) % 256
    b = ((xx + yy) * 4 + k * 20) % 256
    imgs.append(torch.stack([r, gch, b]).to(torch.uint8))
x = torch.stack(imgs)
with torch.no_grad():
    lg = model(train_vit.normalize(x), num_loops=args.loops, return_all=True).all_logits
out = {"model": run.name.split("__")[0], "loops": args.loops,
       "images_chw_uint8": [im.flatten().tolist() for im in x],
       "logits": [[lg[t][i].tolist() for t in range(args.loops)] for i in range(len(x))]}
(HERE / "reference.json").write_text(json.dumps(out))
print("wrote", len(x), "images x", args.loops, "loops")
