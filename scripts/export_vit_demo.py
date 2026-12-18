"""Export a trained looped ViT for the browser demos: the Phase 8 CIFAR-10 model for the
camera demo (docs/demo/looped-vit-camera/), or a grayscale model from
``scripts/train_vit_demo.py`` (``--dataset mnist`` / ``quickdraw``).

Writes ``<out>/<name>.bin`` (all tensors as little-endian float16, in manifest order) and
``<out>/<name>.json`` (config, normalisation, class names, tensor names / shapes /
offsets). The manifest also holds the CIFAR-10 test accuracy by loop count and with
confidence early exit, measured here with fp32 and with the fp16-rounded weights.

    python scripts/export_vit_demo.py --data <cifar-10-batches-py> \
        --run results/phase8_vit_long/<mid>/loop_sup_lin__s0 --out docs/demo/looped-vit-camera/models
    python scripts/export_vit_demo.py --dataset mnist --data <mnist dir> \
        --run results/demo_models/mnist_loop_sup_lin --out docs/demo/looped-vit-digits/models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_vit  # noqa: E402
import train_vit_demo  # noqa: E402

from looped_transformer.models.config import ModelConfig  # noqa: E402
from looped_transformer.vision import build_vit  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


@torch.no_grad()
def per_loop(model, x: torch.Tensor, loops: int, norm=train_vit.normalize) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted class and softmax confidence after every loop: [loops, N] each."""
    preds, confs = [], []
    for i in range(0, len(x), 500):
        lg = model(norm(x[i : i + 500]), num_loops=loops, return_all=True).all_logits
        p = torch.stack(lg).softmax(-1)
        c, k = p.max(-1)
        preds.append(k)
        confs.append(c)
    return torch.cat(preds, 1), torch.cat(confs, 1)


def summarise(pred, conf, y, taus) -> dict:
    cor = pred == y[None]
    out = {"acc_by_loops": {t + 1: cor[t].float().mean().item() for t in range(len(cor))}}
    for mx in (4, len(cor)):  # early exit with at most 4 (the trained count) or all loops
        out[f"early_exit_max{mx}"] = [train_vit.early_exit(cor[:mx], conf[:mx], tau) for tau in taus]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "mnist", "quickdraw", "svhn", "cifar100"], default="cifar10")
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_loops", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(4)
    run = Path(args.run)
    res = json.loads((run / "result.json").read_text())
    cfg = ModelConfig.from_dict(res["config"])
    if args.dataset == "cifar10":
        model = build_vit(cfg, patch=res["args"]["patch"]).eval()
        d = train_vit.load_cifar10(args.data)
        norm, mean, std, classes = train_vit.normalize, train_vit.MEAN.flatten().tolist(), train_vit.STD.flatten().tolist(), CLASSES
    else:
        d = train_vit_demo.LOADERS[args.dataset](Path(args.data))
        model = build_vit(cfg, patch=4, channels=d["x_test"].shape[1]).eval()
        mean, std, classes = res["mean"], res["std"], res["classes"]
        mean, std = (mean, std) if isinstance(mean, list) else ([mean], [std])
        norm = train_vit_demo.make_normalize(res["mean"], res["std"])
    model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
    x, y = d["x_test"], d["y_test"]
    taus = (0.5, 0.7, 0.8, 0.9, 0.95)
    m32 = summarise(*per_loop(model, x, args.max_loops, norm), y, taus)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
    m16 = summarise(*per_loop(model, x, args.max_loops, norm), y, taus)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{res['variant']}_d{model.cfg.d_model}"
    if args.dataset != "cifar10":
        name = f"{args.dataset}_{name}"
    tensors, off, blobs = [], 0, []
    for k, v in model.state_dict().items():
        a = v.detach().numpy().astype("<f2")
        tensors.append({"name": k, "shape": list(v.shape), "offset": off})
        blobs.append(a.tobytes())
        off += a.nbytes
    (out / f"{name}.bin").write_bytes(b"".join(blobs))
    man = {"name": name, "source_run": str(run), "variant": res["variant"], "config": model.cfg.to_dict(),
           "dataset": args.dataset, "image_size": 32, "patch": model.patch, "channels": len(mean),
           "mean": mean, "std": std, "classes": classes, "params": model.num_params(),
           "dtype": "float16", "bytes": off, "tensors": tensors, "test_images": len(y),
           "test_fp32": m32, "test_fp16": m16}
    (out / f"{name}.json").write_text(json.dumps(man, indent=1))
    print(name, off / 2**20, "MB")
    for k in ("test_fp32", "test_fp16"):
        print(k, {t: round(a, 4) for t, a in man[k]["acc_by_loops"].items()},
              [(e["tau"], round(e["acc"], 4), round(e["mean_loops"], 2)) for e in man[k]["early_exit_max4"]])


if __name__ == "__main__":
    main()
