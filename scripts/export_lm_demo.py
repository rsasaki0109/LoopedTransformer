"""Export trained Phase 9 LMs for the browser demo (docs/demo/looped-lm/).

Writes, per run, ``<out>/<name>.bin`` (all tensors as little-endian float16, in the order
of the manifest) and ``<out>/<name>.json`` (config, tensor names / shapes / offsets, and
the validation loss by loop count measured here with fp32 and with fp16-rounded weights,
so the demo can show what the rounding costs). Also copies the tokenizer.

    python scripts/export_lm_demo.py --data <tinystories dir> \
        --runs results/phase9_lm/<mid>/loop_moe_E16_supmid__s0 ... --out docs/demo/looped-lm/models
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_lm  # noqa: E402

from looped_transformer.models import build_model  # noqa: E402
from looped_transformer.models.config import ModelConfig  # noqa: E402


def load(run: Path):
    res = json.loads((run / "result.json").read_text())
    model = build_model(ModelConfig.from_dict(res["config"]))
    model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
    return model.eval(), res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_eval", type=int, default=512)
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    va = train_lm.load_tokens(Path(args.data) / "valid.bin")
    ev = train_lm.eval_starts(len(va), args.n_eval, 256)
    for run in map(Path, args.runs):
        model, res = load(run)
        cfg = model.cfg
        T = cfg.num_loops
        name = run.name.split("__")[0]
        with torch.no_grad():
            loss32 = train_lm.eval_loss(model, va, ev, 256, T)
            sd = {k: v for k, v in model.state_dict().items() if k != "head.weight"}  # tied
            for p in model.parameters():
                p.copy_(p.half().float())
            loss16 = train_lm.eval_loss(model, va, ev, 256, T)
        tensors, off, blobs = [], 0, []
        for k, v in sd.items():
            a = v.detach().numpy().astype("<f2")
            tensors.append({"name": k, "shape": list(v.shape), "offset": off})
            blobs.append(a.tobytes())
            off += a.nbytes
        (out / f"{name}.bin").write_bytes(b"".join(blobs))
        man = {"name": name, "source_run": str(run), "variant": res["variant"], "config": cfg.to_dict(),
               "params": model.num_params(), "dtype": "float16", "bytes": off, "tensors": tensors,
               "val_windows": args.n_eval,
               "val_loss_by_loops_fp32": {t + 1: x for t, x in enumerate(loss32)},
               "val_loss_by_loops_fp16": {t + 1: x for t, x in enumerate(loss16)}}
        (out / f"{name}.json").write_text(json.dumps(man, indent=1))
        print(name, off / 2**20, "MB", [round(x, 4) for x in loss32], [round(x, 4) for x in loss16])
    shutil.copy(Path(args.data) / "tokenizer.json", out / "tokenizer.json")


if __name__ == "__main__":
    main()
