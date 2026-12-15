"""Reference outputs for check_against_pytorch.mjs: greedy decoding with the KV cache in
PyTorch, using the same fp16-rounded weights as the demo. Writes reference.json here.

    python docs/demo/looped-lm/test/make_reference.py --run results/phase9_lm/<mid>/loop_moe_E16_supmid__s0
"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from looped_transformer.models import build_model
from looped_transformer.models.blocks import SparseMoE
from looped_transformer.models.config import ModelConfig

HERE = Path(__file__).parent
PROMPTS = ["Once upon a time, there was a little", "The cat was sad because", "Tom and his mom went to the"]

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--n", type=int, default=24)
args = ap.parse_args()
run = Path(args.run)
res = json.loads((run / "result.json").read_text())
model = build_model(ModelConfig.from_dict(res["config"])).eval()
model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
with torch.no_grad():
    for p in model.parameters():
        p.copy_(p.half().float())
tok = Tokenizer.from_file(str(HERE.parent / "models" / "tokenizer.json"))
moe = [m for m in model.modules() if isinstance(m, SparseMoE)]
out = {"model": run.name.split("__")[0], "cases": []}
with torch.no_grad():
    for T in (1, 2, 4):
        for prompt in PROMPTS:
            ids = tok.encode(prompt).ids
            cache = model.new_cache(1, 256)
            gen, logit_rows, routes = [], [], []
            seq = list(ids)
            for i in range(len(ids) + args.n - 1):
                rt = []
                hooks = [m.register_forward_hook(lambda m, a, o: rt.append(int(m.last_routes.flatten()[0]))) for m in moe]
                lg = model.step(torch.tensor([[seq[i]]]), cache, num_loops=T).logits[0, -1]
                for h in hooks:
                    h.remove()
                routes.append(rt)
                if i >= len(ids) - 1:
                    nxt = int(lg.argmax())
                    logit_rows.append(lg[:64].tolist())
                    gen.append(nxt)
                    seq.append(nxt)
            out["cases"].append({"T": T, "prompt": prompt, "prompt_ids": ids, "greedy": gen,
                                 "logits_head64": logit_rows, "routes": routes,
                                 "text": tok.decode(seq)})
(HERE / "reference.json").write_text(json.dumps(out))
print("wrote", len(out["cases"]), "cases")
