#!/usr/bin/env python3
"""Accuracy of the page's own files (model.bin, words.*, thresholds of rank.js) on Caltech 101 photos.

Usage: eval.py <full_caltech101.u8 (N,224,224,3)> <full_caltech101.json {"y","names"}> <out.json>
Uses the first 10 prepared photos of each class. A class counts as covered if its name, or the word given in ALIAS, is in the list.
"""
import gzip, json, re, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ALIAS = {"cellphone": "smartphone", "car side": "car", "airplanes": "airplane", "motorbikes": "motorcycle", "rooster": "chicken",
         "water lilly": "water lily", "rhino": "rhinoceros", "sea horse": "seahorse", "binocular": "binoculars", "watch": "wristwatch",
         "headphone": "headphones", "grand piano": "piano", "electric guitar": "guitar", "ceiling fan": "electric fan", "lotus": "lotus flower",
         "buddha": "buddha statue", "dollar bill": "banknote", "ferry": "ship", "faces": "human face", "faces easy": "human face",
         "leopards": "leopard", "windsor chair": "chair", "flamingo head": "flamingo", "crocodile head": "crocodile", "schooner": "sailboat",
         "ketch": "sailboat", "stegosaurus": "dinosaur", "brontosaurus": "dinosaur", "joshua tree": "tree", "inline skate": "roller skates",
         "llama": "alpaca", "crayfish": "lobster", "dalmatian": "dog", "hawksbill": "turtle"}
page = Path(__file__).resolve().parent.parent
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
sure_p, sure_z = map(float, re.search(r"SURE_P = ([\d.]+), SURE_Z = ([\d.]+)", (page / "rank.js").read_text()).groups())
en = [w[1] for w in json.loads((page / "words.json").read_text())]
v = unit(np.fromfile(page / "words.bin", np.int8).reshape(len(en), -1).astype(np.float32))
s = ort.InferenceSession(gzip.decompress((page / "model.bin").read_bytes()))
x = np.memmap(sys.argv[1], np.uint8, "r").reshape(-1, 224, 224, 3)
meta = json.loads(Path(sys.argv[2]).read_text())
y, names = np.array(meta["y"]), [n.replace("_", " ").lower() for n in meta["names"]]
idx = np.concatenate([np.where(y == c)[0][:10] for c in range(len(names))])
mean, std = np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711])
e = unit(np.concatenate([s.run(["image_embeds"], {"pixel_values": ((x[i] / 255 - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0] for i in idx]))
y = y[idx]
target = np.array([en.index(ALIAS.get(n, n)) if ALIAS.get(n, n) in en else -1 for n in names])[y]
c = e @ v.T
order = np.argsort(-c, 1)
p = 1 / np.exp(100 * (c - c.max(1, keepdims=True))).sum(1)
z = (c.max(1) - c.mean(1)) / c.std(1)
sure, known = (p >= sure_p) & (z >= sure_z), target >= 0
ok = order[:, 0] == target
r = {"model": "TinyCLIP ViT-40M/32 image side, model.bin", "words": len(en), "photos_covered": int(known.sum()),
     "classes_covered": len(set(y[known])), "top1": ok[known].mean(), "top3": (order[:, :3] == target[:, None]).any(1)[known].mean(),
     "sure_p": sure_p, "sure_z": sure_z, "covered_one_answer_right": (sure & ok)[known].mean(), "covered_one_answer_wrong": (sure & ~ok)[known].mean(),
     "covered_three_candidates": (~sure)[known].mean(), "photos_not_covered": int((~known).sum()), "not_covered_one_answer": sure[~known].mean()}
r = {k: round(float(q), 4) if isinstance(q, np.floating) else q for k, q in r.items()}
Path(sys.argv[3]).write_text(json.dumps(r, indent=1) + "\n")
print(json.dumps(r))
