#!/usr/bin/env python3
"""Builds model.bin, words.json and words.bin for this page.

Input: onnx/model.onnx and tokenizer.json of onnx-community/TinyCLIP-ViT-40M-32-Text-19M-LAION400M-ONNX (MIT).
Needs: onnx, onnxruntime, tokenizers<1, numpy.   Usage: build.py <model.onnx> <tokenizer.json> <work dir>

The image side is quantised to 8 bits per channel (fast in WebAssembly), then the weights are rounded to multiples of 3,
which costs almost no accuracy but lets gzip shrink the file; the page unpacks it with DecompressionStream.
"""
import gzip, json, re, sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper as nh
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

STEP = 3
TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a photo of the large {}.", "a photo of the small {}.",
             "a close-up photo of a {}.", "a bright photo of a {}.", "itap of a {}.", "a good photo of a {}."]
here = Path(__file__).resolve().parent
src, tok, work = sys.argv[1], Tokenizer.from_file(sys.argv[2]), Path(sys.argv[3])
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)

# image side
onnx.utils.extract_model(src, str(work / "v.onnx"), ["pixel_values"], ["image_embeds"])
quantize_dynamic(work / "v.onnx", work / "v8.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                 per_channel=True, reduce_range=True)
m = onnx.load(work / "v8.onnx")
casts = []
for t in list(m.graph.initializer):
    size = int(np.prod(t.dims))
    if t.data_type == TensorProto.INT8 and len(t.dims) == 2 and size > 10000:
        a = np.clip(np.round(nh.to_array(t).astype(int) / STEP) * STEP, -127, 127).astype(np.int8)
        t.CopyFrom(nh.from_array(a, t.name))
    elif t.data_type == TensorProto.FLOAT and size > 20000:  # patch and position embeddings as 16-bit floats
        name, a = t.name, nh.to_array(t).astype(np.float16)
        m.graph.initializer.remove(t)
        m.graph.initializer.append(nh.from_array(a, name + "_f16"))
        casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT, name=name + "_cast"))
for c in reversed(casts):
    m.graph.node.insert(0, c)
(here.parent / "model.bin").write_bytes(gzip.compress(m.SerializeToString(), 9, mtime=0))

# words: the clip-camera list plus words_extra.txt
words = [(w["ja"], w["en"]) for w in json.loads((here / "../../clip-camera/tools/vocab.json").read_text())]
ja, en = {w[0] for w in words}, {w[1] for w in words}
for line in (here / "words_extra.txt").read_text().splitlines():
    for j, e in re.findall(r"([^\s=]+)=(.*?)(?=\s[^\s=]+=|$)", line.split(" ", 1)[1]):
        if j not in ja and e not in en:
            words.append((j, e)); ja.add(j); en.add(e)
onnx.utils.extract_model(src, str(work / "t.onnx"), ["input_ids", "attention_mask"], ["text_embeds"])
s = ort.InferenceSession(str(work / "t.onnx"))
total = 0
for t in TEMPLATES:
    ids = [tok.encode(t.format(e)).ids for _, e in words]
    x = np.full((len(ids), max(map(len, ids))), 49407, np.int64)
    mask = np.zeros_like(x)
    for i, v in enumerate(ids):
        x[i, :len(v)] = v; mask[i, :len(v)] = 1
    total = total + unit(s.run(["text_embeds"], {"input_ids": x, "attention_mask": mask})[0])
v = unit(total)
np.round(v / np.abs(v).max(1, keepdims=True) * 127).astype(np.int8).tofile(here.parent / "words.bin")
(here.parent / "words.json").write_text(json.dumps(words, ensure_ascii=False, separators=(",", ":")))
print(len(words), "words")
