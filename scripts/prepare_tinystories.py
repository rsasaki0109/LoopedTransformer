#!/usr/bin/env python
"""Phase 9 data: TinyStories (V2, GPT-4 stories) -> byte-level BPE -> uint16 token files.

    python scripts/prepare_tinystories.py --out <dir> [--train_mb 300] [--vocab 4096]

* Downloads the first ``--train_mb`` MB of ``TinyStoriesV2-GPT4-train.txt`` (HTTP range
  request; the cut-off story at the end is dropped) and the whole
  ``TinyStoriesV2-GPT4-valid.txt`` from the Hugging Face hub (dataset
  ``roneneldan/TinyStories``, CDLA-Sharing-1.0). The text is not committed.
* Trains a byte-level BPE (``tokenizers``) with ``--vocab`` entries on the first
  ``--bpe_mb`` MB of the train text; ``<|endoftext|>`` is a special token (id 0).
* Writes ``train.bin`` / ``valid.bin`` (uint16, stories joined by ``<|endoftext|>``),
  ``tokenizer.json`` and ``meta.json`` (sizes, token counts, SHA-256 of every file).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{}.txt"
EOT = "<|endoftext|>"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(split: str, dst: Path, max_bytes: int | None) -> None:
    if dst.exists():
        return
    cmd = ["curl", "-sSfL", "--retry", "5", "-o", str(dst)]
    if max_bytes:
        cmd += ["-r", f"0-{max_bytes - 1}"]
    subprocess.run(cmd + [URL.format(split)], check=True)


def stories(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = text.split(EOT)
    if not text.rstrip().endswith(EOT):
        parts = parts[:-1]  # cut-off story at the end of a range download
    return [s.strip() for s in parts if s.strip()]


def encode(tok: Tokenizer, docs: list[str], eot: int) -> np.ndarray:
    out = []
    for i in range(0, len(docs), 10000):
        for enc in tok.encode_batch(docs[i : i + 10000]):
            out.extend(enc.ids)
            out.append(eot)
    return np.asarray(out, dtype=np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_mb", type=int, default=300)
    ap.add_argument("--bpe_mb", type=int, default=50)
    ap.add_argument("--vocab", type=int, default=4096)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fetch("train", out / "train.txt", args.train_mb << 20)
    fetch("valid", out / "valid.txt", None)
    tr, va = stories(out / "train.txt"), stories(out / "valid.txt")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    budget, sub = args.bpe_mb << 20, []
    for s in tr:
        sub.append(s)
        budget -= len(s)
        if budget <= 0:
            break
    tok.train_from_iterator(sub, trainer)
    tok.save(str(out / "tokenizer.json"))
    eot = tok.token_to_id(EOT)
    assert eot == 0

    meta = {"source": URL.format("{train,valid}"), "train_mb": args.train_mb, "bpe_mb": args.bpe_mb,
            "vocab": tok.get_vocab_size(), "eot_id": eot}
    for name, docs in (("train", tr), ("valid", va)):
        ids = encode(tok, docs, eot)
        ids.tofile(out / f"{name}.bin")
        meta[name] = {"stories": len(docs), "tokens": int(len(ids)),
                      "chars_per_token": sum(map(len, docs)) / max(1, len(ids) - len(docs))}
    for f in ("train.txt", "valid.txt", "tokenizer.json", "train.bin", "valid.bin"):
        meta[f"sha256_{f}"] = sha(out / f)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
