#!/usr/bin/env python
"""Offline: LibriSpeech (FLAC, 16 kHz) -> Mimi codec tokens (12.5 Hz, Q codebooks of 2048).

    python scripts/tokenize_librispeech.py --libri <dir containing LibriSpeech/dev-clean> \
        --mimi <dir with kyutai/mimi files> --out <tokens.pt> [--q 8]

Data: LibriSpeech (Panayotov et al. 2015, CC BY 4.0, openslr.org/12).
Codec: kyutai/mimi (Defossez et al. 2024, weights CC BY 4.0).
Output: {"codes": {utt_id: int16 [T, Q]}, "speaker": {utt_id: int}, "meta": {...}}.
Neither audio nor tokens are committed to this repository.
"""
import argparse
import time
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import MimiModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri", required=True)
    ap.add_argument("--subset", default="dev-clean")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="i/n: encode every n-th file starting at i")
    ap.add_argument("--merge", nargs="*", help="merge shard outputs into --out and exit")
    args = ap.parse_args()
    if args.merge:
        parts = [torch.load(f) for f in args.merge]
        meta = dict(parts[0]["meta"])
        meta.update(hours=sum(p["meta"]["hours"] for p in parts),
                    utterances=sum(p["meta"]["utterances"] for p in parts),
                    encode_wall_s=max(p["meta"]["encode_wall_s"] for p in parts),
                    threads=sum(p["meta"]["threads"] for p in parts), shards=len(parts))
        torch.save({"codes": {k: v for p in parts for k, v in p["codes"].items()},
                    "speaker": {k: v for p in parts for k, v in p["speaker"].items()}, "meta": meta}, args.out)
        print(meta)
        return
    torch.set_num_threads(args.threads)
    model = MimiModel.from_pretrained(args.mimi).eval()
    i0, n = map(int, args.shard.split("/"))
    files = sorted((Path(args.libri) / "LibriSpeech" / args.subset).rglob("*.flac"))[i0::n]
    codes, spk, secs, t0 = {}, {}, 0.0, time.time()
    for i, f in enumerate(files):
        wav, sr = sf.read(f, dtype="float32")
        assert sr == 16000
        wav = resample_poly(wav, 3, 2).astype("float32")  # 16 kHz -> 24 kHz
        secs += len(wav) / 24000
        with torch.no_grad():
            c = model.encode(torch.from_numpy(wav)[None, None], num_quantizers=args.q).audio_codes
        codes[f.stem] = c[0].T.to(torch.int16).contiguous()  # [T, Q]
        spk[f.stem] = int(f.stem.split("-")[0])
        if i % 200 == 0:
            print(f"{i}/{len(files)} audio {secs/3600:.2f} h, wall {time.time()-t0:.0f} s", flush=True)
    meta = {"subset": args.subset, "q": args.q, "codebook_size": model.config.codebook_size,
            "frame_rate": model.config.frame_rate, "hours": secs / 3600, "utterances": len(codes),
            "encode_wall_s": time.time() - t0, "threads": args.threads}
    torch.save({"codes": codes, "speaker": spk, "meta": meta}, args.out)
    print(meta)


if __name__ == "__main__":
    main()
