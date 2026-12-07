#!/usr/bin/env python
"""Offline: pseudo two-speaker dialogues from LibriSpeech, mixed as audio and encoded with Mimi.

    python scripts/make_pseudo_dialogue.py --libri <dir containing LibriSpeech/...> \
        --subset train-clean-100 --mimi <kyutai/mimi dir> --n 2000 --out <file.pt> [--shard i/n]
    python scripts/make_pseudo_dialogue.py --subset dev-clean --speakers even ...   # val
    python scripts/make_pseudo_dialogue.py --merge a.pt b.pt ... --out all.pt

Each dialogue has two speakers on two channels and is ``frames`` Mimi frames long (12.5 Hz).
- Turns alternate between the speakers; who starts is random.
- A turn is one utterance of that speaker. Its leading and trailing silence is trimmed by
  energy. If it is longer than a random length of 1.5-6 s, it is cut at the quietest 20 ms
  within the last second before that length.
- The gap between turns is uniform 0.2-1.0 s. There is no overlap and there are no
  backchannels.
- Gaussian noise at 1e-3 (about -60 dBFS) is added to both channels, so that silence is
  not digital zeros.
- Each channel is resampled to 24 kHz and encoded separately with Mimi (Q codebooks).

This is *not* real conversation: turn timing is random and the content of the two speakers
is unrelated. Only "who speaks when" is a dialogue property.

Output: {"codes": int16 [N, T, 2, Q], "active": bool [N, T, 2] (frame inside a turn),
         "onset": bool [N, T, 2] (first frame of a turn), "speakers": [N, 2], "meta": {...}}.
Data: LibriSpeech (CC BY 4.0). Codec: kyutai/mimi (CC BY 4.0). Not committed.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 16000
HOP = 1280  # one Mimi frame (1920 samples at 24 kHz) in 16 kHz samples
WIN = 320  # 20 ms


def frame_db(wav: np.ndarray) -> np.ndarray:
    n = len(wav) // WIN
    e = (wav[: n * WIN].reshape(n, WIN) ** 2).mean(1) + 1e-10
    return 10 * np.log10(e)


def make_turn(wav: np.ndarray, max_s: float) -> np.ndarray:
    db = frame_db(wav)
    speech = np.where(db > db.max() - 35)[0]
    a, b = max(speech[0] - 2, 0) * WIN, min(speech[-1] + 3, len(db)) * WIN
    wav = wav[a:b]
    lim = int(max_s * SR)
    if len(wav) > lim:
        db = frame_db(wav[:lim])
        lo = max(len(db) - SR // WIN, 0)  # quietest 20 ms in the last second
        cut = (lo + int(np.argmin(db[lo:]))) * WIN
        wav = wav[: max(cut, WIN)]
    fade = min(160, len(wav) // 2)  # 10 ms fades
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    wav = wav.copy()
    wav[:fade] *= ramp
    wav[len(wav) - fade :] *= ramp[::-1]
    return wav


def dialogue(files: dict[int, list[Path]], spk_pool: list[int], frames: int, rng: np.random.Generator):
    n = frames * HOP
    audio = np.zeros((2, n), np.float32)
    active = np.zeros((2, n), bool)
    onsets: list[tuple[int, int]] = []
    spk = rng.choice(spk_pool, 2, replace=False)
    who = int(rng.integers(2))
    pos = int(rng.uniform(0, 1.0) * SR)
    while pos < n:
        f = files[spk[who]][int(rng.integers(len(files[spk[who]])))]
        wav, sr = sf.read(f, dtype="float32")
        assert sr == SR
        t = make_turn(wav, float(rng.uniform(1.5, 6.0)))
        end = min(pos + len(t), n)
        audio[who, pos:end] = t[: end - pos]
        active[who, pos:end] = True
        onsets.append((who, pos))
        pos = end + int(rng.uniform(0.2, 1.0) * SR)
        who = 1 - who
    audio += 1e-3 * rng.standard_normal(audio.shape).astype(np.float32)
    act_f = active.reshape(2, frames, HOP).mean(2) > 0.5
    on_f = np.zeros((2, frames), bool)
    for w, p in onsets:
        f = int(np.argmax(act_f[w, p // HOP :])) + p // HOP if act_f[w, p // HOP :].any() else None
        if f is not None and f < frames:
            on_f[w, f] = True
    return audio, act_f.T, on_f.T, [int(s) for s in spk]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri")
    ap.add_argument("--subset", default="train-clean-100")
    ap.add_argument("--speakers", default="all", choices=["all", "even", "odd"],
                    help="dev-clean val/test: sorted speakers [::2] (even) or [1::2] (odd)")
    ap.add_argument("--mimi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100, help="number of dialogues (all shards)")
    ap.add_argument("--frames", type=int, default=512)
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", nargs="*")
    args = ap.parse_args()
    if args.merge:
        parts = [torch.load(f) for f in args.merge]
        idx = torch.cat([p["index"] for p in parts]).argsort()
        out = {k: torch.cat([p[k] for p in parts])[idx] for k in ("codes", "active", "onset", "speakers", "index")}
        meta = dict(parts[0]["meta"])
        meta.update(dialogues=len(idx), encode_wall_s=max(p["meta"]["encode_wall_s"] for p in parts),
                    shards=len(parts), hours=sum(p["meta"]["hours"] for p in parts))
        out["meta"] = meta
        torch.save(out, args.out)
        print(meta)
        return
    from scipy.signal import resample_poly
    from transformers import MimiModel

    torch.set_num_threads(args.threads)
    model = MimiModel.from_pretrained(args.mimi).eval()
    files: dict[int, list[Path]] = defaultdict(list)
    for f in sorted((Path(args.libri) / "LibriSpeech" / args.subset).rglob("*.flac")):
        files[int(f.stem.split("-")[0])].append(f)
    pool = sorted(files)
    if args.speakers != "all":
        pool = pool[0::2] if args.speakers == "even" else pool[1::2]
    i0, ns = map(int, args.shard.split("/"))
    codes, act, on, spks, index = [], [], [], [], []
    t0 = time.time()
    mine = list(range(args.n))[i0::ns]
    for j, i in enumerate(mine):
        rng = np.random.default_rng([args.seed, i])
        audio, a, o, s = dialogue(files, pool, args.frames, rng)
        x = torch.from_numpy(resample_poly(audio, 3, 2, axis=1).astype(np.float32))[:, None]
        with torch.no_grad():
            c = model.encode(x, num_quantizers=args.q).audio_codes  # [2, Q, T']
        c = c[:, :, : args.frames]
        assert c.shape[2] == args.frames, c.shape
        codes.append(c.permute(2, 0, 1).to(torch.int16))  # [T, 2, Q]
        act.append(torch.from_numpy(a))
        on.append(torch.from_numpy(o))
        spks.append(torch.tensor(s))
        index.append(i)
        if j % 50 == 0:
            print(f"{j}/{len(mine)} wall {time.time()-t0:.0f} s", flush=True)
    meta = {"subset": args.subset, "speakers": args.speakers, "q": args.q, "frames": args.frames,
            "frame_rate": 12.5, "seed": args.seed, "hours": len(mine) * args.frames / 12.5 / 3600,
            "encode_wall_s": time.time() - t0, "speaker_pool": len(pool),
            "turn_s": [1.5, 6.0], "gap_s": [0.2, 1.0], "noise": 1e-3}
    torch.save({"codes": torch.stack(codes), "active": torch.stack(act), "onset": torch.stack(on),
                "speakers": torch.stack(spks), "index": torch.tensor(index), "meta": meta}, args.out)
    print(meta)


if __name__ == "__main__":
    main()
