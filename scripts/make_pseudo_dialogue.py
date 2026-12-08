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

``--style pause_cue / pause_nocue`` (turn-taking cue experiment):
- A turn is the last 2-7 s of one utterance, so it always ends sentence-finally. It starts at
  the quietest 20 ms in the first second of that span.
- With probability 0.5 a turn has one mid-turn pause of 0.3-1.0 s. Gaps between turns are
  also 0.3-1.0 s, so pause length does not say whether the turn has ended.
- ``pause_cue``: the pause is inside the utterance, at the quietest 20 ms within +-0.5 s of a
  random point at 30-70 %. The speech before it ends mid-utterance, unlike a turn end.
- ``pause_nocue``: the two parts are the ends of two different utterances. The speech
  before the pause ends sentence-finally, like a turn end.
- The same seed gives the same speakers and the same turn, pause and gap structure for
  both styles.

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


def _trim(wav: np.ndarray) -> np.ndarray:
    db = frame_db(wav)
    speech = np.where(db > db.max() - 35)[0]
    return wav[max(speech[0] - 2, 0) * WIN : min(speech[-1] + 3, len(db)) * WIN]


def _fade(wav: np.ndarray) -> np.ndarray:
    fade = min(160, len(wav) // 2)  # 10 ms fades
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    wav = wav.copy()
    wav[:fade] *= ramp
    wav[len(wav) - fade :] *= ramp[::-1]
    return wav


def _suffix(wav: np.ndarray, length_s: float) -> np.ndarray:
    """Keep the natural (sentence-final) end; start at the quietest 20 ms in the first
    second of the last ``length_s`` seconds."""
    lim = int(length_s * SR)
    if len(wav) <= lim:
        return wav
    lo = len(wav) - lim
    db = frame_db(wav[lo : lo + SR])
    return wav[lo + int(np.argmin(db)) * WIN :]


def _split_mid(wav: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Split at the quietest 20 ms within +-0.5 s of fraction r: a mid-utterance pause point."""
    c = int(r * len(wav))
    lo, hi = max(c - SR // 2, WIN), min(c + SR // 2, len(wav) - WIN)
    db = frame_db(wav[lo:hi])
    cut = lo + int(np.argmin(db)) * WIN
    return wav[:cut], wav[cut:]


def _load(files: list[Path], rng: np.random.Generator) -> np.ndarray:
    wav, sr = sf.read(files[int(rng.integers(len(files)))], dtype="float32")
    assert sr == SR
    return _trim(wav)


def _turn(files: list[Path], style: str, rng: np.random.Generator) -> list[np.ndarray]:
    """One turn as 1 or 2 speech parts (a mid-turn pause goes between them)."""
    if style == "alternate":  # first version (7D): one part, cut at <= 1.5-6 s
        return [make_turn(_load(files, rng), float(rng.uniform(1.5, 6.0)))]
    length = float(rng.uniform(2.0, 7.0))
    two = bool(rng.random() < 0.5) and length >= 2.5
    r = float(rng.uniform(0.3, 0.7))
    w = _suffix(_load(files, rng), length)
    if not two:
        return [_fade(w)]
    if style == "pause_cue":  # pause inside the utterance: the first part ends mid-sentence
        parts = _split_mid(w, r)
    else:  # pause_nocue: two utterance ends, both parts end sentence-finally
        parts = (_suffix(w, r * length), _suffix(_load(files, rng), (1 - r) * length))
    return [_fade(x) for x in parts if len(x) >= 2 * WIN]


def dialogue(files: dict[int, list[Path]], spk_pool: list[int], frames: int, rng: np.random.Generator,
             style: str = "alternate"):
    """Returns audio [2, n], and per frame and channel: active (speech), onset (first frame of
    a turn), resume (first frame after a mid-turn pause), pause (inside a mid-turn pause)."""
    n = frames * HOP
    audio = np.zeros((2, n), np.float32)
    active = np.zeros((2, n), bool)
    pause = np.zeros((2, n), bool)
    onsets: list[tuple[int, int, bool]] = []  # (channel, sample, is_turn_start)
    spk = rng.choice(spk_pool, 2, replace=False)
    who = int(rng.integers(2))
    pos = int(rng.uniform(0, 1.0) * SR)
    gap = (0.2, 1.0) if style == "alternate" else (0.3, 1.0)
    while pos < n:
        parts = _turn(files[spk[who]], style, rng)
        for k, t in enumerate(parts):
            if k > 0:
                p = int(rng.uniform(*gap) * SR)
                pause[who, pos : min(pos + p, n)] = True
                pos += p
            if pos >= n:
                break
            end = min(pos + len(t), n)
            audio[who, pos:end] = t[: end - pos]
            active[who, pos:end] = True
            onsets.append((who, pos, k == 0))
            pos = end
        pos += int(rng.uniform(*gap) * SR)
        who = 1 - who
    audio += 1e-3 * rng.standard_normal(audio.shape).astype(np.float32)
    act_f = active.reshape(2, frames, HOP).mean(2) > 0.5
    pause_f = (pause.reshape(2, frames, HOP).mean(2) > 0.5) & ~act_f
    on_f = np.zeros((2, frames), bool)
    res_f = np.zeros((2, frames), bool)
    for w, p, first in onsets:
        rest = act_f[w, p // HOP :]
        if rest.any():
            f = int(np.argmax(rest)) + p // HOP
            (on_f if first else res_f)[w, f] = True
    return audio, act_f.T, on_f.T, [int(s) for s in spk], res_f.T, pause_f.T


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
    ap.add_argument("--style", default="alternate", choices=["alternate", "pause_cue", "pause_nocue"],
                    help="alternate: 7D first version; pause_cue / pause_nocue: turns with mid-turn "
                         "pauses that do / do not differ prosodically from turn ends")
    args = ap.parse_args()
    if args.merge:
        parts = [torch.load(f) for f in args.merge]
        idx = torch.cat([p["index"] for p in parts]).argsort()
        out = {k: torch.cat([p[k] for p in parts])[idx] for k in ("codes", "active", "onset", "speakers", "index", "resume", "pause")
               if k in parts[0]}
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
    codes, act, on, spks, index, res, pau = [], [], [], [], [], [], []
    t0 = time.time()
    mine = list(range(args.n))[i0::ns]
    for j, i in enumerate(mine):
        rng = np.random.default_rng([args.seed, i])
        audio, a, o, s, rs, pa = dialogue(files, pool, args.frames, rng, args.style)
        x = torch.from_numpy(resample_poly(audio, 3, 2, axis=1).astype(np.float32))[:, None]
        with torch.no_grad():
            c = model.encode(x, num_quantizers=args.q).audio_codes  # [2, Q, T']
        c = c[:, :, : args.frames]
        assert c.shape[2] == args.frames, c.shape
        codes.append(c.permute(2, 0, 1).to(torch.int16))  # [T, 2, Q]
        act.append(torch.from_numpy(a))
        on.append(torch.from_numpy(o))
        spks.append(torch.tensor(s))
        res.append(torch.from_numpy(rs))
        pau.append(torch.from_numpy(pa))
        index.append(i)
        if j % 50 == 0:
            print(f"{j}/{len(mine)} wall {time.time()-t0:.0f} s", flush=True)
    meta = {"subset": args.subset, "speakers": args.speakers, "q": args.q, "frames": args.frames,
            "frame_rate": 12.5, "seed": args.seed, "hours": len(mine) * args.frames / 12.5 / 3600,
            "encode_wall_s": time.time() - t0, "speaker_pool": len(pool),
            "style": args.style, "noise": 1e-3,
            **({"turn_s": [1.5, 6.0], "gap_s": [0.2, 1.0]} if args.style == "alternate"
               else {"turn_s": [2.0, 7.0], "gap_s": [0.3, 1.0], "pause_s": [0.3, 1.0], "p_pause": 0.5})}
    torch.save({"codes": torch.stack(codes), "active": torch.stack(act), "onset": torch.stack(on),
                "speakers": torch.stack(spks), "index": torch.tensor(index), "meta": meta,
                "resume": torch.stack(res), "pause": torch.stack(pau)}, args.out)
    print(meta)


if __name__ == "__main__":
    main()
