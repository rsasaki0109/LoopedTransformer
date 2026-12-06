"""Toy full-duplex dialogue task (no audio): two synchronous token channels.

Each frame t carries one token per channel (think: one 80 ms codec frame per speaker):

* user channel   a_t in {SIL, w_1..w_W}                (scripted, does not react)
* system channel b_t in {SIL, w_1..w_W, BC}            (what the model must produce)

The model reads, at frame t, the pair ``(a_t, b_{t-1})`` encoded as one token
``a_t * NB + b_{t-1}`` (it hears the user *now* and its own previous output) and predicts
``b_t``. Training uses teacher forcing; :mod:`looped_transformer.duplex.evaluate` runs the
model free-running with a KV cache, feeding back its own outputs.

The ideal system policy is a deterministic, causal function of the user channel:

1. **End of turn** = 2 consecutive silent user frames after a word. A single silent frame
   inside an utterance is a pause, not a turn end.
2. **Response**: starting at the 2nd silent frame, speak the user's utterance *reversed*,
   one word per frame (requires remembering the whole utterance).
3. **Barge-in**: if the user speaks while the system is responding, the system is silent
   from that same frame on and drops the rest of its response (the new utterance gets
   its own response later).
4. **Backchannel**: at the frame of the user's 4th word of an utterance, output BC
   (speaking while listening); otherwise silent while the user talks.
5. Exactly one response per user turn.

Difficulty ``n`` = maximum utterance length (1..n words); the session has ``4n + 16``
frames, so larger ``n`` also means longer sessions (length generalisation).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..data.algorithmic import IGNORE, Batch, Task

SIL = 0
N_WORDS = 8
BC = N_WORDS + 1
NA = N_WORDS + 1  # user symbols: SIL + words
NB = N_WORDS + 2  # system symbols: SIL + words + BC
BC_AT = 4  # backchannel at the user's 4th word


@dataclass
class Session:
    a: list[int]
    b: list[int]
    # (onset_frame, n_words, interrupted) for every response the ideal policy starts
    responses: list[tuple[int, int, bool]] = field(default_factory=list)
    barge_ins: list[int] = field(default_factory=list)  # frames where the system must stop
    turn_ends: list[int] = field(default_factory=list)  # 2nd silent frame (= response onset)


def session_len(n: int) -> int:
    return 4 * n + 16


def ideal_policy(a: list[int]) -> Session:
    """System channel implied by the rules above (causal in ``a``)."""
    b = [SIL] * len(a)
    s = Session(a=list(a), b=b)
    words: list[int] = []  # current user utterance
    silent = 0
    pending: list[int] = []  # remaining response words
    responding = False
    for t, x in enumerate(a):
        if x != SIL:
            if responding:  # barge-in
                s.barge_ins.append(t)
                s.responses[-1] = (s.responses[-1][0], s.responses[-1][1], True)
                responding, pending = False, []
            words.append(x)
            silent = 0
            b[t] = BC if len(words) == BC_AT else SIL
            continue
        silent += 1
        if words and silent == 2:  # end of turn -> start the response this frame
            pending = list(reversed(words))
            words = []
            responding = True
            s.turn_ends.append(t)
            s.responses.append((t, len(pending), False))
        if responding:
            b[t] = pending.pop(0)
            if not pending:
                responding = False
    return s


def generate_session(n: int, g: torch.Generator, p_pause: float = 0.2, p_barge: float = 0.3) -> Session:
    T = session_len(n)

    def r(lo: int, hi: int) -> int:  # inclusive
        return int(torch.randint(lo, hi + 1, (1,), generator=g))

    def u() -> float:
        return float(torch.rand(1, generator=g))

    a: list[int] = [SIL] * r(0, 3)
    while len(a) < T:
        L = r(1, n)
        for i in range(L):
            a.append(r(1, N_WORDS))
            if i < L - 1 and u() < p_pause:
                a.append(SIL)  # single-frame pause inside the utterance
        # end of turn (2 silent frames); the response (L frames) starts at the 2nd one
        a += [SIL, SIL]
        if L > 1 and u() < p_barge:
            a += [SIL] * (r(1, L - 1) - 1)  # user cuts in after 1..L-1 response words
        else:
            a += [SIL] * (L - 1 + r(1, 4))  # let the response finish, then a gap
    return ideal_policy(a[:T])


def encode(a: torch.Tensor, b_prev: torch.Tensor) -> torch.Tensor:
    return a * NB + b_prev


class DuplexTask(Task):
    name = "duplex"
    description = "toy full-duplex dialogue: turn-taking, reversed response, barge-in, backchannel"

    @property
    def vocab_size(self) -> int:
        return NA * NB

    def sessions(self, batch_size: int, n: int, g: torch.Generator) -> list[Session]:
        return [generate_session(n, g) for _ in range(batch_size)]

    def batch_from_sessions(self, ss: list[Session]) -> Batch:
        a = torch.tensor([s.a for s in ss])
        b = torch.tensor([s.b for s in ss])
        b_prev = torch.cat([torch.full((len(ss), 1), SIL), b[:, :-1]], 1)
        return Batch(encode(a, b_prev), b.clone())

    def generate(self, batch_size: int, n: int, g: torch.Generator) -> Batch:
        return self.batch_from_sessions(self.sessions(batch_size, n, g))

    def seq_len(self, n: int) -> int:
        return session_len(n)


assert IGNORE != SIL
