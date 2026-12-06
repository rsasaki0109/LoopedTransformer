"""Procedurally generated algorithmic-reasoning tasks.

Every task uses the same *output-slot* format suited to bidirectional encoders::

    [ problem tokens ... ] SEP [ OUT OUT ... OUT ]
                                 ^ targets are predicted in parallel at OUT slots

``targets`` is ``-100`` (ignored) everywhere except at OUT slots. All samples in a
batch share the same difficulty ``n`` so no padding is needed. ``n`` is the knob for
out-of-distribution generalisation (longer sequences / more hops / more pairs).

Token layout (shared by all tasks): 0=PAD 1=SEP 2=OUT 3=AUX (PLUS / HOP), symbols from 4.

Position ids (``positions`` mode):

* ``absolute`` - 0..L-1 (``Batch.positions`` is None; the model uses its default)
* ``segment``  - restart at 0 for every operand / the output block, so that digit i of
  each operand and output slot i share index i. This is the "Abacus" idea of
  McLeish et al. (2024) and makes element-wise alignment length-independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

PAD, SEP, OUT, AUX = 0, 1, 2, 3
OFFSET = 4
IGNORE = -100


@dataclass
class Batch:
    inputs: torch.Tensor  # [B, L] long
    targets: torch.Tensor  # [B, L] long, IGNORE where no target
    positions: torch.Tensor | None = None  # [B, L] long, segment-relative ids (optional)

    @property
    def output_mask(self) -> torch.Tensor:
        return self.targets != IGNORE


class Task:
    name = "task"
    n_symbols = 10
    description = ""

    def __init__(self, positions: str = "absolute") -> None:
        if positions not in {"absolute", "segment"}:
            raise ValueError(f"positions={positions!r}")
        self.positions = positions

    @property
    def vocab_size(self) -> int:
        return OFFSET + self.n_symbols

    def generate(self, batch_size: int, n: int, g: torch.Generator) -> Batch:
        raise NotImplementedError

    def seq_len(self, n: int) -> int:
        b = self.generate(1, n, torch.Generator().manual_seed(0))
        return b.inputs.shape[1]

    # helpers -----------------------------------------------------------------------
    def _assemble(self, segments: list[torch.Tensor], answer: torch.Tensor) -> Batch:
        """``segments``: problem pieces (separators already at their ends). SEP is
        appended to the last piece, then ``len(answer)`` OUT slots follow."""
        b, n_out = answer.shape
        sep = torch.full((b, 1), SEP, dtype=torch.long)
        segments = [*segments[:-1], torch.cat([segments[-1], sep], 1)]
        slots = torch.full((b, n_out), OUT, dtype=torch.long)
        inputs = torch.cat([*segments, slots], dim=1)
        targets = torch.full_like(inputs, IGNORE)
        targets[:, -n_out:] = answer
        positions = None
        if self.positions == "segment":
            positions = torch.cat(
                [torch.arange(s.shape[1]) for s in [*segments, slots]]
            ).expand(b, -1).contiguous()
        return Batch(inputs, targets, positions)


class CopyTask(Task):
    name = "copy"
    n_symbols = 8
    description = "output = input sequence of length n"

    def generate(self, batch_size, n, g):
        x = torch.randint(0, self.n_symbols, (batch_size, n), generator=g) + OFFSET
        return self._assemble([x], x.clone())


class ReverseTask(Task):
    name = "reverse"
    n_symbols = 8
    description = "output = input sequence reversed"

    def generate(self, batch_size, n, g):
        x = torch.randint(0, self.n_symbols, (batch_size, n), generator=g) + OFFSET
        return self._assemble([x], x.flip(1))


class ParityTask(Task):
    name = "parity"
    n_symbols = 2
    description = "output = XOR of n bits"

    def generate(self, batch_size, n, g):
        x = torch.randint(0, 2, (batch_size, n), generator=g)
        y = x.sum(1, keepdim=True) % 2
        return self._assemble([x + OFFSET], y + OFFSET)


class AdditionTask(Task):
    """n-digit + n-digit addition, digits least-significant first, n+1 output digits."""

    name = "addition"
    n_symbols = 10
    description = "a + b with n digits each (LSB first)"

    def generate(self, batch_size, n, g):
        a = torch.randint(0, 10, (batch_size, n), generator=g)
        b = torch.randint(0, 10, (batch_size, n), generator=g)
        out = torch.zeros(batch_size, n + 1, dtype=torch.long)
        carry = torch.zeros(batch_size, dtype=torch.long)
        for i in range(n):
            s = a[:, i] + b[:, i] + carry
            out[:, i] = s % 10
            carry = s // 10
        out[:, n] = carry
        plus = torch.full((batch_size, 1), AUX, dtype=torch.long)
        return self._assemble([torch.cat([a + OFFSET, plus], 1), b + OFFSET], out + OFFSET)


class PointerChasingTask(Task):
    """A random function f over m nodes is listed as f(0..m-1); start node s; k HOP tokens.

    Output f^k(s). Difficulty n = k (number of hops), table size m fixed.
    """

    name = "pointer_chasing"
    n_symbols = 16
    description = "follow k pointers in a random function table of size 16"

    def generate(self, batch_size, n, g):
        m = self.n_symbols
        f = torch.randint(0, m, (batch_size, m), generator=g)
        s = torch.randint(0, m, (batch_size,), generator=g)
        cur = s.clone()
        rows = torch.arange(batch_size)
        for _ in range(n):
            cur = f[rows, cur]
        hops = torch.full((batch_size, n), AUX, dtype=torch.long)
        sep = torch.full((batch_size, 1), SEP, dtype=torch.long)
        segs = [torch.cat([f + OFFSET, sep], 1), torch.cat([(s + OFFSET)[:, None], hops], 1)]
        return self._assemble(segs, (cur + OFFSET)[:, None])


class AssociativeRecallTask(Task):
    """n distinct keys each paired with a value; then a query key; output its value."""

    name = "associative_recall"
    n_keys = 32
    n_values = 10
    n_symbols = n_keys + n_values
    description = "key-value lookup with n pairs (32 key symbols, 10 values)"

    def generate(self, batch_size, n, g):
        if n > self.n_keys:
            raise ValueError(f"n={n} > number of key symbols {self.n_keys}")
        keys = torch.argsort(torch.rand(batch_size, self.n_keys, generator=g), dim=1)[:, :n]
        vals = torch.randint(0, self.n_values, (batch_size, n), generator=g)
        q_pos = torch.randint(0, n, (batch_size,), generator=g)
        rows = torch.arange(batch_size)
        q = keys[rows, q_pos]
        ans = vals[rows, q_pos]
        pairs = torch.stack([keys + OFFSET, vals + OFFSET + self.n_keys], dim=2).reshape(
            batch_size, 2 * n
        )
        segs = [torch.cat([pairs, torch.full((batch_size, 1), SEP)], 1), (q + OFFSET)[:, None]]
        return self._assemble(segs, (ans + OFFSET + self.n_keys)[:, None])


class GraphReachabilityTask(Task):
    """Random directed graph with n nodes and n edges given as (u v) pairs; query (s t).

    Output YES/NO for whether t is reachable from s. Classes are balanced by rejection.
    """

    name = "graph_reachability"
    max_nodes = 32
    n_symbols = max_nodes + 2  # node ids + YES + NO
    description = "directed reachability, n nodes / n edges, balanced labels"

    def generate(self, batch_size, n, g):
        if n > self.max_nodes:
            raise ValueError(f"n={n} > max_nodes {self.max_nodes}")
        yes, no = self.max_nodes, self.max_nodes + 1
        rows_p, ans = [], []
        want_yes = torch.rand(batch_size, generator=g) < 0.5
        i = 0
        while i < batch_size:
            perm = torch.randperm(self.max_nodes, generator=g)[:n]  # random node labels
            u = torch.randint(0, n, (n,), generator=g)
            v = torch.randint(0, n, (n,), generator=g)
            s, t = torch.randint(0, n, (2,), generator=g).tolist()
            if s == t:
                continue
            adj: list[list[int]] = [[] for _ in range(n)]
            for a, b in zip(u.tolist(), v.tolist()):
                adj[a].append(b)
            seen, stack = {s}, [s]
            while stack:
                for nb in adj[stack.pop()]:
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            reach = t in seen
            if reach != bool(want_yes[i]):
                continue
            edges = torch.stack([perm[u], perm[v]], 1).reshape(-1)
            q = torch.tensor([int(perm[s]), int(perm[t])])
            rows_p.append(torch.cat([edges, torch.tensor([SEP - OFFSET]), q]))
            ans.append(yes if reach else no)
            i += 1
        problem = torch.stack(rows_p) + OFFSET
        answer = torch.tensor(ans)[:, None] + OFFSET
        return self._assemble([problem[:, : 2 * n + 1], problem[:, 2 * n + 1 :]], answer)


TASKS: dict[str, type[Task]] = {
    t.name: t
    for t in (
        CopyTask,
        ReverseTask,
        ParityTask,
        AdditionTask,
        PointerChasingTask,
        AssociativeRecallTask,
        GraphReachabilityTask,
    )
}


def get_task(name: str, positions: str = "absolute") -> Task:
    if name == "duplex" and name not in TASKS:
        from ..duplex.task import DuplexTask  # lazy: avoids a circular import

        TASKS[name] = DuplexTask
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name](positions)
