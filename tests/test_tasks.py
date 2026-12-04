import pytest
import torch

from looped_transformer.data import IGNORE, TASKS, get_task
from looped_transformer.data.algorithmic import OFFSET


@pytest.mark.parametrize("name", sorted(TASKS))
@pytest.mark.parametrize("n", [1, 3, 8])
def test_shapes_and_vocab(name, n):
    t = get_task(name)
    if name == "graph_reachability" and n < 2:
        n = 2
    b = t.generate(16, n, torch.Generator().manual_seed(0))
    assert b.inputs.shape == b.targets.shape
    assert b.inputs.max() < t.vocab_size and b.inputs.min() >= 0
    tg = b.targets[b.targets != IGNORE]
    assert tg.numel() > 0 and tg.max() < t.vocab_size and tg.min() >= OFFSET


def test_deterministic():
    t = get_task("addition")
    a = t.generate(8, 5, torch.Generator().manual_seed(3))
    b = t.generate(8, 5, torch.Generator().manual_seed(3))
    assert torch.equal(a.inputs, b.inputs)


def _digits(x):
    return int("".join(str(int(d)) for d in reversed(x.tolist())))


def test_addition_correct():
    t = get_task("addition")
    n = 6
    b = t.generate(32, n, torch.Generator().manual_seed(1))
    for i in range(32):
        a = _digits(b.inputs[i, :n] - OFFSET)
        c = _digits(b.inputs[i, n + 1 : 2 * n + 1] - OFFSET)
        s = _digits(b.targets[i, -(n + 1):] - OFFSET)
        assert a + c == s


def test_parity_and_reverse_and_pointer():
    g = torch.Generator().manual_seed(2)
    b = get_task("parity").generate(32, 9, g)
    assert torch.equal((b.inputs[:, :9] - OFFSET).sum(1) % 2, b.targets[:, -1] - OFFSET)
    b = get_task("reverse").generate(4, 5, g)
    assert torch.equal(b.inputs[:, :5].flip(1), b.targets[:, -5:])
    t = get_task("pointer_chasing")
    b = t.generate(16, 3, g)
    m = t.n_symbols
    for i in range(16):
        f = (b.inputs[i, :m] - OFFSET).tolist()
        cur = int(b.inputs[i, m + 1]) - OFFSET
        for _ in range(3):
            cur = f[cur]
        assert cur == int(b.targets[i, -1]) - OFFSET


def test_reachability_balanced():
    t = get_task("graph_reachability")
    b = t.generate(400, 8, torch.Generator().manual_seed(0))
    yes = (b.targets[:, -1] == t.max_nodes + OFFSET).float().mean()
    assert 0.4 < yes < 0.6


def test_segment_positions_align_digits():
    t = get_task("addition", positions="segment")
    n = 5
    b = t.generate(2, n, torch.Generator().manual_seed(0))
    pos = b.positions[0].tolist()
    # a_0..a_4 PLUS | b_0..b_4 SEP | out_0..out_5
    assert pos == list(range(n + 1)) + list(range(n + 1)) + list(range(n + 1))
    assert get_task("addition").generate(2, n, torch.Generator()).positions is None
