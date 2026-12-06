import pytest
import torch

from looped_transformer.duplex.rvq import RVQData, RVQSpec
from looped_transformer.models.depth_decoder import DEPTHS, FrameLM


def _m(depth):
    torch.manual_seed(0)
    return FrameLM(levels=4, codes=16, d_model=32, n_heads=4, temporal_layers=1, depth=depth,
                   depth_layers=2, depth_loops=3).eval()


@pytest.mark.parametrize("depth", DEPTHS)
def test_greedy_generation_matches_teacher_forced_argmax(depth):
    m = _m(depth)
    z = torch.randn(5, 32)
    codes = m.sample_frame(z, temperature=0)
    with torch.no_grad():
        logits = m.depth_logits(z, codes)
    assert torch.equal(logits.argmax(-1), codes)


@pytest.mark.parametrize("depth", DEPTHS)
def test_level_and_time_causality(depth):
    m = _m(depth)
    codes = torch.randint(0, 16, (2, 6, 4))
    with torch.no_grad():
        a = m(codes)
        c2 = codes.clone()
        c2[:, 3, 2] = (c2[:, 3, 2] + 1) % 16  # change level 2 of frame 3
        b = m(c2)
    torch.testing.assert_close(a[:, :3], b[:, :3])  # earlier frames unaffected
    torch.testing.assert_close(a[:, 3, :3], b[:, 3, :3])  # levels <= 2 of frame 3 unaffected


def test_param_counts_shared_vs_distinct():
    std, loop, rec = _m("std"), _m("loop"), _m("recur")
    assert loop.num_params("depth") == rec.num_params("depth") < std.num_params("depth")


def test_rvq_roundtrip_and_error_decreases_with_levels():
    d = RVQData(RVQSpec(levels=3, codes=8))
    x, c = d.batch(8, 20, torch.Generator().manual_seed(0))
    assert c.shape == (8, 20, 3) and int(c.max()) < 8
    errs = [((sum(d.codebooks[i][c[..., i]] for i in range(q)) - x) ** 2).mean() for q in (1, 2, 3)]
    assert errs[0] > errs[1] > errs[2]
    torch.testing.assert_close(d.decode(c), sum(d.codebooks[i][c[..., i]] for i in range(3)))


@pytest.mark.parametrize("depth", ["std", "loop"])
def test_cached_depth_generation_matches_uncached(depth):
    m = _m(depth)
    z = torch.randn(5, 32)
    assert torch.equal(m.sample_frame(z, 0.0, cached=True), m.sample_frame(z, 0.0))
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(m.sample_frame(z, 1.0, g1, cached=True), m.sample_frame(z, 1.0, g2))


def test_looped_temporal_is_causal_and_shares_params():
    torch.manual_seed(0)
    m = FrameLM(levels=3, codes=8, d_model=32, n_heads=4, temporal_layers=1, depth="std",
                depth_layers=1, temporal_loops=3).eval()
    one = FrameLM(levels=3, codes=8, d_model=32, n_heads=4, temporal_layers=1, depth="std", depth_layers=1)
    assert m.num_params() == one.num_params()
    codes = torch.randint(0, 8, (2, 6, 3))
    c2 = codes.clone()
    c2[:, 4] = (c2[:, 4] + 1) % 8
    with torch.no_grad():
        a, b = m(codes), m(c2)
    torch.testing.assert_close(a[:, :4], b[:, :4])  # earlier frames unaffected
    torch.testing.assert_close(a[:, 4, 0], b[:, 4, 0])  # level 0 of frame 4 sees only the past
    assert not torch.allclose(a[:, 5], b[:, 5])
