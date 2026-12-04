import pytest
import torch

from looped_transformer.halting import adaptive_forward
from looped_transformer.models import LoopedTransformer, ModelConfig, StandardTransformer, build_model
from looped_transformer.utils import analytic_forward_flops, measured_forward_flops


def cfg(**kw):
    base = dict(vocab_size=20, d_model=32, n_heads=4, max_seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("pos", ["rope", "learned", "sinusoidal", "none"])
@pytest.mark.parametrize("causal", [False, True])
def test_forward_shapes(pos, causal):
    for arch in ["standard", "looped"]:
        m = build_model(cfg(arch=arch, pos_encoding=pos, causal=causal))
        x = torch.randint(0, 20, (3, 11))
        out = m(x)
        assert out.logits.shape == (3, 11, 20)


def test_params_independent_of_loops():
    a = build_model(cfg(arch="looped", num_loops=2))
    b = build_model(cfg(arch="looped", num_loops=16))
    assert a.num_params() == b.num_params()


def test_looped_vs_standard_param_ratio():
    std = build_model(cfg(arch="standard", n_layers=8))
    loop = build_model(cfg(arch="looped", n_shared=1, num_loops=8, input_injection="add"))
    blk = sum(p.numel() for p in std.blocks[0].parameters())
    assert std.num_params() - loop.num_params() == 7 * blk


def test_flops_scale_with_loops_and_match_analytic():
    x = torch.randint(0, 20, (1, 16))
    c = cfg(arch="looped", num_loops=4)
    m = build_model(c)
    f4 = measured_forward_flops(m, x)
    f8 = measured_forward_flops(m, x, num_loops=8)
    assert f8 > 1.9 * f4 - analytic_forward_flops(c, 16, 0)
    assert abs(f4 - analytic_forward_flops(c, 16)) / f4 < 0.02


@pytest.mark.parametrize("inj", ["none", "add", "concat"])
@pytest.mark.parametrize("loop_emb", ["none", "learned", "sinusoidal"])
@pytest.mark.parametrize("rs", ["none", "fixed", "learned"])
def test_looped_options(inj, loop_emb, rs):
    m = build_model(cfg(arch="looped", input_injection=inj, loop_embedding=loop_emb, residual_scale=rs,
                        n_prelude=1, n_coda=1))
    x = torch.randint(0, 20, (2, 9))
    out = m(x, num_loops=3)
    out.logits.sum().backward()
    assert out.loops_used.tolist() == [3, 3]


def test_extrapolate_loops_beyond_table():
    m = build_model(cfg(arch="looped", loop_embedding="learned", max_loops=4))
    m(torch.randint(0, 20, (1, 5)), num_loops=10)


def _grads(m, x, **kw):
    m.zero_grad()
    m.train()
    m(x, **kw).logits.pow(2).mean().backward()
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def test_checkpointing_matches_full_backprop():
    torch.manual_seed(0)
    m = build_model(cfg(arch="looped", num_loops=4, n_prelude=1))
    x = torch.randint(0, 20, (2, 7))
    g1 = _grads(m, x)
    g2 = _grads(m, x, grad_checkpoint=True)
    assert g1.keys() == g2.keys()
    for k in g1:
        torch.testing.assert_close(g1[k], g2[k], rtol=1e-4, atol=1e-6)


def test_truncated_backprop_changes_grads_but_keeps_forward():
    torch.manual_seed(0)
    m = build_model(cfg(arch="looped", num_loops=6, input_injection="none"))
    x = torch.randint(0, 20, (2, 7))
    m.eval()
    with torch.no_grad():
        a = m(x).logits
    m.train()
    b = m(x, bptt_loops=2).logits
    torch.testing.assert_close(a, b.detach())
    g_full = _grads(m, x)
    g_tr = _grads(m, x, bptt_loops=2)
    assert not torch.allclose(g_full["shared.0.mlp.fc1.weight"], g_tr["shared.0.mlp.fc1.weight"])
    # without injection, the embedding receives no gradient through the truncated part
    assert "tok_emb.weight" not in g_tr or g_tr["tok_emb.weight"].abs().sum() == 0


def test_adaptive_fixed_equals_forward():
    torch.manual_seed(0)
    m = build_model(cfg(arch="looped", num_loops=5, n_coda=1)).eval()
    x = torch.randint(0, 20, (4, 8))
    with torch.no_grad():
        ref = m(x).logits
    out = adaptive_forward(m, x, criterion="fixed", max_loops=5)
    torch.testing.assert_close(ref, out.logits)
    assert out.loops_used.tolist() == [5] * 4


@pytest.mark.parametrize("crit,thr", [("hidden", 10.0), ("confidence", 0.0), ("output", 1e9)])
def test_adaptive_halts_early_with_trivial_threshold(crit, thr):
    m = build_model(cfg(arch="looped", num_loops=8)).eval()
    x = torch.randint(0, 20, (3, 8))
    out = adaptive_forward(m, x, criterion=crit, threshold=thr, max_loops=8)
    expect = 2 if crit == "output" else 1
    assert out.loops_used.tolist() == [expect] * 3


def test_adaptive_per_sample_freeze_matches_individual():
    torch.manual_seed(0)
    m = build_model(cfg(arch="looped", num_loops=8)).eval()
    x = torch.randint(0, 20, (4, 8))
    out = adaptive_forward(m, x, criterion="hidden", threshold=0.05, max_loops=8)
    for i in range(4):
        with torch.no_grad():
            ref = m(x[i : i + 1], num_loops=int(out.loops_used[i])).logits
        torch.testing.assert_close(out.logits[i : i + 1], ref, rtol=1e-4, atol=1e-5)


def test_universal_requires_loop_embedding():
    with pytest.raises(ValueError):
        build_model(cfg(arch="universal"))
    m = build_model(cfg(arch="universal", loop_embedding="sinusoidal", input_injection="none"))
    assert isinstance(m, LoopedTransformer)


def test_standard_type():
    assert isinstance(build_model(cfg(arch="standard")), StandardTransformer)


def test_positions_override_matches_default():
    torch.manual_seed(0)
    for pe in ["rope", "learned"]:
        m = build_model(cfg(arch="looped", pos_encoding=pe)).eval()
        x = torch.randint(0, 20, (2, 9))
        pos = torch.arange(9).expand(2, -1)
        with torch.no_grad():
            torch.testing.assert_close(m(x).logits, m(x, positions=pos).logits)
