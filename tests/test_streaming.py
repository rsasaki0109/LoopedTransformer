"""KV-cache incremental inference must reproduce the full causal forward pass."""

import pytest
import torch

from looped_transformer.halting import adaptive_step
from looped_transformer.models import ModelConfig, build_model

BASE = dict(vocab_size=23, d_model=32, n_heads=4, max_seq_len=64, causal=True)

VARIANTS = {
    "std_rope": dict(arch="standard", n_layers=3),
    "std_learned": dict(arch="standard", n_layers=2, pos_encoding="learned"),
    "std_sin": dict(arch="standard", n_layers=2, pos_encoding="sinusoidal"),
    "loop_add": dict(arch="looped", n_shared=1, num_loops=4, input_injection="add"),
    "loop_full": dict(arch="looped", n_prelude=1, n_shared=2, n_coda=1, num_loops=3,
                      input_injection="concat", loop_embedding="sinusoidal", residual_scale="learned"),
    "loop_learned_emb": dict(arch="looped", n_shared=1, num_loops=3, loop_embedding="learned"),
    "universal": dict(arch="universal", n_shared=1, num_loops=3, input_injection="none",
                      loop_embedding="sinusoidal"),
}


def _model(name):
    torch.manual_seed(0)
    return build_model(ModelConfig(**BASE, **VARIANTS[name])).eval()


@pytest.mark.parametrize("name", list(VARIANTS))
def test_token_by_token_equals_full_forward(name):
    m = _model(name)
    idx = torch.randint(0, 23, (3, 12))
    with torch.no_grad():
        full = m(idx).logits
    cache = m.new_cache(3)
    steps = [m.step(idx[:, i : i + 1], cache).logits for i in range(12)]
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-5, rtol=1e-4)
    assert cache.length == 12


@pytest.mark.parametrize("name", ["std_rope", "loop_full"])
def test_chunked_prefill_then_steps(name):
    m = _model(name)
    idx = torch.randint(0, 23, (2, 10))
    with torch.no_grad():
        full = m(idx).logits
    cache = m.new_cache(2)
    a = m.step(idx[:, :6], cache).logits
    b = m.step(idx[:, 6:8], cache).logits
    c = [m.step(idx[:, i : i + 1], cache).logits for i in range(8, 10)]
    torch.testing.assert_close(torch.cat([a, b, *c], 1), full, atol=1e-5, rtol=1e-4)


def test_non_causal_model_refuses_cache():
    m = build_model(ModelConfig(**{**BASE, "causal": False}, arch="standard", n_layers=1))
    with pytest.raises(ValueError):
        m.new_cache(1)


def test_cache_overflow_raises():
    m = _model("std_rope")
    cache = m.new_cache(1, max_len=3)
    m.step(torch.zeros(1, 3, dtype=torch.long), cache)
    with pytest.raises(ValueError):
        m.step(torch.zeros(1, 1, dtype=torch.long), cache)


@pytest.mark.parametrize("name", ["loop_add", "loop_full"])
def test_adaptive_step_fixed_equals_step(name):
    m = _model(name)
    idx = torch.randint(0, 23, (2, 8))
    c1, c2 = m.new_cache(2), m.new_cache(2)
    for i in range(8):
        a = m.step(idx[:, i : i + 1], c1).logits
        out = adaptive_step(m, idx[:, i : i + 1], c2, "fixed", max_loops=m.cfg.num_loops)
        torch.testing.assert_close(out.logits, a, atol=1e-5, rtol=1e-4)
        assert (out.loops_used == m.cfg.num_loops).all()


def test_adaptive_step_trivial_threshold_halts_after_one_loop():
    m = _model("loop_add")
    cache = m.new_cache(2)
    for i in range(4):
        out = adaptive_step(m, torch.randint(0, 23, (2, 1)), cache, "confidence", threshold=0.0,
                            max_loops=6)
        assert (out.loops_used == 1).all()
    # skipped loops were filled from loop 0 for every position
    k0 = cache.layers[("core", 0, 0)].k[:, :, :4]
    k5 = cache.layers[("core", 5, 0)].k[:, :, :4]
    torch.testing.assert_close(k5, k0)


def test_batched_adaptive_equals_each_stream_alone():
    """Per-stream halting with KV sharing: running streams together in a batch (where they
    halt at different loops) gives exactly what each stream gives on its own."""
    m = _model("loop_add")
    torch.manual_seed(3)
    idx = torch.randint(0, 23, (4, 10))
    kw = dict(criterion="hidden", threshold=0.35, max_loops=6)
    both = m.new_cache(4)
    batched = [adaptive_step(m, idx[:, i : i + 1], both, **kw) for i in range(10)]
    loops = torch.stack([o.loops_used for o in batched])
    assert loops.unique().numel() > 1, "threshold should give mixed loop counts"
    for s_ in range(4):
        alone = m.new_cache(1)
        for i in range(10):
            o = adaptive_step(m, idx[s_ : s_ + 1, i : i + 1], alone, **kw)
            assert int(o.loops_used[0]) == int(batched[i].loops_used[s_])
            torch.testing.assert_close(o.logits[0], batched[i].logits[s_], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- KV sharing across loops
def test_kv_source_input_streaming_equals_full_forward_and_shrinks_cache():
    torch.manual_seed(0)
    cfg = dict(arch="looped", n_prelude=1, n_shared=2, n_coda=1, num_loops=4)
    m = build_model(ModelConfig(**BASE, **cfg, kv_source="input")).eval()
    ref = build_model(ModelConfig(**BASE, **cfg)).eval()
    idx = torch.randint(0, 23, (2, 9))
    with torch.no_grad():
        full = m(idx).logits
    cache = m.new_cache(2)
    steps = [m.step(idx[:, i : i + 1], cache).logits for i in range(9)]
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-5, rtol=1e-4)
    ref_cache = ref.new_cache(2)
    ref.step(idx, ref_cache)
    # prelude 1 + core 2 (shared over loops) + coda 1 = 4 caches vs 1 + 2*4 + 1 = 10
    assert len(cache.layers) == 4 and len(ref_cache.layers) == 10
    assert cache.nbytes() * 10 == ref_cache.nbytes() * 4
    # same parameter count: K/V reuse the block's own projection
    assert m.num_params() == ref.num_params()


def test_kv_slots_zero_shot_sharing():
    m = _model("loop_add")  # 4 loops
    idx = torch.randint(0, 23, (2, 7))
    c_full, c4, c1 = m.new_cache(2), m.new_cache(2), m.new_cache(2)
    a = torch.cat([m.step(idx[:, i : i + 1], c_full).logits for i in range(7)], 1)
    b = torch.cat([m.step(idx[:, i : i + 1], c4, kv_slots=4).logits for i in range(7)], 1)
    c = torch.cat([m.step(idx[:, i : i + 1], c1, kv_slots=1).logits for i in range(7)], 1)
    torch.testing.assert_close(a, b)  # slots >= loops == per-loop caches
    assert len(c1.layers) == 1 and len(c_full.layers) == 4
    assert not torch.allclose(a, c)  # a single slot changes what past positions expose


def test_adaptive_with_input_kv_batched_equals_alone():
    torch.manual_seed(0)
    m = build_model(ModelConfig(**BASE, arch="looped", n_shared=1, num_loops=4,
                                kv_source="input")).eval()
    torch.manual_seed(5)
    idx = torch.randint(0, 23, (3, 8))
    kw = dict(criterion="hidden", threshold=0.35, max_loops=6)
    both = m.new_cache(3)
    batched = [adaptive_step(m, idx[:, i : i + 1], both, **kw) for i in range(8)]
    for s_ in range(3):
        alone = m.new_cache(1)
        for i in range(8):
            o = adaptive_step(m, idx[s_ : s_ + 1, i : i + 1], alone, **kw)
            torch.testing.assert_close(o.logits[0], batched[i].logits[s_], atol=1e-5, rtol=1e-4)


def test_precomputed_input_kv_matches_per_loop_recompute():
    """kv_source=input: projecting K/V once per forward/frame must not change anything."""
    torch.manual_seed(0)
    cfg = ModelConfig(**BASE, arch="looped", n_prelude=1, n_shared=2, n_coda=1, num_loops=4,
                      kv_source="input")
    m = build_model(cfg)
    idx = torch.randint(0, 23, (3, 10))
    outs, grads = [], []
    for pre in (True, False):
        m.precompute_kv = pre
        m.zero_grad()
        for ckpt in (False, True):
            m.train()
            out = m(idx, grad_checkpoint=ckpt).logits
            out.square().mean().backward()
        grads.append([p.grad.clone() for p in m.parameters()])
        m.eval()
        cache = m.new_cache(3)
        step = torch.cat([m.step(idx[:, i : i + 1], cache).logits for i in range(10)], 1)
        cache = m.new_cache(3)
        ad = torch.cat([adaptive_step(m, idx[:, i : i + 1], cache, "hidden", 0.3, max_loops=6).logits
                        for i in range(10)], 1)
        with torch.no_grad():
            outs.append((m(idx).logits, step, ad))
    for a, b in zip(*outs):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)


def test_adaptive_forward_with_input_kv():
    from looped_transformer.halting import adaptive_forward

    torch.manual_seed(0)
    m = build_model(ModelConfig(**BASE, arch="looped", n_shared=1, num_loops=4,
                                kv_source="input")).eval()
    idx = torch.randint(0, 23, (4, 9))
    with torch.no_grad():
        ref = m(idx).logits
    out = adaptive_forward(m, idx, "fixed", max_loops=4)
    torch.testing.assert_close(out.logits, ref, atol=1e-5, rtol=1e-4)
    a = adaptive_forward(m, idx, "hidden", threshold=0.3, max_loops=6)
    m.precompute_kv = False
    b = adaptive_forward(m, idx, "hidden", threshold=0.3, max_loops=6)
    torch.testing.assert_close(a.logits, b.logits, atol=1e-5, rtol=1e-4)
    assert torch.equal(a.loops_used, b.loops_used)
