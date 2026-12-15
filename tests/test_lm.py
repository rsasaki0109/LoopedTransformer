import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from looped_transformer.models import build_model
from looped_transformer.models.config import ModelConfig

ROOT = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(ROOT))


def _load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


lm = _load("train_lm")


def test_batch_is_shifted_window():
    data = np.arange(100, dtype=np.uint16)
    x, y = lm.batch(data, torch.tensor([0, 10]), 5)
    assert x.tolist() == [[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]]
    assert y.tolist() == [[1, 2, 3, 4, 5], [11, 12, 13, 14, 15]]


def test_eval_starts_fixed_and_in_range():
    s = lm.eval_starts(1000, 8, 16)
    assert torch.equal(s, lm.eval_starts(1000, 8, 16))
    assert s.min() >= 0 and s.max() + 16 + 1 < 1000


def test_eval_loss_per_loop_matches_forward():
    torch.manual_seed(0)
    v = {k: x for k, x in lm.VARIANTS["loop_T4"].items()}
    cfg = ModelConfig(vocab_size=50, d_model=32, n_heads=4, causal=True, tie_embeddings=True, max_seq_len=8, **v)
    m = build_model(cfg).eval()
    data = np.random.default_rng(0).integers(0, 50, 400).astype(np.uint16)
    st = lm.eval_starts(len(data), 4, 8)
    ls = lm.eval_loss(m, data, st, 8, 3)
    assert len(ls) == 3
    x, y = lm.batch(data, st, 8)
    with torch.no_grad():
        ref = torch.nn.functional.cross_entropy(m(x, num_loops=2).logits.flatten(0, 1), y.flatten())
    assert abs(ls[1] - ref.item()) < 1e-5


def test_deep_sup_loss_linear_weights():
    y = torch.tensor([[0, 1]])
    good = torch.tensor([[[9.0, 0.0], [0.0, 9.0]]])
    lgs = [-good, good]
    ce = lambda z: torch.nn.functional.cross_entropy(z.flatten(0, 1), y.flatten())  # noqa: E731
    torch.testing.assert_close(lm.deep_sup_loss(lgs, y), (ce(-good) + 2 * ce(good)) / 3)


def test_variants_build_causal():
    for v in lm.VARIANTS.values():
        v = {k: x for k, x in v.items() if k not in lm.TRAIN_KEYS}
        build_model(ModelConfig(vocab_size=50, d_model=32, n_heads=4, causal=True, tie_embeddings=True, **v))


def test_prepare_stories_drops_cut_off_story(tmp_path):
    prep = _load("prepare_tinystories")
    p = tmp_path / "t.txt"
    p.write_text("a b\n<|endoftext|>\nc d\n<|endoftext|>\ne f (cut")
    assert prep.stories(p) == ["a b", "c d"]
    p.write_text("a b\n<|endoftext|>\nc d\n<|endoftext|>\n")
    assert prep.stories(p) == ["a b", "c d"]


def _tiny_sup_lm():
    torch.manual_seed(0)
    v = {k: x for k, x in lm.VARIANTS["loop_sup_lin"].items() if k not in lm.TRAIN_KEYS}
    cfg = ModelConfig(vocab_size=50, d_model=32, n_heads=4, causal=True, tie_embeddings=True, max_seq_len=12, **v)
    return build_model(cfg).eval()


def test_adaptive_eval_stream_fixed_matches_forward():
    ae = _load("lm_adaptive_eval")
    m = _tiny_sup_lm()
    x = torch.randint(0, 50, (2, 12))
    y = torch.randint(0, 50, (2, 12))
    for T in (1, 2, 4):
        loss, loops = ae.stream_loss(m, x, y, "fixed", None, T)
        with torch.no_grad():
            ref = torch.nn.functional.cross_entropy(m(x, num_loops=T).logits.flatten(0, 1), y.flatten())
        assert abs(loss - ref.item()) < 1e-4
        assert loops == T


def test_adaptive_eval_rules_stay_within_loop_range():
    ae = _load("lm_adaptive_eval")
    m = _tiny_sup_lm()
    x = torch.randint(0, 50, (2, 12))
    y = torch.randint(0, 50, (2, 12))
    for rule, thr in (("confidence", 0.0), ("confidence", 1.1), ("output", 0.1), ("hidden", 0.4)):
        loss, loops = ae.stream_loss(m, x, y, rule, thr, 4)
        assert 1 <= loops <= 4 and loss > 0
    assert ae.stream_loss(m, x, y, "confidence", 0.0, 4)[1] == 1  # always confident -> 1 loop
    assert ae.stream_loss(m, x, y, "confidence", 1.1, 4)[1] == 4  # never confident -> all loops


def test_sparse_sup_rand1_is_unbiased_for_linear_weights():
    g = torch.Generator().manual_seed(0)
    T, n = 4, 6000
    acc = torch.zeros(T)
    for _ in range(n):
        loops, ws = lm.sparse_sup_plan("rand1", T, g)
        assert loops[-1] == T and 1 <= loops[0] < T
        for t, w in zip(loops, ws):
            acc[t - 1] += w
    lin = torch.arange(1, T + 1, dtype=torch.float) / (T * (T + 1) / 2)
    torch.testing.assert_close(acc / n, lin, atol=0.02, rtol=0)
    assert lm.sparse_sup_plan("mid", 4, g) == ([2, 4], [0.5, 0.5])


def test_decode_loops_subset_matches_return_all():
    torch.manual_seed(0)
    v = {k: x for k, x in lm.VARIANTS["loop_T4"].items()}
    m = build_model(ModelConfig(vocab_size=50, d_model=32, n_heads=4, causal=True, tie_embeddings=True,
                                max_seq_len=8, **v)).eval()
    x = torch.randint(0, 50, (2, 8))
    with torch.no_grad():
        full = m(x, return_all=True)
        sub = m(x, decode_loops=[2])
    assert len(sub.all_logits) == 1
    torch.testing.assert_close(sub.all_logits[0], full.all_logits[1])
    torch.testing.assert_close(sub.logits, full.logits)


def _tiny(variant, **kw):
    torch.manual_seed(0)
    v = {k: x for k, x in lm.VARIANTS[variant].items() if k not in lm.TRAIN_KEYS}
    return build_model(ModelConfig(vocab_size=50, d_model=32, n_heads=4, causal=True, tie_embeddings=True,
                                   max_seq_len=8, **v, **kw))


def test_moe_matches_dense_expert_and_counts_params():
    from looped_transformer.models.blocks import SparseMoE, pop_aux_losses

    m = _tiny("loop_moe_E4")
    dense = _tiny("loop_T4")
    # 3 extra expert MLPs + a bias-free router
    d, ff = 32, 128
    assert m.num_params() - dense.num_params() == 3 * (2 * d * ff + ff + d) + d * 4
    moe = [x for x in m.modules() if isinstance(x, SparseMoE)][0]
    x = torch.randn(2, 5, d)
    out = moe(x)
    probs = moe.router(x).softmax(-1)
    gate, route = probs.max(-1)
    ref = torch.stack([moe.experts[int(r)](xi) * g for xi, r, g in zip(x.view(-1, d), route.flatten(), gate.flatten())])
    torch.testing.assert_close(out.view(-1, d), ref, atol=1e-5, rtol=1e-4)
    m.train()
    m(torch.randint(0, 50, (2, 8))).logits.sum().backward()
    aux = pop_aux_losses(m)
    assert aux is not None and aux.item() >= 1.0 - 1e-5  # Switch loss is >= 1, = 1 when balanced
    assert pop_aux_losses(m) is None
    m.eval()
    m(torch.randint(0, 50, (2, 8)))
    assert pop_aux_losses(m) is None  # no aux in eval


def test_per_loop_mlp_uses_loop_index_and_streams():
    m = _tiny("loop_perloop").eval()
    blk = m.shared[0]
    x = torch.randn(1, 3, 32)
    assert not torch.allclose(blk.mlp(x, 0), blk.mlp(x, 1))
    torch.testing.assert_close(blk.mlp(x, 9), blk.mlp(x, 3))
    # KV-cache streaming reproduces the full forward for both new core MLPs
    for mm in (m, _tiny("loop_moe_E4").eval()):
        idx = torch.randint(0, 50, (2, 8))
        with torch.no_grad():
            full = mm(idx).logits
            cache = mm.new_cache(2, 8)
            inc = torch.cat([mm.step(idx[:, i : i + 1], cache).logits for i in range(8)], 1)
        torch.testing.assert_close(inc, full, atol=1e-4, rtol=1e-4)


def test_standard_moe_control_params_routing_and_streaming():
    m = _tiny("std_L6_moe_E2").eval()
    dense = _tiny("std_L6")
    d, ff = 32, 128
    assert m.num_params() - dense.num_params() == 6 * ((2 * d * ff + ff + d) + d * 2)
    idx = torch.randint(0, 50, (2, 8))
    with torch.no_grad():
        full = m(idx).logits
        cache = m.new_cache(2, 8)
        inc = torch.cat([m.step(idx[:, i : i + 1], cache).logits for i in range(8)], 1)
    torch.testing.assert_close(inc, full, atol=1e-4, rtol=1e-4)
    data = np.random.default_rng(0).integers(0, 50, 400).astype(np.uint16)
    r = lm.routing_stats(m, data, torch.tensor([0, 100]), 8)
    assert len(r["fraction_by_layer"]) == 6
    assert all(abs(sum(f) - 1) < 1e-5 for f in r["fraction_by_layer"])
    try:
        ModelConfig(arch="standard", core_mlp="per_loop")
        raise AssertionError("per_loop must be rejected for a standard model")
    except ValueError:
        pass
