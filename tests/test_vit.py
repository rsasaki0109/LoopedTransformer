import importlib.util
from pathlib import Path

import torch

from looped_transformer.models.config import ModelConfig
from looped_transformer.vision import LoopedViT, StandardViT, build_vit

spec = importlib.util.spec_from_file_location("train_vit", Path(__file__).parents[1] / "scripts" / "train_vit.py")
tv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tv)


def _loop(**kw):
    return build_vit(ModelConfig(arch="looped", vocab_size=10, d_model=32, n_heads=4, n_prelude=1, n_shared=1,
                                 n_coda=1, num_loops=3, **kw), image_size=8, patch=4)


def test_build_and_shapes():
    std = build_vit(ModelConfig(arch="standard", vocab_size=10, d_model=32, n_heads=4, n_layers=2), 8, 4)
    loop = _loop()
    assert isinstance(std, StandardViT) and isinstance(loop, LoopedViT)
    assert not hasattr(std, "tok_emb") and std.cfg.pos_encoding == "none" and not std.cfg.causal
    x = torch.randn(5, 3, 8, 8)
    assert std(x).logits.shape == (5, 10) and loop(x).logits.shape == (5, 10)


def test_patchify_order():
    m = _loop()
    img = torch.arange(3 * 8 * 8, dtype=torch.float).view(1, 3, 8, 8)
    p = m.patchify(img)
    assert p.shape == (1, 4, 3 * 16)
    # patch 1 is the top-right 4x4 block of every channel
    assert torch.equal(p[0, 1].view(3, 4, 4), img[0, :, :4, 4:])


def test_per_loop_logits_match_forward_with_that_many_loops():
    torch.manual_seed(0)
    m = _loop().eval()
    x = torch.randn(4, 3, 8, 8)
    out = m(x, num_loops=5, return_all=True).all_logits
    for t in (1, 3, 5):
        torch.testing.assert_close(out[t - 1], m(x, num_loops=t).logits)


def test_early_exit_picks_first_confident_loop():
    cor = torch.tensor([[False, True], [True, True], [True, False]])
    conf = torch.tensor([[0.9, 0.2], [0.95, 0.3], [0.99, 0.4]])
    r = tv.early_exit(cor, conf, 0.8)
    # image 0 stops at loop 1 (wrong), image 1 never confident -> last loop (wrong)
    assert r["acc"] == 0.0 and r["mean_loops"] == 2.0
    r = tv.early_exit(cor, conf, 0.92)
    assert r["acc"] == 0.5 and r["mean_loops"] == 2.5


def test_augment_keeps_shape_and_dtype():
    x = torch.randint(0, 256, (6, 3, 32, 32), dtype=torch.uint8)
    y = tv.augment(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and y.dtype == torch.uint8


def test_train_loops_schedules():
    g = torch.Generator().manual_seed(0)
    assert tv.train_loops({}, 1, 100, 4, g) is None
    assert tv.train_loops({"deep_sup": True}, 1, 100, 4, g) is None
    r = [tv.train_loops({"rand_loops": (1, 7)}, s, 100, 4, g) for s in range(1, 200)]
    assert set(r) == set(range(1, 8))
    ft = {"rand_loops": (1, 7), "rand_until": 0.8}
    assert all(tv.train_loops(ft, s, 100, 4, g) == 4 for s in range(81, 101))
    assert len({tv.train_loops(ft, s, 100, 4, g) for s in range(1, 81)}) > 1
    mix = [tv.train_loops({"rand_loops": (1, 7), "p_fixed": 0.5}, 1, 100, 4, g) for _ in range(2000)]
    assert 0.5 < sum(t == 4 for t in mix) / len(mix) < 0.65  # 0.5 + 0.5/7


def test_variants_build():
    for name, v in tv.VARIANTS.items():
        v = {k: x for k, x in v.items() if k not in tv.TRAIN_KEYS}
        build_vit(ModelConfig(vocab_size=10, d_model=32, n_heads=4, **v), 8, 4)


def test_deep_sup_loss_weights():
    y = torch.tensor([0, 1])
    good = torch.tensor([[9.0, 0.0], [0.0, 9.0]])
    bad = -good
    lg = [bad, good]  # loop 1 wrong, loop 2 right
    eq = tv.deep_sup_loss(lg, y, True, 0.0)
    lin = tv.deep_sup_loss(lg, y, "linear", 0.0)
    ce = lambda x: torch.nn.functional.cross_entropy(x, y)  # noqa: E731
    torch.testing.assert_close(eq, (ce(bad) + ce(good)) / 2)
    torch.testing.assert_close(lin, (ce(bad) + 2 * ce(good)) / 3)


def _halting():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    s = importlib.util.spec_from_file_location("halting_vit", Path(__file__).parents[1] / "scripts" / "halting_vit.py")
    hv = importlib.util.module_from_spec(s)
    s.loader.exec_module(hv)
    return hv


def test_halting_per_loop_matches_forward_and_features():
    hv = _halting()
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=10, d_model=32, n_heads=4, arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=3)
    m = build_vit(cfg, 32, 4).eval()
    x = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
    z, lg = hv.per_loop(m, x, 3)
    with torch.no_grad():
        ref = torch.stack(m(tv.normalize(x), num_loops=3, return_all=True).all_logits)
    torch.testing.assert_close(lg, ref)
    f = hv.features(z, lg, with_z=True)
    assert f.shape == (3, 5, 32 + 5 + 3)
    assert hv.features(z, lg, with_z=False).shape == (3, 5, 8)


def test_halting_exit_and_auroc():
    hv = _halting()
    score = torch.tensor([[0.9, 0.1, 0.1], [0.2, 0.8, 0.1], [0.0, 0.0, 0.0]])
    assert hv.exit_at(score, 0.5).tolist() == [0, 1, 2]  # last loop always stops
    assert hv.auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([0, 0, 1, 1])) == 1.0
    assert hv.at([(1.0, 0.5), (2.0, 0.7)], 1.5) == 0.6
    assert hv.at([(1.0, 0.5), (2.0, 0.7)], 2.5) is None
