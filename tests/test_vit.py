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
