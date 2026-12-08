"""Two-stream view and agent frame-type masks of scripts/train_duplex_codec.py."""
import importlib.util
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "train_duplex_codec", Path(__file__).resolve().parents[1] / "scripts" / "train_duplex_codec.py")
tdc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tdc)


def test_view_puts_agent_first():
    codes = torch.arange(2 * 3 * 2 * 2).reshape(2, 3, 2, 2)  # [B, T, channel, Q]
    role = torch.tensor([0, 1])
    mono = tdc.view(codes, role, "mono")
    duplex = tdc.view(codes, role, "duplex")
    assert torch.equal(mono[0], codes[0, :, 0]) and torch.equal(mono[1], codes[1, :, 1])
    assert torch.equal(duplex[1], torch.cat([codes[1, :, 1], codes[1, :, 0]], -1))


def test_frame_masks():
    act = torch.zeros(1, 12, 2, dtype=torch.bool)
    on = torch.zeros(1, 12, 2, dtype=torch.bool)
    act[0, 6:10, 1] = True
    on[0, 6, 1] = True
    m = tdc.frame_masks(act, on, torch.tensor([1]))
    assert m["onset"][0].nonzero().flatten().tolist() == [6]
    assert m["onset4"][0].nonzero().flatten().tolist() == [6, 7, 8, 9]
    assert m["pre_onset4"][0].nonzero().flatten().tolist() == [2, 3, 4, 5]
    assert torch.equal(m["speech"], ~m["silence"])
    m0 = tdc.frame_masks(act, on, torch.tensor([0]))  # the other channel never speaks
    assert not m0["speech"].any() and not m0["onset"].any()


def test_duplex_agent_prediction_ignores_current_user_frame():
    """Agent codes of frame t (levels < Q) must not depend on the user's codes of frame t."""
    from looped_transformer.models.depth_decoder import FrameLM

    torch.manual_seed(0)
    q = 3
    for depth in ("std", "recur"):
        m = FrameLM(levels=2 * q, codes=16, d_model=32, n_heads=4, temporal_layers=1, depth=depth).eval()
        x = torch.randint(16, (1, 6, 2 * q))
        y = x.clone()
        y[0, 4, q:] = (y[0, 4, q:] + 1) % 16  # change the user's codes of frame 4
        with torch.no_grad():
            a, b = m(x), m(y)
        assert torch.allclose(a[0, :5, :q], b[0, :5, :q], atol=1e-6)
        assert not torch.allclose(a[0, 5], b[0, 5])


def test_frame_masks_with_pauses():
    T = 12
    act = torch.zeros(1, T, 2, dtype=torch.bool)
    on = torch.zeros(1, T, 2, dtype=torch.bool)
    pause = torch.zeros(1, T, 2, dtype=torch.bool)
    res = torch.zeros(1, T, 2, dtype=torch.bool)
    act[0, 0:3, 1] = True  # user speaks, pauses (3-4), resumes (5-6), turn ends
    pause[0, 3:5, 1] = True
    act[0, 5:7, 1] = True
    res[0, 5, 1] = True
    act[0, 9:12, 0] = True  # agent turn after the gap 7-8
    on[0, 9, 0] = True
    m = tdc.frame_masks(act, on, torch.tensor([0]), pause=pause, resume=res)
    assert m["user_pause"][0].nonzero().flatten().tolist() == [3, 4]
    assert m["gap"][0].nonzero().flatten().tolist() == [7, 8]
    assert not m["resume"].any()  # the resume belongs to the user
    m1 = tdc.frame_masks(act, on, torch.tensor([1]), pause=pause, resume=res)
    assert m1["resume"][0].nonzero().flatten().tolist() == [5]
