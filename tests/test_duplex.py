import torch

from looped_transformer.data import get_task
from looped_transformer.duplex.task import (BC, NB, SIL, generate_session, ideal_policy,
                                            session_len)


def test_turn_end_needs_two_silent_frames():
    # words 1,2 ; single pause ; word 3 ; then silence -> one response "3 2 1"
    s = ideal_policy([1, 2, 0, 3, 0, 0, 0, 0, 0])
    assert s.b == [0, 0, 0, 0, 0, 3, 2, 1, 0]
    assert s.responses == [(5, 3, False)]


def test_barge_in_silences_system_and_new_turn_gets_response():
    a = [4, 5, 0, 0, 0, 6, 0, 0, 0, 0]
    s = ideal_policy(a)
    # response "5 4" fills frames 3-4, so the word at frame 5 is a new turn, not a barge-in
    assert s.b[3:5] == [5, 4]
    assert s.b[5] == SIL
    assert s.barge_ins == []  # response of length 2 finished at frame 4: no barge-in
    a = [4, 5, 7, 0, 0, 6, 0, 0, 0, 0]
    s = ideal_policy(a)
    assert s.b[4] == 7 and s.b[5] == SIL and s.barge_ins == [5]
    assert s.responses[0][2] is True
    assert s.b[7] == 6  # the new one-word turn is answered at its 2nd silent frame


def test_backchannel_on_fourth_word():
    s = ideal_policy([1, 2, 0, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0])
    assert s.b[:6] == [0, 0, 0, 0, BC, 0]


def test_generator_matches_policy_and_shapes():
    g = torch.Generator().manual_seed(0)
    task = get_task("duplex")
    for n in (2, 8, 16):
        s = generate_session(n, g)
        assert len(s.a) == session_len(n)
        assert ideal_policy(s.a).b == s.b
        batch = task.generate(5, n, g)
        assert batch.inputs.shape == (5, session_len(n)) == batch.targets.shape
        assert int(batch.inputs.max()) < task.vocab_size
        # input at t encodes b_{t-1}
        assert torch.equal(batch.inputs[:, 1:] % NB, batch.targets[:, :-1])


def test_barge_ins_occur_in_generated_data():
    g = torch.Generator().manual_seed(1)
    ss = [generate_session(8, g) for _ in range(200)]
    assert sum(len(s.barge_ins) for s in ss) > 20
    assert sum(BC in s.b for s in ss) > 20


def test_streaming_metrics_perfect_and_silent():
    from looped_transformer.duplex.evaluate import metrics

    g = torch.Generator().manual_seed(2)
    ss = [generate_session(6, g) for _ in range(20)]
    ref = torch.tensor([s.b for s in ss])
    loops = torch.ones_like(ref)
    m = metrics(ss, ref, loops)
    assert m["frame_acc"] == 1.0 and m["response_exact"] == 1.0 and m["onset_on_time"] == 1.0
    assert m["talk_over_rate"] == 0.0 and m["barge_in_stop_rate"] == 1.0 and m["bc_recall"] == 1.0
    silent = metrics(ss, torch.zeros_like(ref), loops)
    assert silent["response_exact"] == 0.0 and silent["onset_missed"] == 1.0


def test_run_streams_free_running_shapes():
    from looped_transformer.duplex.evaluate import frame_latency, run_streams
    from looped_transformer.models import ModelConfig, build_model

    task = get_task("duplex")
    m = build_model(ModelConfig(arch="looped", vocab_size=task.vocab_size, d_model=32, n_heads=4,
                                n_shared=1, num_loops=3, causal=True, max_seq_len=64))
    g = torch.Generator().manual_seed(3)
    ss = [generate_session(4, g) for _ in range(3)]
    preds, loops, sec = run_streams(m, ss, adaptive={"criterion": "confidence", "threshold": 0.5,
                                                     "max_loops": 4})
    assert preds.shape == (3, session_len(4)) and int(preds.max()) < NB
    assert int(loops.min()) >= 1 and int(loops.max()) <= 4
    lat = frame_latency(m, ss[0], reps=1, num_loops=3)
    assert lat["frames"] == session_len(4) and lat["frame_ms_median"] > 0
