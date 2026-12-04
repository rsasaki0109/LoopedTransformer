import json

from looped_transformer.training import ExperimentConfig, run_experiment


def small(**train):
    return ExperimentConfig.from_dict({
        "name": "t", "seed": 0, "threads": 1,
        "model": {"arch": "looped", "d_model": 32, "n_heads": 2, "num_loops": 2},
        "task": {"name": "copy", "train_min_n": 2, "train_max_n": 4, "eval_ns": [4, 6], "eval_samples": 32},
        "train": {"steps": 6, "batch_size": 8, "eval_interval": 3, "checkpoint_interval": 3,
                  "warmup_steps": 2, **train},
        "eval": {"eval_loops": [1, 3], "latency_reps": 2, "latency_batch_sizes": [1],
                 "adaptive": [{"criterion": "hidden", "threshold": 0.1}]},
    })


def test_run_and_result_schema(tmp_path):
    res = run_experiment(small(), tmp_path)
    m = res["metrics"]
    for key in ["param_count", "model_size_bytes", "peak_rss_train_mb", "train_time_s", "train_loss",
                "val_loss", "val_token_acc", "val_perplexity", "flops_per_forward_measured",
                "train_tokens_per_s", "train_cpu_util", "effective_depth", "actual_loop_count"]:
        assert key in m
    assert set(res["eval_by_n"]) == {"4", "6"}
    assert set(res["eval_by_loops"]) == {"1", "3"}
    json.loads((tmp_path / "result.json").read_text())
    assert (tmp_path / "train_log.csv").exists()


def test_resume_is_deterministic(tmp_path):
    full = run_experiment(small(), tmp_path / "a", resume=False)
    part_cfg = small()
    part_cfg.train.time_budget_s = None
    # stop after 3 steps, then resume to 6
    part_cfg.train.steps = 3
    run_experiment(part_cfg, tmp_path / "b", resume=False)
    resumed = run_experiment(small(), tmp_path / "b", resume=True)
    assert abs(full["metrics"]["val_loss"] - resumed["metrics"]["val_loss"]) < 1e-5


def test_training_variants(tmp_path):
    for i, kw in enumerate([
        {"loop_sampling": "uniform", "loop_max": 4},
        {"loop_sampling": "lognormal_poisson", "loop_max": 4},
        {"bptt_loops": 1},
        {"grad_checkpoint": True},
        {"intermediate_supervision": 0.5},
        {"dtype": "bf16"},
    ]):
        run_experiment(small(**kw), tmp_path / str(i), resume=False)
