from types import SimpleNamespace

import pytest

from experiments import train85

pytest.importorskip("torch")


def test_resume_at_decision_and_freeze_winner(tmp_path, monkeypatch):
    first = {"name": "contact-mlp", "score": 62.0, "checkpoint": "first"}
    second = {"name": "graph-convolution", "score": 60.0, "checkpoint": "second"}
    state = {"phase": "decision", "results": [first], "target": 85.0}
    train85.save_json(tmp_path / "status.json", state)
    monkeypatch.setattr(train85, "prepare_windows", lambda *args: (tmp_path, []))
    monkeypatch.setattr(train85, "data_caches", lambda *args: (None, tmp_path))
    attempts = []
    decisions = iter(("0", "1"))

    def candidate(shards, refs, folder, recipe):
        attempts.append(recipe["name"])
        return second

    def holdout(args, state, shards, refs):
        assert state["accepted"] == first
        assert train85.read_json(tmp_path / "status.json")["phase"] == "holdout"

    monkeypatch.setattr(train85, "run_candidate", candidate)
    monkeypatch.setattr(train85, "choose", lambda *args: next(decisions))
    monkeypatch.setattr(train85, "finish", holdout)
    train85.run(SimpleNamespace(work=tmp_path, threads=1))
    assert attempts == ["graph-convolution"]


def test_day_90_is_only_in_final_config():
    development = train85.benchmark_config()
    holdout = train85.benchmark_config(final=True)
    assert len(train85.EPISODES) == 16
    assert len({recipe["architecture"] for recipe in train85.RECIPES}) == 3
    assert max(development.windows[name][1] for name in train85.EPISODES) < train85.day_window(87)[0]
    assert all(end < holdout.windows["test"][0] for start, end in development.windows.values())
    assert holdout.windows["test"] == train85.day_window(90)
    assert development.windows["train"] == holdout.windows["train"]


def test_shared_encoder_can_learn_identity_without_the_host_code():
    import torch
    from methods.mdtgr.train import _identity_loss

    source = torch.eye(4, requires_grad=True)
    later = source.detach().clone().requires_grad_()
    rows = torch.arange(4)
    correct = _identity_loss(source, later, rows)
    assert correct < _identity_loss(source, later.roll(1, dims=0), rows)
    correct.backward()
    assert source.grad is not None and later.grad is not None


def test_actual_evaluator_reports_all_scoreboard_metrics(reference, tmp_path):
    import numpy as np
    import pandas as pd
    from methods.mdtgr.infer import write_vectors

    source = pd.read_csv(reference / "test" / "eval_hosts.csv")["host_id"]
    validation = pd.read_csv(reference / "validation" / "eval_hosts.csv")["host_id"]
    hosts = sorted(set(source) | set(validation))
    vectors = np.random.default_rng(42).normal(size=(len(hosts), 32))
    vector_file = write_vectors(tmp_path / "vectors.csv", hosts, vectors)
    result = train85.evaluate_window(vector_file, vector_file, reference / "test",
                                     reference / "validation", "test")
    fast = train85.evaluate_window(vector_file, vector_file, reference / "test",
                                   reference / "validation", "test", include_diagnostics=False)
    assert 0 <= result["score"] <= 100
    assert set(result["metrics"]) == set(train85.COLUMNS)
    assert fast == result
