"""Jalon 1 on Modal: a run reports its progress as it goes and stops itself when it diverges.

Rule 31: each check passes on the real code and fails on a broken copy.
"""

from __future__ import annotations

import json

import pytest

from constrained_trace_ebm import jalon1 as J
from constrained_trace_ebm import pairs, train
from constrained_trace_ebm.dataset import DEV, FIT, load_corpus


def _point(step, loss, nonfinite=0):
    return {"kind": "progress", "step": step, "loss_mean": loss, "nonfinite_total": nonfinite}


def _check_guard(make, tmp_path) -> None:
    healthy = make(tmp_path / "a.jsonl")
    for step, loss in enumerate([300.0, 42.5, 2000.0, 5.0, 1500.0, 1200.0, 0.4], start=1):  # spikes recover
        healthy(_point(step * 50, loss))
    healthy({"step": 250, "dev_accuracy": 0.8})
    lines = [json.loads(x) for x in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert len(lines) == 8 and lines[-1]["kind"] == "dev"
    diverging = make(tmp_path / "b.jsonl")
    with pytest.raises(J.Diverged):
        for step, loss in enumerate([5.0, 1500.0, 9000.0, 46107.0, 50000.0], start=1):
            diverging(_point(step * 50, loss))
    nan = make(tmp_path / "c.jsonl")
    with pytest.raises(J.Diverged):
        nan(_point(50, 1.0, nonfinite=1))
    assert json.loads((tmp_path / "c.jsonl").read_text().splitlines()[-1])["kind"] == "diverged"


def test_guard_stops_divergence_not_spikes(tmp_path) -> None:
    _check_guard(J.progress_guard, tmp_path)


@pytest.mark.parametrize("broken", [
    lambda path: J.progress_guard(path, limit=float("inf")),  # watches nothing but non-finite losses
    lambda path: J.progress_guard(path, patience=1),  # stops on one spike
])
def test_guard_check_rejects_broken_guards(broken, tmp_path) -> None:
    with pytest.raises((AssertionError, J.Diverged, pytest.fail.Exception)):
        _check_guard(broken, tmp_path)
        raise AssertionError("broken guard passed")


def _check_progress(run, tmp_path) -> None:
    corpus = load_corpus()
    fit = [p for p in pairs.build_training_pairs(corpus, FIT) if p.tier in ("t1", "t2")][:256]
    dev = [p for p in pairs.build_training_pairs(corpus, DEV) if p.tier in ("t1", "t2")][:32]
    points = []
    run(corpus, arm="global", grid_index=0, model_seed=0, checkpoint_dir=tmp_path, budget=10,
        training_examples=fit, dev_examples=dev, declare_moment=False, precision="float32", log=points.append,
        progress_every=4)
    progress = [p for p in points if p.get("kind") == "progress"]
    assert [p["step"] for p in progress] == [4, 8, 10]
    for p in progress:
        assert {"loss_mean", "loss_max", "e_pos", "e_neg", "margin_met", "grad_norm", "seconds"} <= set(p)
        assert p["grad_norm"] > 0 and 0 <= p["margin_met"] <= 1


def test_runs_report_progress(tmp_path) -> None:
    _check_progress(train.train_one, tmp_path)


def test_progress_check_rejects_a_silent_run(tmp_path) -> None:
    def silent(corpus, **kw):  # defect: progress requested, never reported
        kw["progress_every"] = 0
        return train.train_one(corpus, **kw)

    with pytest.raises(AssertionError):
        _check_progress(silent, tmp_path)


def test_checkpoint_names_its_commit_without_git(monkeypatch, tmp_path) -> None:
    """On Modal there is no git: the commit comes from the image. Negative case observed for real: the smoke
    checkpoints of 17/11, written before this fallback, carry git_commit == ''."""
    import torch

    corpus = load_corpus()
    fit = [p for p in pairs.build_training_pairs(corpus, FIT) if p.tier in ("t1", "t2")][:64]
    dev = [p for p in pairs.build_training_pairs(corpus, DEV) if p.tier in ("t1", "t2")][:32]
    monkeypatch.setattr(train, "_git", lambda *args: "")
    monkeypatch.setenv("CTE_GIT_COMMIT", "abc1234")
    result = train.train_one(corpus, arm="global", grid_index=0, model_seed=0, checkpoint_dir=tmp_path, budget=2,
                             training_examples=fit, dev_examples=dev, declare_moment=False)
    assert torch.load(result.checkpoint_path, weights_only=False)["git_commit"] == "abc1234"
