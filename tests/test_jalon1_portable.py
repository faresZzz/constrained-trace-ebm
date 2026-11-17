"""Jalon 1: the evaluation runner picks the right checkpoints, here or on another server (rule 31: both ways)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("evaluate_jalon1", Path(__file__).parents[1] / "scripts" / "evaluate_jalon1.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def _folder(tmp_path: Path) -> Path:
    for name in ("global_g0_s0.pt", "global_g0_s0_rung3000.pt", "global_g0_s1.pt", "m2_number_g0_s0.pt",
                 "m2_number_g0_s2.pt", "m2_number_g0_s2_rung6000.pt", "eval_dev_global_s1.json"):
        (tmp_path / name).write_text("")
    return tmp_path


def _check(todo, tmp_path) -> None:
    folder = _folder(tmp_path)
    assert [(a, s) for a, s, _ in todo(folder)] == [("global", 0), ("m2_number", 0), ("m2_number", 2)]
    assert [(a, s) for a, s, _ in todo(folder, {"m2_number"})] == [("m2_number", 0), ("m2_number", 2)]
    assert all(not p.name.count("rung") for _, _, p in todo(folder))


def test_runner_takes_best_checkpoints_not_yet_evaluated(tmp_path) -> None:
    _check(runner.todo, tmp_path)


@pytest.mark.parametrize("defect", ["rungs", "no_skip"])
def test_runner_check_rejects_broken_selection(tmp_path, defect, monkeypatch) -> None:
    if defect == "rungs":  # a pattern that lets the rungs through: they would be evaluated as seeds
        monkeypatch.setattr(runner, "CHECKPOINT", re.compile(r"^(?P<arm>.+?)_g0_s(?P<seed>\d+).*\.pt$"))
        broken = runner.todo
    else:  # evaluations already done are run again (time, and money on a rented server)
        def broken(folder, arms=None, split="dev"):
            return [(m["arm"], int(m["seed"]), p) for p in sorted(folder.glob("*_g0_s*.pt"))
                    if (m := runner.CHECKPOINT.match(p.name)) and (not arms or m["arm"] in arms)]
    with pytest.raises(AssertionError):
        _check(broken, tmp_path)
