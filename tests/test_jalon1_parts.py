"""Jalon 1: one evaluation cut into parts gives back the same tables, and the runner sizes the parts to the
machine (rule 31: each check passes on the real code and fails on a broken copy, kept here)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from constrained_trace_ebm import bascule

_spec = importlib.util.spec_from_file_location("evaluate_jalon1", Path(__file__).parents[1] / "scripts" / "evaluate_jalon1.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


# ---------------------------------------------------------------------------
# 1. merge_parts: every cell from exactly one part.
# ---------------------------------------------------------------------------

def _parts(table: np.ndarray, count: int) -> list[np.ndarray]:
    """Cut as `model_table` does: cell c belongs to part c % count (any partition will do here)."""
    flat = np.arange(table.size).reshape(table.shape)
    return [np.where(flat % count == i, table, np.nan) for i in range(count)]


def _check_merge(merge) -> None:
    rng = np.random.default_rng(0)
    table = rng.normal(size=(7, 6))
    table[2, 3] = 0.0  # a real zero energy must survive the merge
    for count in (1, 3, 5):
        np.testing.assert_array_equal(merge(_parts(table, count)), table)
    parts = _parts(table, 3)
    with pytest.raises(ValueError):  # a part lost: its cells must not come back as zeros
        merge(parts[:2])
    with pytest.raises(ValueError):  # a part counted twice
        merge([*parts, parts[0]])


def test_merge_parts_gives_back_the_table() -> None:
    _check_merge(bascule.merge_parts)


@pytest.mark.parametrize("broken", [
    lambda parts: np.nansum(np.stack(parts), axis=0),  # no coverage check: a missing part reads as energy 0
    lambda parts: np.nanmax(np.stack(parts), axis=0),  # duplicates silently accepted
])
def test_merge_check_rejects_unchecked_merges(broken) -> None:
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        _check_merge(broken)


# ---------------------------------------------------------------------------
# 2. plan_parts: as many single-thread processes as cores and memory allow, enough parts to keep them busy.
# ---------------------------------------------------------------------------

def _check_plan(plan) -> None:
    assert plan(6, 32, 47.0) == (31, 16)  # 47 GB / 1.5 GB = 31 processes; 3 x 31 / 6 -> 16 parts
    assert plan(6, 64, 251.0) == (64, 32)
    assert plan(6, 64, 16.0) == (10, 5)  # memory, not cores, bounds a small container
    assert plan(6, 8, 16.0) == (8, 4)
    assert plan(1, 1, 0.5) == (1, 3)
    for n, cores, memory in ((6, 32, 47.0), (2, 64, 100.0), (13, 24, 64.0)):
        jobs, parts = plan(n, cores, memory)
        assert jobs <= cores and jobs * runner.GB_PER_PROCESS <= max(memory, runner.GB_PER_PROCESS)
        assert n * parts >= runner.UNITS_PER_WORKER * jobs  # no core idle while slower evaluations finish


def test_plan_fits_the_machine() -> None:
    _check_plan(runner.plan_parts)


@pytest.mark.parametrize("broken", [
    lambda n, cores, memory: (cores, -(-runner.UNITS_PER_WORKER * cores // n)),  # memory ignored: swaps or dies
    lambda n, cores, memory: (min(cores, int(memory // runner.GB_PER_PROCESS)), 1),  # one part each: 6 busy cores
])
def test_plan_check_rejects_broken_plans(broken) -> None:
    with pytest.raises(AssertionError):
        _check_plan(broken)
