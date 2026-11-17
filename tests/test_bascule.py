"""Jalon 1, step 4: the measure code, proved on seeded controls (protocol, « Contrôles semés »).

The exact judge must score 1, the judge shifted by one 0, and the best delay-only
verdict exactly its level computed on the registry. Each check also runs on a
broken measure, which must fail (project rule 31).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from constrained_trace_ebm import bascule as B
from constrained_trace_ebm import option_e as E
from constrained_trace_ebm.dataset import load_corpus


@pytest.fixture(scope="module")
def registries():
    corpus = load_corpus()
    roots = sorted(corpus.roots)[:40]
    sub = dataclasses.replace(corpus, specs={k: v for k, v in corpus.specs.items() if v.fsm_hash in roots})
    rows = E.build(sub, 11, n_fit=2, n_eval=2)["traces"]
    return {name: [r for r in rows if r["registry"] == name] for name in ("fit", "main", "extra")}


def _fit_threshold(registries, energy_fn) -> float:
    fit = registries["fit"]
    energy = B.table(energy_fn, fit, E.SEEN_DELAYS)
    return B.threshold(energy, B.truth([r["k_star"] for r in fit], E.SEEN_DELAYS))


def _check_seeded(registries, per_trace=B.per_trace) -> dict:
    """The three seeded controls on the main registry (grid 4..9); returns the measured levels."""
    rows, grid = registries["main"], E.GRID_MAIN
    k_stars = [r["k_star"] for r in rows]

    def right(energy_fn, theta=None):
        theta = _fit_threshold(registries, energy_fn) if theta is None else theta
        return per_trace(B.table(energy_fn, rows, grid), theta, k_stars, grid)["right"].mean()

    exact = right(B.hand_energy(lambda r: r["k_star"]))
    shifted = right(B.hand_energy(lambda r: r["k_star"], shift=1), theta=0.5)  # a judge: its own step, not re-fit
    level = B.best_delay_only(k_stars, grid)
    best_switch = 5 + int(np.argmax([np.mean(np.array(k_stars) == s) for s in range(5, 10)]))
    delay_only = right(lambda r, k: float(k < best_switch), theta=0.5)
    constant = right(lambda r, k: 1.0, theta=0.5)
    assert exact == 1.0 and shifted == 0.0 and constant == 0.0, (exact, shifted, constant)
    assert level == pytest.approx(0.2) and delay_only == pytest.approx(level), (level, delay_only)
    sub = [r for r in rows if r["k_star"] in (7, 8)]
    assert B.best_delay_only([r["k_star"] for r in sub], grid) == pytest.approx(0.5)
    return {"exact": exact, "shifted": shifted, "delay_only": delay_only, "level": level}


def test_seeded_controls_hit_their_levels(registries) -> None:
    _check_seeded(registries)


def test_seeded_controls_reject_any_instead_of_all(registries) -> None:
    def lenient(energy, theta, k_stars, grid):  # "right" if the verdict is right at some delay
        out = B.per_trace(energy, theta, k_stars, grid)
        return dict(out, right=(B.verdicts(energy, theta) == B.truth(k_stars, grid)).any(axis=1))

    with pytest.raises(AssertionError):
        _check_seeded(registries, lenient)


def _check_ties(registries, per_trace=B.per_trace) -> None:
    """An energy exactly on the threshold is a failure: the exact energy with theta = 0 decides nothing."""
    rows, grid = registries["main"], E.GRID_MAIN
    energy = B.table(B.hand_energy(lambda r: r["k_star"]), rows, grid)
    assert per_trace(energy, 0.0, [r["k_star"] for r in rows], grid)["right"].mean() == 0.0


def test_ties_fail(registries) -> None:
    _check_ties(registries)


def test_ties_check_rejects_tie_counted_valid(registries) -> None:
    def tie_valid(energy, theta, k_stars, grid):  # E == theta read as valid
        return {"right": (np.where(energy <= theta, 1, 0) == B.truth(k_stars, grid)).all(axis=1)}

    with pytest.raises(AssertionError):
        _check_ties(registries, tie_valid)


def _check_bootstrap(boot=B.machine_bootstrap) -> None:
    """Machines weigh the same whatever their trace count."""
    values = np.array([1.0] * 9 + [0.0])  # machine a: 9 traces right; machine b: 1 trace wrong
    out = boot(values, ["a"] * 9 + ["b"])
    assert out["mean"] == pytest.approx(0.5) and out["machines"] == 2
    assert 0.0 <= out["low"] <= out["mean"] <= out["high"] <= 1.0


def test_bootstrap_averages_machines_first() -> None:
    _check_bootstrap()


def test_bootstrap_check_rejects_pooled_traces() -> None:
    def pooled(values, machines, n=2000, seed=0):
        return dict(B.machine_bootstrap(values, machines, n, seed), mean=float(values.mean()))

    with pytest.raises(AssertionError):
        _check_bootstrap(pooled)


def test_neighbour_pairs_split_the_two_cheats(registries) -> None:
    """Delay-only wins every same-trace pair and no same-delay pair; ignoring k does the opposite."""
    rows, grid = registries["main"], E.GRID_MAIN
    delay_only = B.neighbour_pairs(B.table(lambda r, k: -float(k), rows, grid), rows, grid)
    ignores_k = B.neighbour_pairs(B.table(lambda r, k: float(r["k_star"]), rows, grid), rows, grid)
    assert delay_only == {"same_trace": 1.0, "same_delay": 0.0}
    assert ignores_k == {"same_trace": 0.0, "same_delay": 1.0}
