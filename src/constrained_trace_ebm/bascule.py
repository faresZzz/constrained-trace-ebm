"""Jalon 1, the measures: does the verdict switch exactly where the judge switches?

Every function here reads an energy table `E[i, j]`: the energy of registry
trace i under its rule with deadline `grid[j]` (higher = more violating). A
single scalar threshold per model and seed turns it into verdicts: valid when
E < theta, wrong when E > theta, and E == theta counts as a failure
(`docs/jalon1/PROTOCOLE_JALON_1_2026-11-16.md`, « Verdict, seuil et égalités »).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

import numpy as np
import torch

from constrained_trace_ebm import option_e as E
from constrained_trace_ebm.pairs import PrefixPair


def truth(k_stars: Sequence[int], grid: Sequence[int]) -> np.ndarray:
    """The judge's verdicts 1[k >= k*], shape [traces, grid]."""
    return (np.asarray(grid)[None, :] >= np.asarray(k_stars)[:, None]).astype(int)


def verdicts(energy: np.ndarray, theta: float) -> np.ndarray:
    """1 valid, 0 wrong, -1 undecided (energy exactly on the threshold)."""
    return np.where(energy < theta, 1, np.where(energy > theta, 0, -1))


def threshold(energy: np.ndarray, labels: np.ndarray) -> float:
    """The scalar threshold with the best balanced accuracy (midpoints of the sorted energies)."""
    e, y = energy.ravel(), labels.ravel()
    values = np.unique(e)
    cuts = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2, [values[-1] + 1.0]])
    best, best_cut = -1.0, cuts[0]
    for cut in cuts:
        pred = e < cut
        score = (pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2
        if score > best:  # strictly: ties keep the lowest cut
            best, best_cut = score, cut
    return float(best_cut)


def per_trace(energy: np.ndarray, theta: float, k_stars: Sequence[int], grid: Sequence[int]) -> dict[str, np.ndarray]:
    """Per trace: switch at the right place, a single switch, and the switch delay (nan if none)."""
    v = verdicts(energy, theta)
    right = (v == truth(k_stars, grid)).all(axis=1)
    single = np.array([_single_switch(row) for row in v])
    first = np.array([grid[int(np.argmax(row == 1))] if single[i] else np.nan for i, row in enumerate(v)])
    return {"right": right, "single": single, "switch_at": first, "gap": first - np.asarray(k_stars)}


def _single_switch(row: np.ndarray) -> bool:
    """0...0 1...1 with both parts present and nothing undecided."""
    if (row == -1).any() or row[0] != 0 or row[-1] != 1:
        return False
    return int(np.sum(row[1:] != row[:-1])) == 1


def machine_bootstrap(values: np.ndarray, machines: Sequence[str], n: int = 2000, seed: int = 0) -> dict:
    """Mean over machines (each machine its own mean first) and its 95 % two-sided bootstrap interval."""
    keys = sorted(set(machines))
    means = np.array([values[np.asarray(machines) == m].mean() for m in keys])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(0, len(means), size=(n, len(means)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(means.mean()), "low": float(low), "high": float(high), "machines": len(keys)}


def best_delay_only(k_stars: Sequence[int], grid: Sequence[int]) -> float:
    """The best a verdict v(k) shared by every trace can do: the exact level of C1 on this registry."""
    t = truth(k_stars, grid)
    best = 0.0
    for v in itertools.product((0, 1), repeat=len(grid)):
        best = max(best, float((t == np.asarray(v)).all(axis=1).mean()))
    return best


def neighbour_pairs(energy: np.ndarray, rows: Sequence[dict], grid: Sequence[int]) -> dict[str, float]:
    """The two threshold-free pair tests (measure 4).

    same trace: E(k*) < E(k* - 1); same delay: under d = k*_A, trace A (k* = d) below trace B (k* = d + 1),
    same cell and horizon. Ties fail."""
    col = {k: j for j, k in enumerate(grid)}
    same_trace = [energy[i, col[r["k_star"]]] < energy[i, col[r["k_star"] - 1]]
                  for i, r in enumerate(rows) if r["k_star"] in col and r["k_star"] - 1 in col]
    groups: dict[tuple, dict[int, list[int]]] = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["cell"], r["horizon"]), {}).setdefault(r["k_star"], []).append(i)
    same_delay = [energy[a, col[k]] < energy[b, col[k]]
                  for by_k in groups.values() for k in by_k if k + 1 in by_k and k in col
                  for a in by_k[k] for b in by_k[k + 1]]
    return {"same_trace": float(np.mean(same_trace)), "same_delay": float(np.mean(same_delay))}


# ---------------------------------------------------------------------------
# Energy tables: from a model, or from a reference energy written by hand.
# ---------------------------------------------------------------------------


def table(energy_fn: Callable[[dict, int], float], rows: Sequence[dict], grid: Sequence[int]) -> np.ndarray:
    return np.array([[energy_fn(r, k) for k in grid] for r in rows], dtype=float)


def hand_energy(rows_k_star: Callable[[dict], int], shift: int = 0) -> Callable[[dict, int], float]:
    """max(0, k* - k): the energy written by hand (plateau 0 where the judge says valid).
    `shift` moves its step, for the seeded control "judge off by one"."""
    return lambda r, k: float(max(0, rows_k_star(r) + shift - k))


def model_table(model, cache, corpus, rows: Sequence[dict], grid: Sequence[int], arm: str, batch_size: int = 64) -> np.ndarray:
    """Energies of a trained model on every (trace, deadline) of a registry."""
    from constrained_trace_ebm import (
        train,  # train imports torch models; kept out of the pure measures
    )

    items = []
    for i, r in enumerate(rows):
        events = tuple(r["events"])
        for j, k in enumerate(grid):
            spec_id = E.rule_at(corpus, r["spec_id"], k)[1]
            items.append(((i, j), PrefixPair(
                parent_pair_hash=f"registry:{i}", spec_id=spec_id, fsm_hash=r["fsm_hash"], tier="registry",
                horizon=r["horizon"], regime="matched", length=len(events), positive=events, negative=events,
                positive_violation_index=None, negative_violation_index=None)))
    out = np.zeros((len(rows), len(grid)))
    model.eval()
    with torch.no_grad():
        by_length: dict[int, list] = {}
        for item in items:
            by_length.setdefault(item[1].length, []).append(item)
        for group in by_length.values():
            for start in range(0, len(group), batch_size):
                chunk = group[start:start + batch_size]
                energy = model(**train._stack(cache, [p for _, p in chunk], "positive", arm)).energy
                for ((i, j), _), e in zip(chunk, energy.tolist()):
                    out[i, j] = e
    return out


def report(energy: np.ndarray, theta: float, rows: Sequence[dict], grid: Sequence[int]) -> dict:
    """Every measure of one registry, with its breakdown and machine-bootstrap interval."""
    k_stars = [r["k_star"] for r in rows]
    machines = [r["fsm_hash"] for r in rows]
    t = per_trace(energy, theta, k_stars, grid)
    out = {"n_traces": len(rows), "right": machine_bootstrap(t["right"].astype(float), machines),
           "single": machine_bootstrap(t["single"].astype(float), machines),
           "gap": {str(g): int(c) for g, c in zip(*np.unique(np.nan_to_num(t["gap"], nan=99), return_counts=True))},
           "pairs": neighbour_pairs(energy, rows, grid), "delay_only_level": best_delay_only(k_stars, grid)}
    for name, keep in (("k_star", lambda r: r["k_star"]), ("horizon", lambda r: r["horizon"])):
        out[f"by_{name}"] = {str(v): float(t["right"][[keep(r) == v for r in rows]].mean())
                             for v in sorted({keep(r) for r in rows})}
    sub = [i for i, r in enumerate(rows) if r["k_star"] in (7, 8)]
    if sub:
        out["right_k_star_7_8"] = machine_bootstrap(t["right"][sub].astype(float), [machines[i] for i in sub])
    return out
