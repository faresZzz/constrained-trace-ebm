"""Jalon 1, the measures: does the verdict switch exactly where the judge switches?

Every function here reads an energy table `E[i, j]`: the energy of registry
trace i under its rule with deadline `grid[j]` (higher = more violating). A
single scalar threshold per model and seed turns it into verdicts: valid when
E < theta, wrong when E > theta, and E == theta counts as a failure
(`docs/jalon1/PROTOCOLE_JALON_1_2026-11-16.md`, « Verdict, seuil et égalités »).
"""

from __future__ import annotations

import hashlib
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
    """The scalar threshold with the best balanced accuracy (midpoints of the sorted energies).

    Valid when E < cut. Ties between cuts keep the lowest one. Sorted counts, O(n log n): the fit
    registry has about 160 000 (trace, deadline) energies."""
    e, y = energy.ravel(), labels.ravel()
    values = np.unique(e)
    cuts = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2, [values[-1] + 1.0]])
    pos, neg = np.sort(e[y == 1]), np.sort(e[y == 0])
    valid_below = np.searchsorted(pos, cuts, side="left") / len(pos)  # positives with E < cut
    wrong_above = (len(neg) - np.searchsorted(neg, cuts, side="left")) / len(neg)  # negatives with E >= cut
    return float(cuts[int(np.argmax((valid_below + wrong_above) / 2))])  # argmax: first, i.e. lowest cut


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


def delay_only_right(k_stars: Sequence[int], grid: Sequence[int]) -> np.ndarray:
    """Per trace, is the best shared verdict right? Its mean is `best_delay_only`; kept per trace for
    the paired comparison M - C1 (same traces, same machine draws)."""
    t = truth(k_stars, grid)
    best = max(itertools.product((0, 1), repeat=len(grid)), key=lambda v: (t == np.asarray(v)).all(axis=1).mean())
    return (t == np.asarray(best)).all(axis=1)


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Mann-Whitney AUROC, "invalid" scored by the energy: P(E_neg > E_pos) + 0.5 P(tie)."""
    p, n = np.sort(np.asarray(pos, float)), np.asarray(neg, float)
    below, upto = np.searchsorted(p, n, side="left"), np.searchsorted(p, n, side="right")
    return float((below + 0.5 * (upto - below)).sum() / (len(p) * len(n)))


# ---------------------------------------------------------------------------
# Three seeds, then the gate (protocol, « L'analyse » and « La porte »).
# ---------------------------------------------------------------------------

GATE_ALL, GATE_7_8 = 1 / 5, 1 / 2  # D2-bis: lower bounds on dev, main registry


def seed_mean(rights: Sequence[Sequence[bool]]) -> np.ndarray:
    """Per trace, the share of seeds that place the switch right: each machine then averages these."""
    rights = np.asarray(rights, dtype=float)
    if rights.ndim != 2:
        raise ValueError("seed_mean: one row of per-trace results per seed")
    return rights.mean(axis=0)


def combined(rights: Sequence[Sequence[bool]], rows: Sequence[dict]) -> dict:
    """One arm on one registry: seeds averaged per trace, machine-bootstrap intervals, seeds one by one."""
    machines = [r["fsm_hash"] for r in rows]
    values = seed_mean(rights)
    sub = [i for i, r in enumerate(rows) if r["k_star"] in (7, 8)]
    out = {"right": machine_bootstrap(values, machines),
           "per_seed": [float(np.mean(x)) for x in rights], "n_seeds": len(rights)}
    if sub:
        out["right_k_star_7_8"] = machine_bootstrap(values[sub], [machines[i] for i in sub])
    return out


def paired(a: Sequence[float], b: Sequence[float], rows: Sequence[dict]) -> dict:
    """A - B on the same traces: the machine draws are shared, so each machine's difference is bootstrapped."""
    return machine_bootstrap(np.asarray(a, float) - np.asarray(b, float), [r["fsm_hash"] for r in rows])


def gate(main: dict) -> dict:
    """D2-bis on the main registry of dev: lower bound > 1/5 on every trace and > 1/2 on k* 7 or 8."""
    low_all, low_78 = main["right"]["low"], main["right_k_star_7_8"]["low"]
    return {"low_all": low_all, "low_k_star_7_8": low_78,
            "passes": bool(low_all > GATE_ALL and low_78 > GATE_7_8)}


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


def registry_key(row: dict) -> str:
    """The cache key of a registry trace. `FeatureCache` keys state marginals by this name alone, so it
    must name the machine and the events: a row index would collide between registries (fit, then dev)."""
    return "registry:" + hashlib.sha256("|".join([row["fsm_hash"], *row["events"]]).encode()).hexdigest()[:16]


def registry_items(corpus, rows: Sequence[dict], grid: Sequence[int]) -> list[tuple[tuple[int, int], PrefixPair]]:
    """Every (trace, deadline) cell of a registry as a one-sided pair (the trace under its rule at deadline k),
    keyed by its place (i, j) in the energy table."""
    items = []
    for i, r in enumerate(rows):
        events = tuple(r["events"])
        for j, k in enumerate(grid):
            spec_id = E.rule_at(corpus, r["spec_id"], k)[1]
            items.append(((i, j), PrefixPair(
                parent_pair_hash=registry_key(r), spec_id=spec_id, fsm_hash=r["fsm_hash"], tier="registry",
                horizon=r["horizon"], regime="matched", length=len(events), positive=events, negative=events,
                positive_violation_index=None, negative_violation_index=None)))
    return items


def model_table(model, cache, corpus, rows: Sequence[dict], grid: Sequence[int], arm: str, batch_size: int = 64,
                part: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Energies of a trained model on every (trace, deadline) of a registry.

    `part = (index, count)` computes only the batches whose number is `index` modulo `count` and leaves NaN
    elsewhere: the batches are cut exactly as in one piece, so the parts hold the same energies, and
    `merge_parts` puts them back together (several processes share one evaluation)."""
    from constrained_trace_ebm import (
        train,  # train imports torch models; kept out of the pure measures
    )

    items = registry_items(corpus, rows, grid)
    index, count = part
    out = np.full((len(rows), len(grid)), np.nan)
    model.eval()
    with torch.no_grad():
        by_length: dict[int, list] = {}
        for item in items:
            by_length.setdefault(item[1].length, []).append(item)
        chunks = [group[start:start + batch_size] for group in by_length.values()
                  for start in range(0, len(group), batch_size)]
        for chunk in chunks[index::count]:
            energy = model(**train.on_device(model, train._stack(cache, [p for _, p in chunk], "positive", arm))).energy
            for ((i, j), _), e in zip(chunk, energy.tolist()):
                out[i, j] = e
    return out


def merge_parts(parts: Sequence[np.ndarray]) -> np.ndarray:
    """The tables of `model_table`'s parts as one: every cell filled by exactly one part."""
    filled = np.stack([~np.isnan(p) for p in parts])
    if not (filled.sum(axis=0) == 1).all():
        raise ValueError(f"merge_parts: {int((filled.sum(axis=0) == 0).sum())} cells missing, "
                         f"{int((filled.sum(axis=0) > 1).sum())} filled twice")
    return np.nansum(np.stack(parts), axis=0)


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
