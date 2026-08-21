"""Tests for `constrained_trace_ebm.descriptors` (PLAN.md Rock 2, PROTOCOL.md §1.8).

Covers, in order: the composite descriptor's renaming invariance (the load-bearing
property -- without it, clustering would group state *names*, never behaviour);
each raw component's `[0,1]` range; `descriptor_distance`'s metric axioms
(symmetry, zero-on-self, triangle inequality); that a near-duplicate FSM (one edited
transition) is measurably closer than an unrelated one; the explicit demonstration
that a shared WL histogram never implies a shared `fsm_hash`; `compute_d_near`'s
nearest-rank definition, hand-verified on a vector small enough to check by hand;
`near_cluster_ids`'s within-threshold grouping and its blockwise (never `N x N`)
pairwise scan; `farthest_first`'s determinism and its `fsm_hash` tie-break; and
`allocate_splits`'s exact 120/60 totals, cluster atomicity, and cross-process
reproducibility.

All seeds below are fixed literals -- no unseeded randomness anywhere in this repo
(see `tests/test_identity.py`'s and `tests/test_generator.py`'s same convention).
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from constrained_trace_ebm import descriptors, generator, identity
from constrained_trace_ebm.fsm import FSM, arbiter, bounded_counter, handshake

_SEED = 20260808  # fixed literal seed -- matches the rest of this repo's convention

# A small pilot pool, shared across most tests below -- real scalers rather than a
# stub, computed once so every test exercises the real fit_scalers output. Kept
# deliberately small (30, not 1,800): these are unit tests, and the 1,800-root
# measurement is a separate, explicit "hors tests" verification, not part of this
# suite (see the build brief this module was written against).
_PILOT_POOL = generator.build_pilot_pool(_SEED, 30)
_SCALERS = descriptors.fit_scalers(_PILOT_POOL)
_DESCRIPTORS = [descriptors.descriptor(fsm, _SCALERS) for fsm in _PILOT_POOL]
_HASHES = [identity.fsm_hash(fsm) for fsm in _PILOT_POOL]


def _relabel_fsm(fsm: FSM, permutation: tuple[int, ...]) -> FSM:
    """`permutation[i]` is the new id of state `i`. Local to this file rather than
    imported from `tests/test_generator.py`: this repo has no `conftest.py`, so a
    cross-test import is not reliable (same note as that file's own copy)."""
    return FSM(
        n_states=fsm.n_states,
        transitions={
            (permutation[state], event): permutation[target] for (state, event), target in fsm.transitions.items()
        },
        initial=permutation[fsm.initial],
        labels={permutation[state]: labels for state, labels in fsm.labels.items()},
    )


def _fake_descriptor(x: float) -> np.ndarray:
    """A synthetic descriptor whose WL and DP components are fixed and identical
    across every call (so their sub-distance contributes exactly `0.0`), leaving
    only the structural component's first entry -- set to `x` -- free. Two such
    descriptors' composite distance therefore reduces to the exact closed form
    `abs(x - y) / (len(generator.FEATURE_NAMES) * 3)` (structural sub-distance
    `abs(x - y) / 7`, divided by 3 for the equal-weight average), letting the
    tests below hand-verify exact numbers instead of trusting the full pipeline.
    """
    structural = np.zeros(len(generator.FEATURE_NAMES))
    structural[0] = x
    wl = {r: Counter({"c": 1}) for r in range(descriptors.WL_ROUNDS)}
    dp = np.zeros(len(descriptors.DP_HORIZONS) * 13)
    return np.array([structural, wl, dp], dtype=object)


# ---------------------------------------------------------------------------
# The load-bearing invariant: descriptor is invariant under state relabelling.
# ---------------------------------------------------------------------------


def test_descriptor_invariant_under_relabelling() -> None:
    """A permuted-state-id copy of an FSM must yield the identical descriptor:
    otherwise near-duplicate clustering would group state *names*, not FSM
    behaviour -- exactly the bug this module exists to prevent (module
    docstring)."""
    fsm = bounded_counter(n=5, k=4).fsm
    permutation = tuple(reversed(range(fsm.n_states)))  # a real derangement here
    relabelled = _relabel_fsm(fsm, permutation)

    original = descriptors.descriptor(fsm, _SCALERS)
    permuted = descriptors.descriptor(relabelled, _SCALERS)

    assert np.allclose(original[0], permuted[0])
    assert original[1] == permuted[1]  # WL histograms: exact dict equality
    assert np.allclose(original[2], permuted[2])
    assert descriptors.descriptor_distance(original, permuted) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Each raw component lies in [0,1].
# ---------------------------------------------------------------------------


def test_structural_component_in_unit_range() -> None:
    for fsm in _PILOT_POOL:
        values = descriptors.structural_component(fsm, _SCALERS)
        assert values.shape == (len(generator.FEATURE_NAMES),)
        assert np.all(values >= 0.0) and np.all(values <= 1.0)


def test_dp_profile_in_unit_range() -> None:
    """Every entry of `dp_profile` is a probability mass, so every entry must
    land in `[0,1]` -- see the function's own docstring for why this is
    provably true, not just empirically observed."""
    for fsm in _PILOT_POOL[:10]:
        profile = descriptors.dp_profile(fsm)
        assert profile.shape == (len(descriptors.DP_HORIZONS) * 13,)
        assert np.all(profile >= -1e-12) and np.all(profile <= 1.0 + 1e-12)


# ---------------------------------------------------------------------------
# descriptor_distance is a metric.
# ---------------------------------------------------------------------------


def test_descriptor_distance_zero_on_self() -> None:
    for d in _DESCRIPTORS[:10]:
        assert descriptors.descriptor_distance(d, d) == pytest.approx(0.0, abs=1e-12)


def test_descriptor_distance_symmetric() -> None:
    for a, b in zip(_DESCRIPTORS[:8], _DESCRIPTORS[8:16]):
        assert descriptors.descriptor_distance(a, b) == pytest.approx(descriptors.descriptor_distance(b, a))


def test_descriptor_distance_triangle_inequality() -> None:
    """`d(a, c) <= d(a, b) + d(b, c)` on a sample of triples drawn from the pilot
    pool -- each per-component sub-distance is an `L1`-derived metric, and a
    positive equal-weight average of metrics is again a metric, so this must
    hold exactly (up to floating-point slack), not just approximately."""
    sample = _DESCRIPTORS[:12]
    for i in range(len(sample) - 2):
        a, b, c = sample[i], sample[i + 1], sample[i + 2]
        d_ac = descriptors.descriptor_distance(a, c)
        d_ab = descriptors.descriptor_distance(a, b)
        d_bc = descriptors.descriptor_distance(b, c)
        assert d_ac <= d_ab + d_bc + 1e-9


# ---------------------------------------------------------------------------
# Near-duplicates are measurably closer than unrelated FSMs.
# ---------------------------------------------------------------------------


def test_near_duplicate_fsm_closer_than_random() -> None:
    """A `bounded_counter` FSM with exactly one transition target edited must be
    closer, under `descriptor_distance`, than several structurally unrelated
    FSMs (a different family entirely, plus ten pilot-pool draws)."""
    base = bounded_counter(n=5, k=4).fsm
    draining = 6  # n=5 -> error=5, draining=n+1=6 (fsm.py's bounded_counter layout)
    assert (draining, "tick") in base.transitions
    edited = dict(base.transitions)
    edited[(draining, "tick")] = 1  # was 0 -- one edge changed, nothing else
    near_duplicate = dataclasses.replace(base, transitions=edited)

    d_base = descriptors.descriptor(base, _SCALERS)
    d_near = descriptors.descriptor(near_duplicate, _SCALERS)
    near_distance = descriptors.descriptor_distance(d_base, d_near)

    unrelated = [arbiter(n_clients=2, k=4).fsm, arbiter(n_clients=1, k=4).fsm, handshake(k=4).fsm]
    unrelated += _PILOT_POOL[:10]
    unrelated_distances = [
        descriptors.descriptor_distance(d_base, descriptors.descriptor(fsm, _SCALERS)) for fsm in unrelated
    ]

    assert near_distance < min(unrelated_distances)


# ---------------------------------------------------------------------------
# WL is a similarity feature, never an identity oracle.
# ---------------------------------------------------------------------------


def test_wl_not_an_identity_oracle() -> None:
    """Two non-isomorphic, 3-state FSMs -- a 3-cycle and a 2-edge star, over the
    same three distinct labels so no state is Moore-mergeable in either one --
    share an identical round-0 WL histogram (round 0 only ever sees raw labels,
    never topology) while their `fsm_hash` values differ. This is not a
    contrived corner case: it is WL's actual, documented weak point (module
    docstring, `wl_histogram`'s docstring) -- histogram equality never implies
    identity, `fsm_hash` is what decides identity, always. (A collision at a
    *later* round was not found for a fixture this small; round 0 is enough to
    prove the point the test exists to make, so this is reported honestly
    rather than manufactured.)
    """
    labels = {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"full"})}
    cycle = FSM(
        n_states=3,
        transitions={(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 0},
        initial=0,
        labels=labels,
    )
    star = FSM(
        n_states=3,
        transitions={(0, "tick"): 1, (0, "req0"): 2},
        initial=0,
        labels=labels,
    )

    # Neither FSM merges any state under Moore minimisation (three distinct
    # labels keep every state in its own initial partition block forever) --
    # a precondition this test relies on, asserted rather than assumed.
    assert identity.minimal_state_count(cycle) == 3
    assert identity.minimal_state_count(star) == 3

    hist_cycle = descriptors.wl_histogram(cycle)
    hist_star = descriptors.wl_histogram(star)
    assert hist_cycle[0] == hist_star[0]
    assert identity.fsm_hash(cycle) != identity.fsm_hash(star)


# ---------------------------------------------------------------------------
# compute_d_near / nn_percentiles: nearest-rank definition, hand-verified.
# ---------------------------------------------------------------------------


def test_compute_d_near_rank_definition_hand_computed() -> None:
    """Five synthetic descriptors at structural-feature positions
    `[0, 1, 3, 6, 10]`; with `_fake_descriptor`'s closed form
    `distance(x, y) = abs(x - y) / 21`, the nearest-neighbour distances are, by
    hand: `x=0 -> 1/21` (nearest is `x=1`), `x=1 -> 1/21`, `x=3 -> 2/21`
    (nearest is `x=1`), `x=6 -> 3/21` (nearest is `x=3`), `x=10 -> 4/21`
    (nearest is `x=6`). Sorted ascending: `[1/21, 1/21, 2/21, 3/21, 4/21]`.
    With `n=5`: rank(0.05) = max(1, ceil(0.25)) = 1 -> `1/21`; rank(0.50) =
    max(1, ceil(2.5)) = 3 -> `2/21`; rank(0.95) = max(1, ceil(4.75)) = 5 ->
    `4/21` -- not `numpy.percentile`'s interpolated values.
    """
    xs = [0.0, 1.0, 3.0, 6.0, 10.0]
    descs = np.array([_fake_descriptor(x) for x in xs], dtype=object)

    d_near = descriptors.compute_d_near(descs)
    assert d_near == pytest.approx(1.0 / 21.0)

    percentiles = descriptors.nn_percentiles(descs)
    assert percentiles["p5"] == pytest.approx(1.0 / 21.0)
    assert percentiles["p50"] == pytest.approx(2.0 / 21.0)
    assert percentiles["p95"] == pytest.approx(4.0 / 21.0)


# ---------------------------------------------------------------------------
# near_cluster_ids: within-threshold grouping, blockwise scan.
# ---------------------------------------------------------------------------


def test_near_cluster_ids_groups_within_threshold() -> None:
    """Two descriptors at distance `<= d_near` must land in the same cluster; a
    third, far away, must not."""
    xs = [0.0, 0.5, 100.0]  # distances: (0,1)=0.5/21, (0,2)=100/21, (1,2)=99.5/21
    descs = np.array([_fake_descriptor(x) for x in xs], dtype=object)
    hashes = ["h0", "h1", "h2"]
    d_near = 0.5 / 21.0 + 1e-9  # just above the (0,1) distance, well below the rest

    cluster_ids = descriptors.near_cluster_ids(descs, hashes, d_near)
    assert cluster_ids[0] == cluster_ids[1]
    assert cluster_ids[0] != cluster_ids[2]


def test_near_cluster_ids_scans_each_pair_exactly_once() -> None:
    """The blockwise scan (`_iter_pairs_blockwise`) must call `descriptor_distance`
    exactly `n * (n - 1) / 2` times -- once per unordered pair, upper-triangular,
    never `n * (n - 1)` (both orders) and never `n**2` (self-pairs included),
    which is what "no N x N matrix is materialised" cashes out to functionally:
    every pair is visited once, nothing is stored beyond one running scalar per
    row (`nn`/union-find parent), and `_NEAR_BLOCK_SIZE` (a small fixed literal)
    is what bounds the block bookkeeping this scan walks in.
    """
    assert 1 <= descriptors._NEAR_BLOCK_SIZE <= 1000

    n = 25
    descs = np.array([_fake_descriptor(float(i)) for i in range(n)], dtype=object)
    hashes = [f"h{i:03d}" for i in range(n)]

    calls = 0
    original = descriptors.descriptor_distance

    def _counting_distance(a: np.ndarray, b: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return original(a, b)

    descriptors.descriptor_distance = _counting_distance
    try:
        descriptors.near_cluster_ids(descs, hashes, d_near=0.01)
    finally:
        descriptors.descriptor_distance = original

    assert calls == n * (n - 1) // 2


# ---------------------------------------------------------------------------
# farthest_first: determinism, fsm_hash tie-break.
# ---------------------------------------------------------------------------


def test_farthest_first_deterministic() -> None:
    a = descriptors.farthest_first(np.array(_DESCRIPTORS, dtype=object), 6, _HASHES)
    b = descriptors.farthest_first(np.array(_DESCRIPTORS, dtype=object), 6, _HASHES)
    assert a == b


def test_farthest_first_tie_break_by_fsm_hash() -> None:
    """Three points: `"a"` at `x=0`, `"b"` at `x=10`, `"c"` at `x=-10` -- `"b"`
    and `"c"` are exactly equidistant (`10/21`) from the first-chosen centre
    `"a"` (smallest hash), a real tie the traversal must break by the smaller
    `fsm_hash`: `"b"` < `"c"`, so `"b"` must be picked second, not `"c"`."""
    xs = [0.0, 10.0, -10.0]
    hashes = ["a", "b", "c"]
    descs = np.array([_fake_descriptor(x) for x in xs], dtype=object)

    chosen = descriptors.farthest_first(descs, k=2, fsm_hashes=hashes)
    assert chosen[0] == 0  # "a": smallest hash, no reference distance yet
    assert chosen[1] == 1  # "b": tie with "c" at distance 10/21, "b" < "c" wins


# ---------------------------------------------------------------------------
# allocate_splits: exact 120/60 totals, cluster atomicity, reproducibility.
# ---------------------------------------------------------------------------


def test_allocate_splits_exact_totals_singleton_clusters() -> None:
    """The pipeline's steady-state input: 180 singleton (one-`fsm_hash`)
    clusters -- must split into exactly 120 train / 60 test_structural."""
    cluster_ids = list(range(180))
    fsm_hashes = [f"fsm{i:04d}" for i in range(180)]

    assignment = descriptors.allocate_splits(cluster_ids, fsm_hashes, descriptors.NEAR_CLUSTER_SEED)

    counts = Counter(assignment.values())
    assert counts["train"] == descriptors.TRAIN_FSM_COUNT == 120
    assert counts["test_structural"] == descriptors.TEST_STRUCTURAL_FSM_COUNT == 60
    assert set(assignment) == set(range(180))


def test_allocate_splits_cluster_atomicity() -> None:
    """170 singleton clusters plus one 10-member cluster (180 fsm_hashes total,
    171 distinct cluster ids): every member of the 10-cluster must land in the
    *same* split, and totals must still be exact 120/60."""
    cluster_ids = list(range(170)) + [170] * 10
    fsm_hashes = [f"fsm{i:04d}" for i in range(180)]

    assignment = descriptors.allocate_splits(cluster_ids, fsm_hashes, descriptors.NEAR_CLUSTER_SEED)

    counts = Counter(assignment.values())
    assert counts["train"] == 120
    assert counts["test_structural"] == 60

    big_cluster_splits = {assignment[i] for i in range(170, 180)}
    assert len(big_cluster_splits) == 1  # never split across train/test_structural


def test_allocate_splits_reproducible_across_processes() -> None:
    """The same `cluster_ids`/`fsm_hashes`/seed must yield the same split
    assignment in a *separate* Python process with a *different*
    `PYTHONHASHSEED` -- `split_ordering_key` is `sha256`-based, not Python's
    built-in (hash-seed-dependent) `hash()`, and this is the property that
    guarantee actually depends on; same convention as
    `tests/test_generator.py`'s `generate_roots` cross-process check."""
    script = (
        "from constrained_trace_ebm import descriptors\n"
        "cluster_ids = list(range(180))\n"
        "fsm_hashes = [f'fsm{i:04d}' for i in range(180)]\n"
        "assignment = descriptors.allocate_splits(cluster_ids, fsm_hashes, descriptors.NEAR_CLUSTER_SEED)\n"
        "print('|'.join(assignment[i] for i in range(180)))\n"
    )

    def run_with_hashseed(value: str) -> str:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = value
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            cwd=str(Path(__file__).resolve().parent.parent),
            timeout=60,
        )
        assert completed.returncode == 0, f"subprocess (PYTHONHASHSEED={value}) failed: {completed.stderr}"
        return completed.stdout.strip()

    out_1 = run_with_hashseed("1")
    out_2 = run_with_hashseed("2")
    assert out_1 == out_2
    assert out_1 != ""


# ---------------------------------------------------------------------------
# descriptor_provenance: the fields the corpus manifest depends on.
# ---------------------------------------------------------------------------


def test_descriptor_provenance_fields() -> None:
    provenance = descriptors.descriptor_provenance(_SCALERS)
    for key in (
        "networkx_version",
        "scipy_version",
        "wl_rounds",
        "dp_horizons",
        "weights",
        "d_near_rule",
        "near_cluster_seed",
        "scalers_hash",
    ):
        assert key in provenance
        assert isinstance(provenance[key], str) and provenance[key] != ""
    assert provenance["wl_rounds"] == str(descriptors.WL_ROUNDS)
    assert provenance["near_cluster_seed"] == descriptors.NEAR_CLUSTER_SEED
