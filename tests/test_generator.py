"""Tests for `constrained_trace_ebm.generator` (PLAN.md Rock 2, révision 8).

Covers, in order: `structural_features`'s determinism and relabelling
invariance; `sample_root`'s per-call contract (validity, reachability, exact
stratum match, reach-target non-vacuity); D6 "non-private labels" (the
certified-goal gadget's label construction -- C_A/C_B/G's size and
distinctness, the leurre, non-privacy condition (4), and its own
`NonPrivateLabelsExhausted` rejection reason); the certified-goal gadget's
BFS helpers on a hand-built example and its all-or-nothing presence
below/above `GADGET_MIN_STATES`; `generate_roots`'s hard rules (no silent
reassignment, every accepted root's gadget re-verified, pilot-derived
marginal quotas never a cartesian product) and its hard abandon (including
that it names the starved `(feature, bin)`); cross-process reproducibility;
and the acceptance rate against the old rejection-sampling pipeline's
measured 0.236% (measured directly against `sample_root`, not through
`generate_roots` -- see that test's own docstring for why, and for D6's
measured effect on `generate_roots`'s corpus-level throughput).

A T2 witness-position spread guard was tried here too and removed as a
measured negative result -- see `generator.py`'s module docstring for the
full writeup; no test in this file references it anymore.

All seeds below are fixed literals -- no unseeded randomness anywhere in this
repo (see `tests/test_identity.py`'s same convention).
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from constrained_trace_ebm import generator, identity, validate
from constrained_trace_ebm.fsm import EVENTS, FSM, bounded_counter

_SEED = 20260807  # fixed literal seed -- matches tests/test_identity.py's convention

# A small pilot pool, shared across most tests below: real bin edges and real
# bin shares rather than the bootstrapping _NEUTRAL_BIN_EDGES, computed once
# so every test exercises the real pilot_bin_edges/pilot_bin_shares output,
# not a stub. Built under the *default* (unrestricted) _STRATA = 4..10.
_PILOT_POOL = generator.build_pilot_pool(_SEED, 100)
_BIN_EDGES = generator.pilot_bin_edges(_PILOT_POOL)
_BIN_SHARES = generator.pilot_bin_shares(_PILOT_POOL, _BIN_EDGES)

# Strata that can structurally carry the certified-goal gadget at all
# (n_states >= GADGET_MIN_STATES == 7). Originally needed because the
# default `_STRATA` was 4..10 and generate_roots could never return for it
# (strata 4/5/6 are below the gadget floor and get "no_goal_gadget" on every
# single candidate -- verified directly, see
# test_small_strata_never_carry_the_gadget). As of decision D4
# (generator.py, 2026-08-08) the module's own default `_STRATA` is already
# `(GADGET_MIN_STATES, .., MAX_STATES)` == (7, 8, 9, 10), so `_feasible_bin_setup`'s
# monkeypatch below is now a no-op against that default -- kept anyway so
# these tests stay correct (and explicit about the requirement) even if a
# future change moves `_STRATA` again, rather than silently relying on
# today's default.
_FEASIBLE_STRATA = tuple(s for s in range(generator.GADGET_MIN_STATES, 11))  # (7, 8, 9, 10)


def _feasible_bin_setup(monkeypatch, pool_size: int = 100) -> tuple[dict, dict]:
    """Monkeypatch `generator._STRATA` to `_FEASIBLE_STRATA` for the duration
    of one test (a no-op today, see the comment above), and build
    bin_edges/bin_shares from a pilot pool drawn under that same
    restriction -- never the module-level `_BIN_EDGES`/`_BIN_SHARES` here,
    even though they now happen to already match: a pilot pool built under a
    *different* `_STRATA` than the one `generate_roots` is actually run
    against measurably mismatches (verified directly, pre-D4: it concentrated
    nearly every candidate into one bin for `minimal_states`/`n_scc`/
    `max_scc_size`, all three correlating with raw state count, and drove
    generate_roots to HARD_ABANDON_CANDIDATES via `"bin_full"`), so tying the
    two together explicitly here is the correctness property worth keeping,
    not just today's convenient coincidence.
    """
    monkeypatch.setattr(generator, "_STRATA", _FEASIBLE_STRATA)
    pool = generator.build_pilot_pool(_SEED, pool_size)
    edges = generator.pilot_bin_edges(pool)
    shares = generator.pilot_bin_shares(pool, edges)
    return edges, shares


def _relabel_fsm(fsm: FSM, permutation: tuple[int, ...]) -> FSM:
    """`permutation[i]` is the new id of state `i`. Local to this file rather
    than imported from `tests/test_identity.py`: this repo has no
    `conftest.py`, so a cross-test import is not reliable (same note as
    `tests/test_identity.py`'s own copy of this helper)."""
    return FSM(
        n_states=fsm.n_states,
        transitions={
            (permutation[state], event): permutation[target] for (state, event), target in fsm.transitions.items()
        },
        initial=permutation[fsm.initial],
        labels={permutation[state]: labels for state, labels in fsm.labels.items()},
    )


# ---------------------------------------------------------------------------
# structural_features: determinism and relabelling invariance.
# ---------------------------------------------------------------------------


def test_structural_features_deterministic_between_calls() -> None:
    """Two calls on the same FSM must return identical dicts. If this breaks,
    `structural_features` has picked up nondeterminism from dict/set
    iteration order or from igraph internals -- and every downstream tertile
    bin becomes a coin flip."""
    fsm = bounded_counter(n=5, k=4).fsm
    first = generator.structural_features(fsm)
    second = generator.structural_features(fsm)
    assert first == second


def test_structural_features_invariant_under_relabelling() -> None:
    """A relabelled copy of the same underlying automaton must produce the
    same feature dict. Every feature is a graph-isomorphism invariant (see
    `structural_features`'s docstring), so this must hold even though
    `identity.minimal_fsm` may assign the two inputs different internal
    state numbers. If this breaks, a corpus built from differently-labelled
    but structurally identical roots would land in different tertile bins
    for no structural reason."""
    fsm = bounded_counter(n=6, k=5).fsm
    permutation = tuple(reversed(range(fsm.n_states)))
    relabelled = _relabel_fsm(fsm, permutation)
    assert generator.structural_features(fsm) == generator.structural_features(relabelled)


# ---------------------------------------------------------------------------
# sample_root: per-call contract.
# ---------------------------------------------------------------------------


def test_sample_root_validates_and_is_reachable() -> None:
    """Every non-None Root's FSM from sample_root must pass validate_fsm and
    have every declared state reachable from the initial state --
    reachability is supposed to be true by construction (the backbone/gadget
    steps), not a filtered property, so a failure here means construction
    itself is broken."""
    rng = random.Random(_SEED)
    for target_size in range(4, 11):
        root = generator.sample_root(rng, target_size, _BIN_EDGES)
        assert root is not None, f"sample_root returned None for target_size={target_size}"
        validate.validate_fsm(root.fsm)  # raises on failure
        assert identity.reachable_states(root.fsm) == frozenset(range(root.fsm.n_states))


def test_sample_root_minimal_state_count_matches_target_when_not_none() -> None:
    """When sample_root succeeds, the *raw* FSM it builds has exactly
    `target_size` states by construction; this checks the (weaker, allowed to
    fail sometimes) property that minimisation often preserves that count --
    a systematic failure here would mean generate_roots's `"wrong_stratum"`
    rejection rate is close to 100%, not an occasional miss."""
    rng = random.Random(_SEED + 1)
    matches = 0
    total = 0
    for _ in range(30):
        for target_size in range(4, 11):
            root = generator.sample_root(rng, target_size, _BIN_EDGES)
            if root is None:
                continue
            total += 1
            if identity.minimal_state_count(root.fsm) == target_size:
                matches += 1
    assert total > 0
    # Not required to be 100% (that is exactly what RULE DURE 1 in
    # generate_roots handles), but a construction that essentially never hits
    # its target would make the whole stratification scheme pointless.
    rate = matches / total
    assert rate > 0.5, f"minimal_state_count matched target_size in only {matches}/{total} = {rate:.1%} of draws"


def test_sample_root_reach_target_not_in_initial_label() -> None:
    """The proposition sample_root reserves as a future Reach target must
    never already hold at the initial state, or a goal built on it would be
    vacuously satisfied at step 0 -- checked indirectly: since sample_root
    does not expose which proposition it picked (below GADGET_MIN_STATES) or
    exposes it only as `goal_state` (at/above), this instead asserts the
    documented consequence that must always hold as a result -- at least one
    non-initial state's label contains a proposition absent from the
    initial state's label, for every successfully constructed root."""
    rng = random.Random(_SEED + 2)
    checked = 0
    for _ in range(20):
        for target_size in range(4, 11):
            try:
                root = generator.sample_root(rng, target_size, _BIN_EDGES)
            except generator.NonPrivateLabelsExhausted:
                continue  # D6's own bounded-retry rejection, not this test's concern
            if root is None or root.fsm.n_states < 2:
                continue
            checked += 1
            fsm = root.fsm
            initial_label = fsm.labels.get(fsm.initial, frozenset())
            non_initial_props: set[str] = set()
            for state in range(fsm.n_states):
                if state != fsm.initial:
                    non_initial_props |= fsm.labels.get(state, frozenset())
            assert not non_initial_props <= initial_label, (
                f"target_size={target_size}: every non-initial proposition is already in the "
                f"initial state's label {initial_label!r} -- no possible Reach target is non-vacuous"
            )
    assert checked > 0


# ---------------------------------------------------------------------------
# D6 "non-private labels" (2026-09-08): the certified-goal gadget's label
# construction (sample_root step 0), replacing the old reserved-singleton
# scheme. C_A/C_B/G are labels[p1]/labels[p2]/labels[goal_state]; the leurre
# is found structurally below, since sample_root does not expose which state
# it picked. Two properties from the D6 contract are already covered
# end-to-end, unaffected by this label change, by existing tests further
# down and are not duplicated here: the gadget's topology
# (test_generate_roots_accepted_roots_all_carry_a_verified_gadget) and
# returned-root minimality (test_generate_roots_returns_only_minimal_roots).
# ---------------------------------------------------------------------------


def _gadget_root(rng: random.Random, target_size: int) -> generator.Root:
    """One gadget-bearing Root for `target_size` (>= GADGET_MIN_STATES),
    re-drawing on `NonPrivateLabelsExhausted` -- D6's own bounded-retry
    rejection (measured ~1% of attempts at this stratum, see
    `test_sample_root_acceptance_rate_beats_old_pipeline`), not a
    construction bug, so tests that need *a* root don't fail on it."""
    while True:
        try:
            root = generator.sample_root(rng, target_size, _BIN_EDGES)
        except generator.NonPrivateLabelsExhausted:
            continue
        if root is not None:
            return root


def test_d6_certified_conjunctions_size_two_and_distinct() -> None:
    """C_A = labels[p1], C_B = labels[p2], G = labels[goal_state]: each is a
    size-2 subset of ATOMIC_PROPS, and the three are pairwise distinct as
    *sets* -- atom overlap between them is explicitly permitted by D6, only
    the three conjunctions themselves must differ."""
    rng = random.Random(_SEED + 10)
    for _ in range(15):
        for target_size in _FEASIBLE_STRATA:
            root = _gadget_root(rng, target_size)
            c_a = root.fsm.labels[root.p1]
            c_b = root.fsm.labels[root.p2]
            g_ = root.fsm.labels[root.goal_state]
            assert len(c_a) == 2 and len(c_b) == 2 and len(g_) == 2
            assert len({c_a, c_b, g_}) == 3, f"C_A={c_a}, C_B={c_b}, G={g_} not pairwise distinct"


def test_d6_decoy_state_exists_outside_gadget() -> None:
    """At least one state outside {p1, p2, goal_state} carries a size-2
    label distinct from C_A/C_B/G -- the leurre from step (2). `sample_root`
    does not expose which state was picked, so it is found structurally."""
    rng = random.Random(_SEED + 11)
    for _ in range(15):
        for target_size in _FEASIBLE_STRATA:
            root = _gadget_root(rng, target_size)
            fsm = root.fsm
            certified = {fsm.labels[root.p1], fsm.labels[root.p2], fsm.labels[root.goal_state]}
            other_states = [s for s in range(fsm.n_states) if s not in (root.p1, root.p2, root.goal_state)]
            decoys = [
                s for s in other_states if len(fsm.labels.get(s, frozenset())) == 2 and fsm.labels[s] not in certified
            ]
            assert decoys, f"target_size={target_size}: no size-2, non-certified label among {other_states}"


def test_d6_other_states_never_carry_a_certified_conjunction() -> None:
    """Every state outside {p1, p2, goal_state} -- state 0 included -- draws
    from a pool that excludes C_A, C_B, G, and the leurre's own conjunction,
    so none of them can equal any of the four reserved labels, and none
    exceeds size 2, by construction."""
    rng = random.Random(_SEED + 12)
    for _ in range(15):
        for target_size in _FEASIBLE_STRATA:
            root = _gadget_root(rng, target_size)
            fsm = root.fsm
            certified = {fsm.labels[root.p1], fsm.labels[root.p2], fsm.labels[root.goal_state]}
            other_states = [s for s in range(fsm.n_states) if s not in (root.p1, root.p2, root.goal_state)]
            for s in other_states:
                label = fsm.labels.get(s, frozenset())
                assert len(label) <= 2, f"target_size={target_size}: state {s} label {label!r} exceeds size 2"
                assert label not in certified, f"target_size={target_size}: state {s} carries a certified conjunction"


def test_d6_each_certified_conjunction_carried_by_exactly_one_state() -> None:
    """C_A, C_B, and G are each carried by exactly one state in the whole
    FSM, and the leurre's own conjunction is uniquely carried too --
    guaranteed by step (3)'s fill pool excluding all four exact sets from
    every *other* state's draw. The leurre's identity is not exposed by
    `sample_root`, and two *ordinary* filler states coincidentally drawing
    the same (non-reserved) value from the 18-subset pool is allowed by D6
    and not itself a violation -- so the leurre is found here as *a*
    size-2, non-certified conjunction that is uniquely carried, rather than
    assumed to be whichever one is found first."""
    rng = random.Random(_SEED + 13)
    for _ in range(15):
        for target_size in _FEASIBLE_STRATA:
            root = _gadget_root(rng, target_size)
            fsm = root.fsm
            c_a, c_b, g_ = fsm.labels[root.p1], fsm.labels[root.p2], fsm.labels[root.goal_state]
            for conjunction in (c_a, c_b, g_):
                carriers = [s for s in range(fsm.n_states) if fsm.labels.get(s, frozenset()) == conjunction]
                assert len(carriers) == 1, (
                    f"target_size={target_size}: {conjunction!r} carried by {carriers}, not exactly one state"
                )
            certified = {c_a, c_b, g_}
            other_states = [s for s in range(fsm.n_states) if s not in (root.p1, root.p2, root.goal_state)]
            size_two_others = Counter(
                fsm.labels[s]
                for s in other_states
                if len(fsm.labels.get(s, frozenset())) == 2 and fsm.labels[s] not in certified
            )
            assert any(count == 1 for count in size_two_others.values()), (
                f"target_size={target_size}: no uniquely-carried size-2 label outside the gadget trio "
                f"(candidates: {dict(size_two_others)}) -- the leurre must be unique"
            )


def test_d6_condition_four_every_certified_atom_surfaces_outside_gadget() -> None:
    """Every atom of C_A/C_B/G appears on at least one state outside {p1,
    p2, goal_state} -- D6's non-privacy condition (4), the whole point of
    this construction: the leurre and state 0 count."""
    rng = random.Random(_SEED + 14)
    for _ in range(15):
        for target_size in _FEASIBLE_STRATA:
            root = _gadget_root(rng, target_size)
            fsm = root.fsm
            certified_atoms = fsm.labels[root.p1] | fsm.labels[root.p2] | fsm.labels[root.goal_state]
            other_states = [s for s in range(fsm.n_states) if s not in (root.p1, root.p2, root.goal_state)]
            covered = frozenset().union(*(fsm.labels.get(s, frozenset()) for s in other_states))
            assert certified_atoms <= covered, (
                f"target_size={target_size}: atoms {certified_atoms - covered} never surface "
                f"outside {{p1, p2, goal_state}}"
            )


def test_non_private_labels_exhausted_is_its_own_rejection_reason(monkeypatch) -> None:
    """D6 condition (4) failing after `_LABEL_REDRAW_BUDGET` re-draws must be
    its own `generate_roots` rejection cause (`"non_private_labels"`), never
    folded into `"invalid_construction"` (reserved for `ValidationError`).
    Forces it deterministically by shrinking `_LABEL_REDRAW_BUDGET` to 0 (no
    retries at all -- measured: this alone makes condition (4) fail on
    ~85-90% of gadget-eligible attempts, instead of relying on the unforced
    ~1% rate), and keeps `n_target` small (4, one per feasible stratum) so
    the run finishes well inside the unmodified `HARD_ABANDON_CANDIDATES`
    budget despite the much higher rejection rate this induces."""
    monkeypatch.setattr(generator, "_LABEL_REDRAW_BUDGET", 0)
    edges, shares = _feasible_bin_setup(monkeypatch)
    result = generator.generate_roots(_SEED, 4, edges, shares)
    assert result.rejection_counts.get("non_private_labels", 0) > 0


# ---------------------------------------------------------------------------
# The certified-goal gadget: BFS helpers on a hand-built example, and its
# all-or-nothing presence below/above GADGET_MIN_STATES.
# ---------------------------------------------------------------------------


def test_bfs_distance_matches_hand_built_gadget_example() -> None:
    """The exact worked example from `GADGET_MIN_STATES`'s module comment,
    checked directly: main path s0(0)-p1(1)-p2(2)-t(3) (length 3), detour
    s0-q1(4)-q2(5)-q3(6)-t (length 4, no shortcut edge into t except from
    q3). If this breaks, either `_bfs_distance` no longer computes plain
    shortest-transition-count distance, or `witness._never_forbidden_states`
    (via `generator._forbidden_for`) no longer forbids exactly the states
    whose label is a superset of the given props -- both are load-bearing
    for `generate_roots`'s gadget verification."""
    # _bfs_distance only ever looks up transitions keyed by the real EVENTS
    # vocabulary (it iterates `for event in EVENTS`), so this hand-built
    # example must use real event names, not placeholders.
    fsm = FSM(
        n_states=7,
        transitions={
            (0, "req0"): 1,
            (1, "req1"): 2,
            (2, "rel0"): 3,  # main path: s0-p1-p2-t, length 3
            (0, "rel1"): 4,
            (4, "tick"): 5,
            (5, "reset"): 6,
            (6, "req0"): 3,  # detour: s0-q1-q2-q3-t, length 4
        },
        initial=0,
        labels={1: frozenset({"busy"}), 2: frozenset({"error"})},  # p1, p2's reserved props
    )
    assert generator._bfs_distance(fsm.transitions, 0, 3) == 3
    forbidden_p1 = generator._forbidden_for(fsm, 1)
    forbidden_p2 = generator._forbidden_for(fsm, 2)
    assert forbidden_p1 == frozenset({1})
    assert forbidden_p2 == frozenset({2})
    assert generator._bfs_distance(fsm.transitions, 0, 3, forbidden_p1) == 4
    assert generator._bfs_distance(fsm.transitions, 0, 3, forbidden_p2) == 4

    # The self-loop trick this floor's comment shows does NOT work: a
    # detour q1-(self-loop)-q1-t has the same real distance as no self-loop
    # at all, because BFS shortest distance never uses a self-loop when a
    # direct edge exists.
    self_loop_transitions = {(0, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2}
    assert generator._bfs_distance(self_loop_transitions, 0, 2) == 2


def test_gadget_fields_all_or_nothing_by_state_count() -> None:
    """`sample_root` must never return a Root with only some of
    `goal_state`/`p1`/`p2` set: below `GADGET_MIN_STATES` all three are
    `None` (the gadget is not attempted at all); at or above, all three are
    real, distinct state ids. Checked over every size 4..10, many draws."""
    rng = random.Random(_SEED + 3)
    checked_below = checked_at_or_above = 0
    for _ in range(15):
        for target_size in range(4, 11):
            root = generator.sample_root(rng, target_size, _BIN_EDGES)
            if root is None:
                continue
            gadget_fields = (root.goal_state, root.p1, root.p2)
            if target_size < generator.GADGET_MIN_STATES:
                checked_below += 1
                assert gadget_fields == (None, None, None), (
                    f"target_size={target_size} < GADGET_MIN_STATES={generator.GADGET_MIN_STATES} "
                    f"but gadget fields are {gadget_fields!r}, not all None"
                )
            else:
                checked_at_or_above += 1
                assert None not in gadget_fields, (
                    f"target_size={target_size} >= GADGET_MIN_STATES but gadget fields "
                    f"{gadget_fields!r} contain None"
                )
                assert len(set(gadget_fields)) == 3, f"gadget states not distinct: {gadget_fields!r}"
    assert checked_below > 0
    assert checked_at_or_above > 0


def test_small_strata_never_carry_the_gadget(monkeypatch) -> None:
    """Strata below `GADGET_MIN_STATES` (7) cannot structurally carry the
    gadget -- every candidate is rejected `"no_goal_gadget"`, always, not
    just usually. This is the headline finding for the plan tension between
    "strata 4..10, balanced to within one root" and "every root carries a
    C6-authentic goal": generate_roots must hard-abandon for these strata,
    it can never return a partial or reassigned result instead."""
    monkeypatch.setattr(generator, "_STRATA", (4, 5, 6))
    monkeypatch.setattr(generator, "HARD_ABANDON_CANDIDATES", 200)
    try:
        generator.generate_roots(_SEED, 21, _BIN_EDGES, _BIN_SHARES)
    except RuntimeError as exc:
        message = str(exc)
        assert "accepted=0/21" in message
        assert "gadget_rate_so_far" in message
    else:
        raise AssertionError("generate_roots unexpectedly returned for strata 4..6 -- the gadget floor moved?")


# ---------------------------------------------------------------------------
# generate_roots: RULE DURE 1, gadget re-verification, and stratum balance.
# All of these need a *satisfiable* run, hence _feasible_bin_setup.
# ---------------------------------------------------------------------------


def test_generate_roots_accepted_roots_all_carry_a_verified_gadget(monkeypatch) -> None:
    """Every root generate_roots actually returns must independently
    re-verify under `_gadget_verified`: `Never(labels[p1])` and
    `Never(labels[p2])` each leave `goal_state` reachable, and strictly
    farther away than with no constraint at all. This is the direct test of
    "toute racine acceptée porte le gadget" -- generate_roots is supposed to
    guarantee this by construction (it only accepts what `_gadget_verified`
    approved), so this test is a regression guard on that ordering, not a
    tautology: it re-derives the same two BFS calls independently rather
    than trusting internal bookkeeping."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    result = generator.generate_roots(_SEED, 16, edges, shares)  # 4 per feasible stratum
    assert len(result.roots) == 16
    for root in result.roots:
        assert root.goal_state is not None and root.p1 is not None and root.p2 is not None
        d_normal = generator._bfs_distance(root.fsm.transitions, root.fsm.initial, root.goal_state)
        assert d_normal is not None
        for p in (root.p1, root.p2):
            forbidden = generator._forbidden_for(root.fsm, p)
            d_avoid = generator._bfs_distance(root.fsm.transitions, root.fsm.initial, root.goal_state, forbidden)
            assert d_avoid is not None and d_avoid > d_normal, (
                f"root with goal_state={root.goal_state}, forbidding state {p}'s label: "
                f"d_avoid={d_avoid} is not strictly greater than d_normal={d_normal}"
            )


def test_self_loops_do_not_break_transition_determinism() -> None:
    """Self-loops added anywhere in the FSM (steps 2-3's self-loop-rate
    budget) must never silently overwrite an earlier edge -- including a
    gadget edge -- since `transitions` is a plain dict keyed on
    `(state, event)` and every construction step only ever writes to a slot
    it first confirmed was unused (`events_used`). Checked over many roots:
    no state ever ends up with more outgoing transitions than `len(EVENTS)`
    (the only way that could happen is a slot being assigned twice), at
    least one self-loop actually appears somewhere across the sample (the
    property has a chance to fail if it were broken), and validate_fsm never
    rejects a root purely for carrying self-loops."""
    rng = random.Random(_SEED + 4)
    any_self_loop = False
    for _ in range(15):
        for target_size in range(4, 11):
            root = generator.sample_root(rng, target_size, _BIN_EDGES)
            if root is None:
                continue
            validate.validate_fsm(root.fsm)  # raises if a self-loop ever made the FSM ill-formed
            out_degree = Counter(state for state, _event in root.fsm.transitions)
            assert all(count <= len(EVENTS) for count in out_degree.values()), (
                f"target_size={target_size}: a state has more than {len(EVENTS)} outgoing "
                f"transitions -- a (state, event) slot was assigned twice"
            )
            if any(target == state for (state, _event), target in root.fsm.transitions.items()):
                any_self_loop = True
    assert any_self_loop, "no self-loop appeared across the whole sample -- self_loop_rate targeting may be broken"


def test_generate_roots_no_silent_reassignment(monkeypatch) -> None:
    """Every accepted root's `minimal_state_count` must equal the stratum it
    was counted against. Grouping the returned roots by their own
    `minimal_state_count` and comparing against the per-stratum quota is an
    end-to-end check of RULE DURE 1: if a wrong-stratum FSM had ever been
    reversed into a different stratum's count instead of rejected, this
    grouping would disagree with the quota it was supposedly satisfying."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    n_target = 16  # 4 per feasible stratum, evenly -- isolates this check from balance-rounding
    result = generator.generate_roots(_SEED, n_target, edges, shares)
    sizes = Counter(identity.minimal_state_count(root.fsm) for root in result.roots)
    for stratum in _FEASIBLE_STRATA:
        assert sizes[stratum] == 4, f"stratum {stratum}: expected 4 roots, got {sizes[stratum]} (sizes={dict(sizes)})"


def test_generate_roots_returns_only_minimal_roots(monkeypatch) -> None:
    """Every accepted root is already minimal: `minimal_state_count(root) ==
    root.fsm.n_states`. `sample_root` builds each root with exactly
    `target_size` raw states, and `generate_roots` only accepts one if
    minimisation did not collapse any of them (RULE DURE 1's
    `"wrong_stratum"` rejection) -- so minimality is a *verified invariant*
    of every returned root, not a property that happens to hold sometimes."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    result = generator.generate_roots(_SEED, 16, edges, shares)
    for root in result.roots:
        assert identity.minimal_state_count(root.fsm) == root.fsm.n_states


def test_generate_roots_strata_balanced_within_one_root(monkeypatch) -> None:
    """Feasible-stratum sizes must be balanced to within one root of each
    other, even when `n_target` does not divide evenly."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    n_target = 18  # not a multiple of 4: 2 strata get 5, 2 get 4
    result = generator.generate_roots(_SEED, n_target, edges, shares)
    assert len(result.roots) == n_target
    sizes = Counter(identity.minimal_state_count(root.fsm) for root in result.roots)
    counts = [sizes[s] for s in _FEASIBLE_STRATA]
    assert max(counts) - min(counts) <= 1, f"stratum counts not balanced within 1: {dict(sizes)}"


def _pilot_derived_caps(
    n_target: int, shares: dict[str, tuple[float, float, float]]
) -> dict[str, tuple[int, int, int]]:
    """Mirrors `generate_roots`'s own cap formula (`BIN_TOLERANCE`'s
    docstring): `ceil(n_target * bin_shares[f][b] * (1 + BIN_TOLERANCE))`."""
    return {
        name: tuple(max(0, math.ceil(n_target * share * (1 + generator.BIN_TOLERANCE))) for share in feature_shares)
        for name, feature_shares in shares.items()
    }


def test_generate_roots_bin_quotas_respect_pilot_derived_caps(monkeypatch) -> None:
    """No feature bin may exceed its pilot-derived cap (RULE DURE 2): the cap
    is `ceil(n_target * bin_shares[feature][bin] * (1 + BIN_TOLERANCE))`, not
    a uniform `n_target/3` -- a uniform share is measurably wrong for
    features like `n_scc`/`max_scc_size` that are bounded below by 1 (a
    graph always has >= 1 SCC), so their low bin's pilot share is 0. Needs a
    larger pilot pool than the other tests here (500, not 100): measured
    directly, a 100- or 300-FSM pool's sampling noise on the low-probability
    bins was enough to make this specific n_target/cap combination
    HARD_ABANDON one stratum short (23/24) purely from that noise, not from
    an actual construction problem."""
    edges, shares = _feasible_bin_setup(monkeypatch, pool_size=500)
    n_target = 24
    result = generator.generate_roots(_SEED, n_target, edges, shares)
    caps = _pilot_derived_caps(n_target, shares)
    for name, counts in result.bin_counts.items():
        assert all(c <= cap for c, cap in zip(counts, caps[name])), f"{name}: bin_counts={counts} exceeds caps={caps[name]}"
        assert sum(counts) == n_target


@pytest.mark.slow  # exhausts the generator abandon path: 141.7 s and 30.3 s measured 2026-08-13
def test_generate_roots_hard_abandon_raises(monkeypatch) -> None:
    """An n_target that cannot possibly be satisfied within the candidate
    budget must raise loudly, never return a partial corpus. Uses the
    module's *default* `_STRATA` (post decision D4, already `(7, 8, 9, 10)` --
    every one of them gadget-feasible) with an n_target (1 000) no
    reasonable candidate budget could satisfy, and a budget monkeypatched
    down further to keep the test fast; `test_small_strata_never_carry_the_gadget`
    is the dedicated test for the *other*, gadget-impossibility reason a run
    can hard-abandon (strata below `GADGET_MIN_STATES`)."""
    monkeypatch.setattr(generator, "HARD_ABANDON_CANDIDATES", 50)
    try:
        generator.generate_roots(_SEED, 1_000, _BIN_EDGES, _BIN_SHARES)
    except RuntimeError as exc:
        assert "HARD_ABANDON_CANDIDATES" in str(exc)
    else:
        raise AssertionError("generate_roots did not raise for an unsatisfiable n_target")


@pytest.mark.slow  # exhausts the generator abandon path: 141.7 s and 30.3 s measured 2026-08-13
def test_generate_roots_hard_abandon_names_starved_bin(monkeypatch) -> None:
    """When the construction cannot possibly satisfy a feature's pilot-derived
    share, the hard-abandon RuntimeError must name exactly which
    `(feature, bin)` is starved, with its count and cap -- not just report a
    generic failure. Forces this deterministically by zeroing one feature's
    `bin_shares` (every cap for it becomes 0, so the first gadget-passing
    candidate that reaches the bin check is already "at cap") rather than
    relying on an unlucky seed; the real budget is monkeypatched down so the
    test stays fast."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    monkeypatch.setattr(generator, "HARD_ABANDON_CANDIDATES", 60)
    starved_shares = dict(shares)
    starved_shares["self_loop_rate"] = (0.0, 0.0, 0.0)  # every candidate lands in a bin already "at cap"
    try:
        generator.generate_roots(_SEED, 200, edges, starved_shares)
    except RuntimeError as exc:
        message = str(exc)
        assert "self_loop_rate" in message, f"error does not name the starved feature: {message}"
    else:
        raise AssertionError("generate_roots did not raise with an unsatisfiable bin_shares")


# ---------------------------------------------------------------------------
# Reproducibility: same seed -> identical fsm_hash sequence, same process and
# across processes with different PYTHONHASHSEED.
# ---------------------------------------------------------------------------


def test_generate_roots_reproducible_same_process(monkeypatch) -> None:
    """Two in-process calls with the same seed must yield the exact same
    sequence of `fsm_hash` values -- the corpus's reconstruction depends on
    this holding byte-for-byte, not just "the same set of roots"."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    a = generator.generate_roots(_SEED, 12, edges, shares)
    b = generator.generate_roots(_SEED, 12, edges, shares)
    hashes_a = tuple(identity.fsm_hash(r.fsm) for r in a.roots)
    hashes_b = tuple(identity.fsm_hash(r.fsm) for r in b.roots)
    assert hashes_a == hashes_b


def test_generate_roots_reproducible_across_processes() -> None:
    """The same seed must yield the same `fsm_hash` sequence in a *separate*
    Python process with a *different* `PYTHONHASHSEED` -- this is the
    property a byte-for-byte corpus reconstruction actually depends on: if
    any part of the pipeline leaked `str`/`frozenset` iteration order into a
    random choice or a feature value, this is where it would show up, not in
    the same-process check above (which shares one hash seed throughout).
    Sets `generator._STRATA` directly in the subprocess (no pytest
    `monkeypatch` there) to the gadget-feasible strata, for the same reason
    `_feasible_bin_setup` does in-process."""
    script = (
        "import random\n"
        "from constrained_trace_ebm import generator, identity\n"
        "generator._STRATA = (7, 8, 9, 10)\n"
        "pool = generator.build_pilot_pool(20260807, 100)\n"
        "edges = generator.pilot_bin_edges(pool)\n"
        "shares = generator.pilot_bin_shares(pool, edges)\n"
        "result = generator.generate_roots(20260807, 12, edges, shares)\n"
        "print('|'.join(identity.fsm_hash(r.fsm) for r in result.roots))\n"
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
# Acceptance rate: still the point of this module, even with the gadget's
# real cost (RULE DURE 2 is a much smaller margin now -- see the assertion).
# ---------------------------------------------------------------------------


def test_structural_features_agree_on_raw_and_minimal_for_delivered_roots() -> None:
    """DO-18: the quota features read the FSM **as drawn**, never
    `identity.minimal_fsm`, so bin occupancy cannot depend on the label
    vocabulary (rule 1 moves labels; it must not move bins). That is only
    safe because for every root `generate_roots` actually delivers the two
    computations agree: `wrong_stratum` rejects any candidate whose minimal
    state count differs from its stratum, and a bijective Moore quotient
    leaves the graph isomorphic, so all seven metrics are unchanged."""
    pool = generator.build_pilot_pool(_SEED, 60)
    edges = generator.pilot_bin_edges(pool)
    rng = random.Random(_SEED)
    checked = 0
    for _ in range(300):
        try:
            root = generator.sample_root(rng, 9, edges)
        except generator.NonPrivateLabelsExhausted:
            continue
        if root is None or identity.minimal_state_count(root.fsm) != 9:
            continue  # not a deliverable root: generate_roots would reject it as wrong_stratum
        checked += 1
        assert generator.structural_features(root.fsm) == generator.structural_features(
            identity.minimal_fsm(root.fsm)
        )
    assert checked > 0, "no deliverable root drawn -- the assertion checked nothing"


def test_generate_roots_acceptance_rate_beats_old_pipeline(monkeypatch) -> None:
    """The old rejection-sampling pipeline measured 0.236% acceptance
    (42 865 draws for 116 specs, `corpus.py`'s module docstring). Measured
    with the certified-goal gadget in place (feasible strata only, since
    strata below GADGET_MIN_STATES accept nothing at all): roughly 1%, a
    real but much thinner margin over the old pipeline than construction
    without the gadget had (which measured ~95-100%) -- the gadget's BFS
    re-verification is a genuine, expensive filter, not a formality, so a 2x
    margin (not the far larger one a gadget-free measurement would clear) is
    what is actually asserted here, with the real number in the message."""
    edges, shares = _feasible_bin_setup(monkeypatch)
    result = generator.generate_roots(_SEED, 16, edges, shares)  # 4 per feasible stratum
    assert result.acceptance_rate > 2 * generator.OLD_PIPELINE_ACCEPTANCE_REFERENCE, (
        f"measured acceptance_rate={result.acceptance_rate:.4f} "
        f"({len(result.roots)}/{result.attempts}), "
        f"old pipeline reference={generator.OLD_PIPELINE_ACCEPTANCE_REFERENCE:.5f}"
    )
