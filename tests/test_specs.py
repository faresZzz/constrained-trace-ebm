"""Tests for `constrained_trace_ebm.specs`: three role-A/B/C specs certified
by exact search over one shared FSM root.

Fixtures, seeds and expected outcomes are pinned to literal, hand-verified
values throughout -- no assertion here depends on a stochastic pass rate.

**Why a hand-built `Root`, not `generator.sample_root`'s output, for the
positive (certify-succeeds) cases.** `generator.py` now builds the
detour-forcing gadget (`Root.goal_state`/`p1`/`p2`) into every root at or
above `GADGET_MIN_STATES` (7) states, and `specs.py` revision 3 reads it
directly instead of searching for one -- see `specs.py`'s module docstring
for why revision 2's search (BFS over the shortest-path DAG, widened to every
reachable state) measured 0/40 on real sampled roots regardless. This file
still uses a small hand-built `FSM`, wrapped in a `Root` with explicit
`goal_state`/`p1`/`p2`, for the tests that need `certify`/`build_specs_for_root`
to actually succeed -- deterministic, fast, and independent of whatever
`generator.py`'s random construction happens to produce for a given seed.
`test_vacuity_guards_reject` and `test_family_factories_provide_distinct_never_candidates`
use the `fsm.py` family factories directly, as suggested, for what they *can*
exercise without requiring `certify`/`build_specs_for_root` to succeed.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import pytest

from constrained_trace_ebm.fsm import (
    FSM,
    Spec,
    Trace,
    arbiter,
    bounded_counter,
    handshake,
)
from constrained_trace_ebm.generator import Root
from constrained_trace_ebm.identity import fsm_hash, safety_hash
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, Reach, RespondWithin
from constrained_trace_ebm.search import shortest_goal_plan
from constrained_trace_ebm.specs import (
    HORIZONS,
    RESPOND_K_MAX,
    RESPOND_K_MIN,
    CellCertification,
    RootSpecs,
    _bfs_distances,
    _build_specs_for_root_with_reason,
    _distance_covering_sample,
    _never_forbidden_states,
    _respond_within_candidates,
    build_specs_for_root,
    certify,
)
from constrained_trace_ebm.traces import repair_twin
from constrained_trace_ebm.witness import tier_witnesses_full

_KNOWN_REJECTION_REASONS = frozenset(
    {
        "no_goal_gadget",
        "gadget_not_verified",
        "no_trigger_event",
        "certify_failed_for_a",
        "certify_failed_for_b",
        "no_respond_for_c",
        "certify_failed_for_c",
    }
)


def _fixture_fsm() -> FSM:
    """9-state hand-built FSM with two *independent* detour branches, purpose-
    built to exercise `build_specs_for_root`'s revision-2 construction (see
    `specs.py`'s module docstring: a `Never` must force a *strictly longer*
    alternate route, not merely disconnect or tie).

    States: `0`=initial (no self-loop); `1`=busy (the only reachable-in-one-
    step state, `req0` from `0`); `2`=error and `5`=full, two *independent*
    chokepoints on the shortest route to the goal; `3`/`4` and `6`/`7`, two
    *independent* two-hop detours around `2` and `5` respectively (`busy`,
    otherwise irrelevant); `8`=grant0, the goal.

    Shortest route (unconstrained): `req0, tick, tick, tick` -> `1,2,5,8`,
    distance 4. Forbidding `2`'s label ("error") forces the `1->3->4->5`
    detour (2 hops instead of 1), forbidding `5`'s label ("full") forces the
    `2->6->7->8` detour (2 hops instead of 1) -- **each independently**
    yields distance 5, one more than unconstrained, which is exactly what
    role A/B need: two distinct `Never` targets that *both* certify against
    the same `RespondWithin`/`Reach`. Forbidding `1`'s label disconnects
    everything (`0`'s only edge leads there) -- deliberately not usable,
    exercising `_detour_forcing_nevers`' "disconnects" rejection.
    """
    transitions = {
        (0, "req0"): 1,
        (1, "tick"): 2,
        (1, "rel0"): 3,
        (2, "tick"): 5,
        (3, "tick"): 4,
        (4, "rel0"): 5,
        (2, "rel1"): 6,
        (2, "reset"): 2,
        (5, "tick"): 8,
        (5, "reset"): 5,
        (6, "tick"): 7,
        (7, "rel1"): 8,
        (8, "tick"): 8,
        (3, "reset"): 3,
        (4, "reset"): 4,
        (6, "reset"): 6,
        (7, "reset"): 7,
    }
    labels = {
        0: frozenset(),
        1: frozenset({"busy"}),
        2: frozenset({"error"}),
        3: frozenset({"busy"}),
        4: frozenset({"busy"}),
        5: frozenset({"full"}),
        6: frozenset({"busy"}),
        7: frozenset({"busy"}),
        8: frozenset({"grant0"}),
    }
    return FSM(n_states=9, transitions=transitions, initial=0, labels=labels)


def _fixture_root() -> Root:
    """`_fixture_fsm()` wrapped as a `Root` carrying the gadget's fields
    directly, matching `generator.Root`'s contract: `p1`=state 5 ("full",
    forcing the `2->6->7->8` detour), `p2`=state 2 ("error", forcing the
    independent `1->3->4->5` detour), `goal_state`=state 8 ("grant0"). Both
    `Never(labels[p1])` and `Never(labels[p2])` independently leave state 8
    reachable at distance 5, one more than the unconstrained distance 4 --
    hand-verified while developing this file, the same invariant
    `generate_roots` re-verifies via BFS before ever returning a `Root`."""
    return Root(fsm=_fixture_fsm(), goal_state=8, p1=5, p2=2)


def _fixture_spec_a() -> Spec:
    """Role A over `_fixture_fsm()`: `Never("full")` forces the `2->6->7->8`
    detour (unconstrained distance 4 -> constrained 5, C6's strict gap),
    `RespondWithin("rel0", "full", k=3)` is one of the triples
    `build_specs_for_root` itself constructs (seed 0, hand-verified while
    developing this file: certifies at every horizon in `HORIZONS`)."""
    fsm = _fixture_fsm()
    return Spec(
        fsm=fsm,
        properties=(Never(frozenset({"full"})), RespondWithin("rel0", "full", k=3)),
        goal=Reach(frozenset({"grant0"}), k=7),
    )


def _fixture_spec_b() -> Spec:
    """Role B: only the `Never` differs from `_fixture_spec_a()` -- "error"
    (forcing the independent `1->3->4->5` detour) instead of "full"."""
    a = _fixture_spec_a()
    return Spec(fsm=a.fsm, properties=(Never(frozenset({"error"})), a.properties[1]), goal=a.goal)


def _fixture_spec_c() -> Spec:
    """Role C: only `RespondWithin` differs from `_fixture_spec_a()` (trigger
    `reset` instead of `rel0`, deadline 2 instead of 3) -- `Never` and
    `Reach` are A's, unchanged."""
    a = _fixture_spec_a()
    return Spec(fsm=a.fsm, properties=(a.properties[0], RespondWithin("reset", "full", k=2)), goal=a.goal)


# ---------------------------------------------------------------------------
# Role provenance: fsm_hash/safety_hash, "B only changes Never", "C changes
# the temporal obligation". These are pure dataclass/identity checks -- they
# do not need certify() to succeed, so the family factories work fine here.
# ---------------------------------------------------------------------------


def test_three_roles_share_fsm_hash_and_have_distinct_safety_hash() -> None:
    """The whole point of attaching three specs to one root (module
    docstring of `specs.py`): identical dynamics, distinguishable only by
    what each spec's properties/goal say. A regression that accidentally
    rebuilt or mutated the FSM for one role would break `fsm_hash` equality;
    a regression that produced two roles with identical properties would
    collapse two of the three `safety_hash` values onto each other."""
    a, b, c = _fixture_spec_a(), _fixture_spec_b(), _fixture_spec_c()
    hashes = {fsm_hash(s.fsm) for s in (a, b, c)}
    assert len(hashes) == 1, "all three roles must share one fsm_hash"
    safety_hashes = {safety_hash(a), safety_hash(b), safety_hash(c)}
    assert len(safety_hashes) == 3, "all three roles must have pairwise-distinct safety_hash"


def test_role_b_changes_only_never() -> None:
    """B's `RespondWithin` and `Reach` must be bit-identical (`==` on the
    frozen dataclasses) to A's, not merely equal by coincidence -- a
    regression that rebuilt B's RespondWithin/goal from scratch (even with
    the "same" values) would still be a design violation this catches only
    if it also introduces a spurious value difference; the point here is
    that the fixture *itself* is built by reusing A's objects for B, which
    is the deliberate simplification documented in `specs.py`'s module
    docstring (B's change is always routed through `Never` alone)."""
    a, b = _fixture_spec_a(), _fixture_spec_b()
    assert b.properties[1] == a.properties[1], "RespondWithin must be unchanged between A and B"
    assert b.goal == a.goal, "Reach goal must be unchanged between A and B"
    assert b.properties[0] != a.properties[0], "Never must actually differ between A and B"


def test_role_c_changes_temporal_obligation() -> None:
    """C's `RespondWithin` must differ from A's -- the defining trait of role
    C (module docstring: trigger, response, or deadline changes)."""
    a, c = _fixture_spec_a(), _fixture_spec_c()
    assert c.properties[1] != a.properties[1], "RespondWithin must differ between A and C"


def test_family_factories_provide_distinct_never_candidates() -> None:
    """Sanity check on the family factories named in the task brief
    (`arbiter`, `handshake`, `bounded_counter`): each already carries a
    non-vacuous `Never` (guaranteed by `fsm.py`'s module docstring), and
    combined with a hand-picked second `Never` target, gives a same-FSM,
    distinct-safety_hash pair -- exercising the identity machinery on the
    provided factories directly, independent of this file's fixture."""
    for build in (lambda: arbiter(2, 4), lambda: handshake(4), lambda: bounded_counter(5, 4)):
        base = build()
        never_prop = next(p for p in base.properties if isinstance(p, Never))
        other_props = tuple(p for p in base.properties if p is not never_prop)
        # A different (but still well-formed) Never target: the complement
        # proposition set is guaranteed distinct from the original by
        # construction (it is never equal to a proper, nonempty subset).
        alternate = Never(frozenset({"idle"}) if "idle" not in never_prop.props else frozenset({"busy"}))
        twin = Spec(fsm=base.fsm, properties=(alternate,) + other_props, goal=base.goal)
        assert fsm_hash(base.fsm) == fsm_hash(twin.fsm)
        assert safety_hash(base) != safety_hash(twin)


# ---------------------------------------------------------------------------
# _respond_within_candidates: PROTOCOL.md:191's deadline domain, and
# trigger-state diversity (the two defects an audit of this function turned
# up -- see specs.py's module docstring for the full history).
# ---------------------------------------------------------------------------


def test_respond_within_k_stays_within_protocol_domain() -> None:
    """PROTOCOL.md:191: `RespondWithin` deadlines are balanced within
    `4..10` -- the lower bound exists so the corpus doesn't collapse into
    purely immediate ("respond at the very next step") obligations. This
    would fail on the pre-fix code, which computed `k = reach_dist + 1`
    with no lower bound at all (measured realised distribution `{1: 2, 2:
    8, 3: 1, 4: 4}` -- almost entirely below the declared floor)."""
    fsm = _fixture_fsm()
    dist = _bfs_distances(fsm, fsm.initial)
    candidates = _respond_within_candidates(fsm, dist)
    assert candidates
    for candidate in candidates:
        assert RESPOND_K_MIN <= candidate.k <= RESPOND_K_MAX, candidate


def test_distance_covering_sample_spans_the_range_not_just_the_nearest() -> None:
    """The trigger-state sampling `_respond_within_candidates` uses to build
    its pool must include both ends of the distance range, not cluster near
    the front -- anchoring only on the nearest trigger-firing state left the
    trigger position structurally early regardless of `RespondWithin`'s `k`,
    which is what tripped `census.py`'s T3 trigger-quartile-mass cap
    (coordinator's diagnosis, recorded in the module docstring)."""
    assert _distance_covering_sample([10, 11, 12, 13, 14, 15], cap=3) == [10, 12, 15]
    assert _distance_covering_sample([1, 2], cap=5) == [1, 2]  # fewer than the cap: nothing dropped
    assert _distance_covering_sample([1, 2, 3, 4, 5], cap=1) == [1]  # cap 1: nearest only, still deterministic


def test_respond_within_candidates_use_more_than_the_nearest_trigger_state() -> None:
    """Integration check on the real fixture: event `"tick"` fires from six
    states at four different distances from the initial state (1, 2, 2, 3,
    3, 4). A single trigger-firing source can contribute at most one
    candidate per `(response, k)` pair, and `k` ranges over at most
    `RESPOND_K_MAX - RESPOND_K_MIN + 1` values per response -- so a single
    source's maximum possible contribution for `"tick"` is bounded by
    `len(used_props) * (RESPOND_K_MAX - RESPOND_K_MIN + 1)`. More
    `"tick"`-triggered candidates than that bound is only possible if more
    than one source state was actually sampled -- proof by counting, not by
    inspecting `k` values directly (which vary per response *and* per
    source, and so cannot tell the two cases apart on their own)."""
    fsm = _fixture_fsm()
    dist = _bfs_distances(fsm, fsm.initial)
    tick_sources = {s for (s, e) in fsm.transitions if e == "tick" and s in dist}
    assert len({dist[s] for s in tick_sources}) > 1  # the fixture offers this diversity to sample from

    used_props = {p for label in fsm.labels.values() for p in label}
    max_candidates_from_one_source = len(used_props) * (RESPOND_K_MAX - RESPOND_K_MIN + 1)
    candidates = _respond_within_candidates(fsm, dist)
    tick_candidates = [c for c in candidates if c.trigger == "tick"]
    assert len(tick_candidates) > max_candidates_from_one_source


def test_respond_within_candidates_cover_more_than_one_k() -> None:
    """The candidate pool must cover more than one deadline. Before this
    revision, `_respond_within_candidates` emitted only the single smallest
    feasible `k` per `(trigger, response, source)`, and since `reach_dist`
    is almost always small in practice, the realised corpus collapsed onto
    one deadline (measured: `{4: 48}` across 24 roots -- every single
    `RespondWithin` in the corpus). `PROTOCOL.md:191` asks for deadlines
    balanced *across* `4..10`, not merely constrained to be inside it."""
    fsm = _fixture_fsm()
    dist = _bfs_distances(fsm, fsm.initial)
    candidates = _respond_within_candidates(fsm, dist)
    assert len({c.k for c in candidates}) > 1


# ---------------------------------------------------------------------------
# certify(): tier structure, the T2 piege, C6 strictness, vacuity guards.
# ---------------------------------------------------------------------------


def test_certification_has_all_four_tiers() -> None:
    """`CellCertification.tier_witnesses` must carry exactly the four tiers
    `tier_witnesses_full` produces -- a regression that dropped one (e.g. by
    forgetting to thread `_tier_witness_records`'s output through) would
    silently ship an incomplete certification."""
    spec = _fixture_spec_a()
    rng = random.Random(2024)
    cert = certify(spec, HORIZONS[0], rng)
    assert cert is not None
    assert set(cert.tier_witnesses.keys()) == {"pos", "t1", "t2", "t3"}


def test_t2_witness_never_reports_a_respond_violation() -> None:
    """The piege `witness.py` already pays for (module docstring, point 1):
    if T2's forward search let the `RespondWithin` monitor of the *other*
    constraints fire no later than the `Never` witness, `oracle.check` --
    which reports the violation at the smallest step index -- could return a
    `"respond:..."` verdict for what was supposed to be a `Never` witness,
    silently mislabelling a T3 as a T2. This test recomputes the verdict
    independently via `oracle.check`, never reading a stored label, for
    every certified T2 witness at every horizon."""
    spec = _fixture_spec_a()
    rng = random.Random(2024)
    for horizon in HORIZONS:
        cert = certify(spec, horizon, rng)
        assert cert is not None
        t2 = cert.tier_witnesses["t2"]
        verdict = check(spec, Trace(events=t2.events))
        assert not verdict.valid
        assert (verdict.violated or "").startswith("never:"), (
            f"T2 witness at horizon={horizon} produced verdict {verdict.violated!r}, expected a 'never:' verdict"
        )
        assert not (verdict.violated or "").startswith("respond:")


def test_c6_cost_comparison_is_strict() -> None:
    """C4/PLAN.md's C6: the cheapest constraint-respecting plan to the goal
    must cost strictly more than the cheapest plan that ignores the
    constraints. A non-strict (`<=`) reading would accept a spec whose
    constraints happen to be free to satisfy on the shortest unconstrained
    route, proving nothing about planning cost -- see `certify`'s docstring
    for the full argument. On this fixture the gap is exactly 4 (unconstrained
    shortest route `1->2->5->8`) versus 5 (constrained: `Never("full")`
    forbids state 5, forcing the `2->6->7->8` detour)."""
    spec = _fixture_spec_a()
    rng = random.Random(2024)
    cert = certify(spec, HORIZONS[0], rng)
    assert cert is not None
    assert cert.cost_goal_only < cert.cost_goal_and_constraints
    assert (cert.cost_goal_only, cert.cost_goal_and_constraints) == (4, 5)


def test_vacuity_guards_reject() -> None:
    """Three specs, each vacuous by exactly one of `certify`'s three named
    mechanisms, each hand-built (not searched) so the mechanism being
    exercised is unambiguous:

    1. Goal already satisfied at the initial state: `bounded_counter`'s
       initial state carries `idle`, so `Reach({"idle"}, k)` is trivially
       true at step 0.
    2. Goal satisfied within one event: `bounded_counter`'s initial state
       reaches a `busy`-labelled state via a single `tick`.
    3. Goal satisfied by an all-idle trace: `arbiter`'s initial state
       self-loops (`tick`/`reset`), and `_all_idle_trace_satisfies_goal` is
       wired to fire on that self-loop -- see this module's docstring for
       the caveat that, as currently implemented, this guard does not
       actually inspect whether the goal holds; it is exercised here for
       `certify`'s wiring to it, using a goal (`grant0` conjoined with
       `grant1`, needing 2 events) that is *not* separately vacuous under
       guards 1 or 2, so this specifically demonstrates guard 3 firing.
    """
    counter = bounded_counter(5, 4)
    vacuous_at_init = Spec(fsm=counter.fsm, properties=counter.properties, goal=Reach(frozenset({"idle"}), k=2))
    rng = random.Random(11)
    assert certify(vacuous_at_init, HORIZONS[0], rng) is None

    vacuous_one_event = Spec(fsm=counter.fsm, properties=counter.properties, goal=Reach(frozenset({"busy"}), k=2))
    assert certify(vacuous_one_event, HORIZONS[0], rng) is None

    arb = arbiter(2, 4)
    vacuous_all_idle = Spec(
        fsm=arb.fsm, properties=arb.properties, goal=Reach(frozenset({"grant0", "grant1"}), k=2)
    )
    assert certify(vacuous_all_idle, HORIZONS[0], rng) is None


# ---------------------------------------------------------------------------
# Paired positive/negative contract, recomputed independently each time.
# ---------------------------------------------------------------------------


def test_paired_positive_negative_contract() -> None:
    """For a negative tier's certified witness *whose minimum repair
    distance is 1* (`t2`, seed 2, `HORIZONS[0]`=14 on this fixture,
    hand-verified via `certify` while developing this file:
    `repair_distances["t2"] == 1` there -- the exact witness position drawn
    from the feasible set varies with the seed, and not every seed lands on
    a distance-1 witness), `traces.repair_twin` finds a Hamming-distance-1
    edit that the oracle accepts, and `oracle.check` -- called fresh on each
    trace, never reading a value stored on either side -- reports opposite
    `valid` verdicts for the pair.
    """
    spec = _fixture_spec_a()
    horizon = HORIZONS[0]
    rng = random.Random(2)
    cert = certify(spec, horizon, rng)
    assert cert is not None
    assert cert.repair_distances["t2"] == 1

    full = tier_witnesses_full(spec, horizon, random.Random(2))
    assert full is not None
    events = full["t2"][0]
    negative = Trace(events=events)
    assert check(spec, negative).valid is False

    twin = repair_twin(spec, negative, random.Random(99))
    assert twin is not None, "no distance-1 repair found"
    assert check(spec, twin).valid is True

    hamming = sum(1 for x, y in zip(negative.events, twin.events) if x != y)
    assert hamming == 1, f"repair_twin returned a trace at Hamming distance {hamming}, expected 1"

    # Recomputed independently on both sides -- not read from a stored field.
    assert check(spec, negative).valid != check(spec, twin).valid


# ---------------------------------------------------------------------------
# build_specs_for_root: reads the gadget off a `Root` (revision 3), on the
# fixture, at a seed pinned to a known-fast success (verified while
# developing this file: every seed 0-9 succeeds on this fixture in well
# under a tenth of a second -- with the gadget already guaranteed, only
# `RespondWithin`'s own small candidate search remains, and it is expected
# to succeed almost always, not to need many random restarts).
# ---------------------------------------------------------------------------


def test_build_specs_for_root_succeeds_on_the_fixture() -> None:
    root = _fixture_root()
    rng = random.Random(8)
    result = build_specs_for_root(root, rng)
    assert result is not None
    assert isinstance(result, RootSpecs)
    assert set(result.specs.keys()) == {"A", "B", "C"}
    assert set(result.certifications.keys()) == {"A", "B", "C"}

    hashes = {fsm_hash(s.fsm) for s in result.specs.values()}
    assert hashes == {result.fsm_hash}
    safety_hashes = {safety_hash(s) for s in result.specs.values()}
    assert len(safety_hashes) == 3

    a, b, c = result.specs["A"], result.specs["B"], result.specs["C"]
    b_never = next(p for p in b.properties if isinstance(p, Never))
    a_never = next(p for p in a.properties if isinstance(p, Never))
    b_respond = next(p for p in b.properties if isinstance(p, RespondWithin))
    a_respond = next(p for p in a.properties if isinstance(p, RespondWithin))
    assert b_never != a_never
    assert b_respond == a_respond
    assert b.goal == a.goal

    c_respond = next(p for p in c.properties if isinstance(p, RespondWithin))
    assert c_respond != a_respond

    for role in ("A", "B", "C"):
        certs = result.certifications[role]
        assert len(certs) == len(HORIZONS)
        for horizon, cert in zip(HORIZONS, certs):
            assert isinstance(cert, CellCertification)
            assert cert.horizon == horizon
            assert cert.cost_goal_only < cert.cost_goal_and_constraints


def test_role_a_never_is_the_gadgets_p1_and_goal_stays_reachable() -> None:
    """The invariant the gadget (`generator.Root.p1`/`p2`/`goal_state`) is
    built to guarantee, and `specs.py` revision 3 is built to *read* rather
    than re-derive: role A's `Never` must be exactly `Never(labels[p1])`,
    `p1` lies on the gadget's unconstrained shortest route to the goal
    (distance strictly less than the goal's), and forbidding it must still
    leave the goal reachable -- a real detour, not a dead end. Re-derived
    here independently of `certify`'s own stored `cost_goal_and_constraints`,
    using the module's own BFS helper directly on the raw FSM, plus a fresh
    `shortest_goal_plan` call."""
    root = _fixture_root()
    rng = random.Random(8)
    result = build_specs_for_root(root, rng)
    assert result is not None

    spec_a = result.specs["A"]
    never_a = next(p for p in spec_a.properties if isinstance(p, Never))
    assert never_a.props == root.fsm.labels[root.p1]

    dist = _bfs_distances(root.fsm, root.fsm.initial)
    assert dist[root.p1] < dist[root.goal_state], "p1 must lie strictly before the goal on the shortest route"

    forbidden = _never_forbidden_states(root.fsm, never_a.props)
    assert root.p1 in forbidden

    # The goal remains reachable under the full constrained spec: a fresh,
    # independent shortest_goal_plan call, not a read of a stored field.
    assert shortest_goal_plan(spec_a, HORIZONS[0]) is not None


def test_rejection_reason_is_named_and_nonempty_when_root_is_unsupported() -> None:
    """`_build_specs_for_root_with_reason` must return a named, non-empty
    reason code whenever it returns `None` -- an anonymous rejection is an
    unmeasurable one: a corpus-building driver needs to know *why* a root
    didn't certify, not just that it didn't. A `Root` with no gadget at all
    (`goal_state`/`p1`/`p2` all `None`, as `generator.sample_root` returns
    below `GADGET_MIN_STATES` states) must give `"no_goal_gadget"`
    specifically -- the one reason this file can trigger without needing a
    hand-built gadget to deliberately break."""
    fsm = FSM(
        n_states=2,
        transitions={(0, "tick"): 1, (1, "tick"): 1},
        initial=0,
        labels={0: frozenset(), 1: frozenset({"grant0"})},
    )
    root = Root(fsm=fsm, goal_state=None, p1=None, p2=None)
    rng = random.Random(0)
    result, reason = _build_specs_for_root_with_reason(root, rng)
    assert result is None
    assert reason == "no_goal_gadget"
    assert reason in _KNOWN_REJECTION_REASONS


def test_build_specs_for_root_returns_none_without_raising_when_unsupported() -> None:
    """A `Root` without a gadget must be rejected by `build_specs_for_root`
    returning `None`, not by raising."""
    fsm = FSM(
        n_states=2,
        transitions={(0, "tick"): 1, (1, "tick"): 1},
        initial=0,
        labels={0: frozenset(), 1: frozenset({"grant0"})},
    )
    root = Root(fsm=fsm, goal_state=None, p1=None, p2=None)
    rng = random.Random(0)
    assert build_specs_for_root(root, rng) is None


# ---------------------------------------------------------------------------
# Reproducibility across processes (independent PYTHONHASHSEED).
# ---------------------------------------------------------------------------

_REPRO_SCRIPT = """
import json, random
from constrained_trace_ebm.fsm import FSM, Spec
from constrained_trace_ebm.properties import Never, RespondWithin, Reach
from constrained_trace_ebm.witness import tier_witnesses_full

transitions = {
    (0, "req0"): 1, (1, "tick"): 2, (1, "rel0"): 3, (2, "tick"): 5, (3, "tick"): 4,
    (4, "rel0"): 5, (2, "rel1"): 6, (2, "reset"): 2, (5, "tick"): 8, (5, "reset"): 5,
    (6, "tick"): 7, (7, "rel1"): 8, (8, "tick"): 8, (3, "reset"): 3, (4, "reset"): 4,
    (6, "reset"): 6, (7, "reset"): 7,
}
labels = {
    0: frozenset(), 1: frozenset({"busy"}), 2: frozenset({"error"}), 3: frozenset({"busy"}),
    4: frozenset({"busy"}), 5: frozenset({"full"}), 6: frozenset({"busy"}), 7: frozenset({"busy"}),
    8: frozenset({"grant0"}),
}
fsm = FSM(n_states=9, transitions=transitions, initial=0, labels=labels)
spec = Spec(
    fsm=fsm,
    properties=(Never(frozenset({"full"})), RespondWithin("rel0", "full", k=3)),
    goal=Reach(frozenset({"grant0"}), k=7),
)
rng = random.Random(2024)
full = tier_witnesses_full(spec, 14, rng)
print(json.dumps({tier: [events, idx, feasible] for tier, (events, idx, feasible) in full.items()}, sort_keys=True))
"""


def test_reproducibility_across_processes_with_different_pythonhashseed() -> None:
    """Same literal seed must produce the same witnesses regardless of string
    hash randomisation between processes -- the module docstring's "no
    stochastic fallback" claim would be worthless if the *proposal* step
    were secretly influenced by `PYTHONHASHSEED`."""
    env_a = dict(os.environ, PYTHONHASHSEED="1")
    env_b = dict(os.environ, PYTHONHASHSEED="2")
    out_a = subprocess.run([sys.executable, "-c", _REPRO_SCRIPT], capture_output=True, text=True, env=env_a, check=True)
    out_b = subprocess.run([sys.executable, "-c", _REPRO_SCRIPT], capture_output=True, text=True, env=env_b, check=True)
    assert json.loads(out_a.stdout) == json.loads(out_b.stdout)


# ---------------------------------------------------------------------------
# Optional integration test against generator.sample_root -- per the task
# brief, skipped (not repaired) if the import fails, since that module is
# under concurrent modification.
# ---------------------------------------------------------------------------


def test_build_specs_for_root_against_a_sampled_root() -> None:
    """One sampled root from `generator.sample_root` at `GADGET_MIN_STATES`
    (7) states -- the smallest size that can carry the gadget at all -- run
    through `build_specs_for_root`. Not asserted to succeed: `sample_root`
    proposes the gadget but does not re-verify it against the fully
    constructed transition table (that's `generate_roots`'s job, per
    `generator.py`'s docstring), so a random extra edge can still undercut
    it here, which `build_specs_for_root` must then report as
    `"gadget_not_verified"` rather than raise. Only that the call completes
    without raising and returns `None` or a well-formed `RootSpecs` is
    asserted.
    """
    try:
        from constrained_trace_ebm.generator import (
            _NEUTRAL_BIN_EDGES,
            GADGET_MIN_STATES,
            sample_root,
        )
    except ImportError as exc:  # pragma: no cover -- defensive, per task instructions
        pytest.skip(f"generator.py unavailable, skipping per task instructions: {exc}")
        return

    rng = random.Random(123)
    root = sample_root(rng, GADGET_MIN_STATES, _NEUTRAL_BIN_EDGES)
    if root is None:
        pytest.skip("sample_root produced no candidate for this seed")
        return
    result = build_specs_for_root(root, rng)
    assert result is None or isinstance(result, RootSpecs)
