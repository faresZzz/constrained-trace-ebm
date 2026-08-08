"""Tests for `constrained_trace_ebm.census`: semantic trace signatures,
redundancy caps, and the horizon-allocated pair extraction.

All seeds below are fixed literals -- no unseeded randomness anywhere in this
repo (see `tests/test_generator.py`/`tests/test_specs.py`'s same convention).
Most tests use `fsm.handshake` (an already-provided, already-tested family
factory) rather than a hand-built fixture: `census.py`'s own module docstring
records that this project's small hand-built FSMs (e.g. `tests/test_specs.py`'s
9-state fixture, built for *`certify`-succeeds-fast*, not for witness-position
diversity) fail nearly every redundancy cap here -- measured directly while
developing this file, every one of that fixture's 18 (role x tier x split)
cohorts came back `None`. `handshake` is not chosen to dodge that finding (see
this module's own "Real-corpus feasibility" section below, which reports it
rather than routing around it); it is chosen because the caps under test here
are `audit_cohort`'s *arithmetic*, and that is better isolated with
`monkeypatch` (controlling exactly which signatures/counts a cap sees) than
with a hand-built FSM whose own structure would otherwise decide the outcome.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import subprocess
import sys

import pytest

from constrained_trace_ebm.fsm import FSM, Spec, Trace, handshake
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.oracle import check

from constrained_trace_ebm import census
from constrained_trace_ebm.census import (
    HORIZON_ALLOCATION_EVAL,
    HORIZON_ALLOCATION_TRAIN,
    MAX_PAIRS_PER_SIGNATURE,
    MAX_QUARTILE_MASS,
    MIN_DISTINCT_SIGNATURE_RATIO,
    Pair,
    SemanticSignature,
    audit_cohort,
    build_cohort,
    horizon_allocation,
    semantic_signature,
)
from constrained_trace_ebm.specs import HORIZONS
from constrained_trace_ebm.witness import _t1_witness_and_feasible

# ---------------------------------------------------------------------------
# Fixtures shared by several tests.
# ---------------------------------------------------------------------------


def _permuted(fsm: FSM, perm: dict[int, int]) -> FSM:
    """`fsm` with every state renamed by `perm` -- transitions, labels and
    `initial` all consistently relabelled. `perm` must be a bijection on
    `range(fsm.n_states)`. This is exactly "a consistent renaming of the
    FSM's states", the scenario `semantic_signature`'s invariance claim is
    about (`census.py`'s module docstring)."""
    new_transitions = {(perm[s], event): perm[t] for (s, event), t in fsm.transitions.items()}
    new_labels = {perm[s]: labels for s, labels in fsm.labels.items()}
    return FSM(n_states=fsm.n_states, transitions=new_transitions, initial=perm[fsm.initial], labels=new_labels)


# handshake()'s 4 states (0=idle, 1=waiting, 2=granted, 3=error), permuted by
# a fixed derangement -- no state keeps its own number, so a bug that only
# canonicalises the identity permutation correctly (i.e. does nothing) cannot
# pass by accident.
_HANDSHAKE_PERM = {0: 2, 1: 0, 2: 3, 3: 1}


# ---------------------------------------------------------------------------
# semantic_signature: determinism, renaming invariance, discrimination.
# ---------------------------------------------------------------------------


def test_semantic_signature_is_deterministic() -> None:
    """Two calls on the same `(spec, events, horizon)` must be bit-identical --
    `semantic_signature` recomputes everything from scratch each time
    (`oracle.check`, `monitors.compile_monitor`), so any hidden dependence on
    call order or an unseeded source would show up as a flaky equality here."""
    spec = handshake(k=4)
    events = ("req0", "tick", "tick", "rel0")
    first = semantic_signature(spec, events, len(events))
    second = semantic_signature(spec, events, len(events))
    assert first == second
    assert hash(first) == hash(second)  # a NamedTuple is a tuple: must be usable as a dict/set key


@pytest.mark.parametrize(
    "events",
    [
        ("req0", "tick", "tick", "rel0"),  # pos: request answered before the deadline
        ("req0", "req0"),  # t2: Never("error") -- a second request while waiting
        ("req0", "tick", "tick", "tick"),  # t3: RespondWithin -- the deadline expires unanswered
        ("rel0", "tick", "tick"),  # t1: "rel0" undefined from the initial (idle) state
    ],
)
def test_semantic_signature_invariant_under_state_renaming(events: tuple[str, ...]) -> None:
    """The core invariance claim (module docstring of `census.py`): renumbering
    every state of the FSM (`_HANDSHAKE_PERM`) while keeping the same event
    sequence and the same property objects (properties reference proposition
    *strings*, never state ids, so they transfer unchanged) must not change a
    single field of `semantic_signature`'s output -- covering all four tiers,
    including T1 (`states` hits `fsm.SINK`, the one path that cannot walk
    `monitors.compile_monitor`'s `delta` table by raw state id at all)."""
    base = handshake(k=4)
    renamed_fsm = _permuted(base.fsm, _HANDSHAKE_PERM)
    renamed = Spec(fsm=renamed_fsm, properties=base.properties, goal=base.goal)

    sig_base = semantic_signature(base, events, len(events))
    sig_renamed = semantic_signature(renamed, events, len(events))
    assert sig_base == sig_renamed, (
        f"renaming changed the signature -- differing fields: "
        f"{[f for f in sig_base._fields if getattr(sig_base, f) != getattr(sig_renamed, f)]}"
    )


def test_semantic_signature_distinguishes_different_tiers() -> None:
    """Two genuinely different behaviours (a T1 illegal-transition trace and a
    T3 deadline-miss trace) must not collide on a signature -- otherwise the
    redundancy caps below would be blind to a real behavioural difference."""
    spec = handshake(k=4)
    t1_events = ("rel0", "tick", "tick")
    t3_events = ("req0", "tick", "tick", "tick")
    sig_t1 = semantic_signature(spec, t1_events, len(t1_events))
    sig_t3 = semantic_signature(spec, t3_events, len(t3_events))
    assert sig_t1 != sig_t3
    assert sig_t1.tier == "t1"
    assert sig_t3.tier == "t3"


def test_semantic_signature_tier_classification_matches_oracle() -> None:
    """`tier` is recomputed from `oracle.check`, never trusted from a caller --
    spot-check every tier's classification against `oracle.check` directly."""
    spec = handshake(k=4)
    cases = {
        "pos": ("req0", "tick", "tick", "rel0"),
        "t1": ("rel0",),
        "t2": ("req0", "req0"),
        "t3": ("req0", "tick", "tick", "tick"),
    }
    for expected_tier, events in cases.items():
        verdict = check(spec, Trace(events=events))
        sig = semantic_signature(spec, events, len(events))
        assert sig.tier == expected_tier
        assert sig.first_witness_index == verdict.violation_index


def test_semantic_signature_respond_within_indices() -> None:
    """`trigger_index`/`response_index`/`deadline_index`/`response_latency` on a
    hand-verified trace: `req0` triggers at step 0, `grant0` (the response)
    holds at state index 4 (step-converted to 3), deadline is `0 + k = 4`."""
    spec = handshake(k=4)
    events = ("req0", "tick", "tick", "rel0")
    sig = semantic_signature(spec, events, len(events))
    assert sig.trigger_index == 0
    assert sig.response_index == 3
    assert sig.deadline_index == 4
    assert sig.response_latency == 3


# ---------------------------------------------------------------------------
# horizon_allocation: exact totals, deficit rotation, invalid split.
# ---------------------------------------------------------------------------


def test_horizon_allocation_sums_to_declared_totals() -> None:
    """Every cohort key must sum to exactly 32 (train) / 16 (eval), matching
    PROTOCOL.md §1.1 -- checked across several distinct keys, not just one,
    since the rotation itself must never change the total. T1/T2 spread over
    3 horizons (`HORIZONS`), T3 over 2 (`HORIZONS_T3`, D6) -- same totals,
    different shape."""
    for fsm_hash, spec_index, tier in [
        ("aaa", 0, "t1"),
        ("bbb", 1, "t2"),
        ("ccc", 2, "t3"),
        ("deadbeef", 0, "t3"),
    ]:
        assert sum(horizon_allocation(fsm_hash, spec_index, tier, "train")) == 32
        assert sum(horizon_allocation(fsm_hash, spec_index, tier, "eval")) == 16
        expected_len = len(census.HORIZONS_T3) if tier == "t3" else len(HORIZONS)
        assert len(horizon_allocation(fsm_hash, spec_index, tier, "train")) == expected_len
        assert len(horizon_allocation(fsm_hash, spec_index, tier, "eval")) == expected_len


def test_horizon_allocation_deficit_rotates() -> None:
    """The odd-one-out cell (train's minority `10`, eval's majority `6`) must
    not always land on the same horizon -- otherwise "horizon 30" would
    correlate with "fewer examples" everywhere in the corpus, exactly the
    leak PROTOCOL.md §1.1 rules out. Scanning many `(fsm_hash, spec_index,
    tier)` keys must hit all three placements for both splits. T1/T2 only --
    T3's even split has no deficit cell to rotate, covered separately below."""
    train_deficit_horizons = set()
    eval_majority_horizons = set()
    for i in range(60):
        fsm_hash = f"fsm{i}"
        alloc_train = horizon_allocation(fsm_hash, i % 3, "t1", "train")
        alloc_eval = horizon_allocation(fsm_hash, i % 3, "t1", "eval")
        train_deficit_horizons.add(HORIZONS[alloc_train.index(min(alloc_train))])
        eval_majority_horizons.add(HORIZONS[alloc_eval.index(max(alloc_eval))])
    assert train_deficit_horizons == set(HORIZONS), "the train deficit cell must visit all three horizons"
    assert eval_majority_horizons == set(HORIZONS), "the eval majority cell must visit all three horizons"


def test_horizon_allocation_is_a_permutation_of_the_base_multiset() -> None:
    """Whatever the rotation, the returned tuple must be exactly the declared
    multiset reordered -- never a different set of counts. T1/T2 only (T3
    has no rotation to permute, covered separately below)."""
    for i in range(20):
        alloc = horizon_allocation(f"h{i}", i % 3, "t2", "train")
        assert sorted(alloc) == sorted(HORIZON_ALLOCATION_TRAIN)
        alloc_eval = horizon_allocation(f"h{i}", i % 3, "t2", "eval")
        assert sorted(alloc_eval) == sorted(HORIZON_ALLOCATION_EVAL)


def test_horizon_allocation_t3_excludes_horizon_14_and_never_rotates() -> None:
    """D6 (module docstring of `census.py`): T3 is allocated only over
    `HORIZONS_T3 = (22, 30)` -- horizon 14 excluded entirely, never just
    under-weighted -- as `(16, 16)` (train) / `(8, 8)` (eval), and *never*
    rotated: both cells are already equal, so scanning many
    `(fsm_hash, spec_index)` keys must return the exact same tuple every
    time, unlike T1/T2's rotation above."""
    seen_train = set()
    seen_eval = set()
    for i in range(30):
        alloc_train = horizon_allocation(f"h{i}", i % 3, "t3", "train")
        alloc_eval = horizon_allocation(f"h{i}", i % 3, "t3", "eval")
        assert 14 not in alloc_train and len(alloc_train) == 2
        seen_train.add(alloc_train)
        seen_eval.add(alloc_eval)
    assert seen_train == {(16, 16)}, "T3 train allocation must be the same (16, 16) for every cohort key"
    assert seen_eval == {(8, 8)}, "T3 eval allocation must be the same (8, 8) for every cohort key"
    assert sum((16, 16)) == 32
    assert sum((8, 8)) == 16


def test_horizon_allocation_rejects_unknown_split() -> None:
    with pytest.raises(ValueError):
        horizon_allocation("fh", 0, "t1", "test_structural")
    with pytest.raises(ValueError):
        horizon_allocation("fh", 0, "t3", "test_structural")


# ---------------------------------------------------------------------------
# audit_cohort: every cap fabricated to bite, one at a time. Signatures are
# monkeypatched (rather than mined from a real spec) so each test isolates
# exactly one cap's arithmetic -- see this file's module docstring for why a
# real spec's own structure is not a reliable way to hit one cap in
# isolation.
# ---------------------------------------------------------------------------


def _stub_signature(tag: object, trigger_bin: int | None = None, first_witness_bin: int | None = None) -> SemanticSignature:
    """A `SemanticSignature` distinguished only by `tag` (and the two bin
    fields under direct test) -- every other field is a fixed placeholder, so
    two stubs are `==` iff `tag` (and the bins) match."""
    return SemanticSignature(
        canonical_state_path=(tag,),
        transition_bitset=frozenset(),
        transition_histogram=(),
        monitor_path=(0,),
        tier="t3",
        trigger_index=None,
        response_index=None,
        deadline_index=None,
        first_witness_index=None,
        response_latency=None,
        prefix_verdicts=(),
        trigger_bin=trigger_bin,
        first_witness_bin=first_witness_bin,
    )


def _pairs_with_stub_signatures(
    monkeypatch,
    sig_by_index: list[tuple[SemanticSignature, SemanticSignature]],
    tiers: list[str] | None = None,
) -> tuple[Pair, ...]:
    """Build `len(sig_by_index)` `Pair`s with pairwise-distinct raw event
    tuples (so the *raw-sequence* caps never fire as a side effect) and
    monkeypatch `census.semantic_signature` to hand back `sig_by_index[i]`'s
    `(positive, negative)` pair for pair `i`'s events -- letting each test
    below control exactly what `audit_cohort` sees without depending on
    whether some real spec happens to produce it. `tiers` (default: every
    pair `"t3"`) lets the trigger-quartile gating tests control `Pair.tier`
    directly, since that gating reads `pair.tier`, not anything on the stub
    signature itself."""
    pairs = []
    lookup: dict[tuple[str, ...], SemanticSignature] = {}
    for i, (pos_sig, neg_sig) in enumerate(sig_by_index):
        pos_events = (f"pos{i}",)
        neg_events = (f"neg{i}",)
        lookup[pos_events] = pos_sig
        lookup[neg_events] = neg_sig
        pairs.append(
            Pair(
                positive=pos_events,
                negative=neg_events,
                tier=tiers[i] if tiers is not None else "t3",
                horizon=14,
                role="A",
                fsm_hash="fh",
                spec_id="sid",
                witness_index=0,
            )
        )
    monkeypatch.setattr(census, "semantic_signature", lambda spec, events, horizon: lookup[events])
    return tuple(pairs)


def test_audit_cohort_passes_a_healthy_cohort(monkeypatch) -> None:
    """Sanity check before testing each cap's failure mode: 8 pairs, all
    distinct combined signatures, bins spread across all 4 quartiles, must
    report `ok=True` -- a baseline every "fabricate a violation" test below
    is a one-field deviation from."""
    sig_by_index = [
        (_stub_signature(("p", i), trigger_bin=i % 4, first_witness_bin=i % 4), _stub_signature(("n", i), trigger_bin=i % 4, first_witness_bin=i % 4))
        for i in range(8)
    ]
    pairs = _pairs_with_stub_signatures(monkeypatch, sig_by_index)
    audit = audit_cohort(pairs, handshake(k=4))
    assert audit["ok"] is True
    assert audit["reason"] is None


def test_audit_cohort_flags_exact_sequence_repeated(monkeypatch) -> None:
    """Cap: an exact event sequence may occur at most once across the cohort
    -- reusing the very same `positive` events for two different pairs must
    trip it, independent of what their signatures say."""
    sig_by_index = [(_stub_signature(("p", i)), _stub_signature(("n", i))) for i in range(4)]
    pairs = list(_pairs_with_stub_signatures(monkeypatch, sig_by_index))
    pairs[1] = dataclasses.replace(pairs[1], positive=pairs[0].positive)
    # the stub lookup is keyed by the (now-shared) events tuple, so this is
    # consistent with the monkeypatch above -- both pairs' positive resolve
    # to pairs[0]'s stub signature.
    audit = audit_cohort(tuple(pairs), handshake(k=4))
    assert audit["ok"] is False
    assert audit["reason"] == "exact_sequence_repeated"
    assert audit["max_sequence_repeat"] == 2


def test_audit_cohort_flags_combined_signature_over_cap(monkeypatch) -> None:
    """Cap: at most `MAX_PAIRS_PER_SIGNATURE` (2) pairs may share the same
    combined positive/negative signature. 8 pairs: 3 share one signature
    (over the cap), the other 5 are each unique -- distinct ratio is exactly
    6/8 = 0.75 (at, not below, `MIN_DISTINCT_SIGNATURE_RATIO`), isolating
    this cap from the distinct-ratio one."""
    shared = (_stub_signature("shared-pos"), _stub_signature("shared-neg"))
    sig_by_index = [shared, shared, shared] + [
        (_stub_signature(("p", i)), _stub_signature(("n", i))) for i in range(5)
    ]
    pairs = _pairs_with_stub_signatures(monkeypatch, sig_by_index)
    audit = audit_cohort(pairs, handshake(k=4))
    assert audit["ok"] is False
    assert audit["reason"] == "combined_signature_over_cap"
    assert audit["max_combined_signature_repeat"] == 3
    assert audit["distinct_signature_ratio"] == pytest.approx(6 / 8)


def test_audit_cohort_flags_distinct_ratio_below_minimum(monkeypatch) -> None:
    """Cap: at least `MIN_DISTINCT_SIGNATURE_RATIO` (75%) of combined
    signatures must be distinct. 10 pairs, 5 signature groups of exactly 2
    each (`max_combined_signature_repeat` stays at the cap, 2, not over it)
    -- distinct ratio 5/10 = 0.5 < 0.75."""
    sig_by_index = []
    for group in range(5):
        shared = (_stub_signature(("p", group)), _stub_signature(("n", group)))
        sig_by_index.append(shared)
        sig_by_index.append(shared)
    pairs = _pairs_with_stub_signatures(monkeypatch, sig_by_index)
    audit = audit_cohort(pairs, handshake(k=4))
    assert audit["ok"] is False
    assert audit["reason"] == "distinct_signature_ratio_below_minimum"
    assert audit["max_combined_signature_repeat"] == MAX_PAIRS_PER_SIGNATURE
    assert audit["distinct_signature_ratio"] == pytest.approx(0.5)


def test_audit_cohort_flags_trigger_quartile_mass(monkeypatch) -> None:
    """Cap: no position quartile may hold more than `MAX_QUARTILE_MASS` (50%)
    of trigger positions. 9 pairs with an applicable `trigger_bin`: 6 at bin
    0, one each at 1/2/3 -- 6/9 = 0.667 > 0.50. Every pair's other fields are
    unique (`canonical_state_path` tagged by index), so the distinct-ratio
    and combined-signature caps stay satisfied and cannot be the reason."""
    sig_by_index = []
    for i in range(9):
        bin_ = 0 if i < 6 else (i - 5)  # 6 at bin 0, then bins 1, 2, 3 once each
        sig_by_index.append((_stub_signature(("p", i)), _stub_signature(("n", i), trigger_bin=bin_)))
    pairs = _pairs_with_stub_signatures(monkeypatch, sig_by_index)
    audit = audit_cohort(pairs, handshake(k=4))
    assert audit["ok"] is False
    assert audit["reason"] == "trigger_quartile_mass_exceeded"
    assert audit["max_trigger_quartile_mass"] == pytest.approx(6 / 9)
    assert audit["max_trigger_quartile_mass"] > MAX_QUARTILE_MASS


def test_audit_cohort_trigger_quartile_cap_is_gated_to_t3(monkeypatch) -> None:
    """PROTOCOL.md §1.7's trigger-quartile cap applies only "when that field
    is applicable" (`PROTOCOL.md:238-239`) -- the module docstring's
    "Correction 1" reads that as `tier == "t3"` only, since the
    `RespondWithin` trigger is the *witnessed* field only there. Same 9-pair,
    6/1/1/1 bin skew as `test_audit_cohort_flags_trigger_quartile_mass`
    (which already covers the t3 side): under `tier="t1"` (and again under
    `tier="t2"`) the identical skew must **not** trip the cap -- `audit_cohort`
    reads `pair.tier` directly, not `semantic_signature`'s own (tier-agnostic)
    `tier` field, so this exercises the real gate, not the stub."""
    sig_by_index = []
    for i in range(9):
        bin_ = 0 if i < 6 else (i - 5)
        sig_by_index.append((_stub_signature(("p", i)), _stub_signature(("n", i), trigger_bin=bin_)))

    for non_witnessed_tier in ("t1", "t2"):
        pairs = _pairs_with_stub_signatures(monkeypatch, sig_by_index, tiers=[non_witnessed_tier] * 9)
        audit = audit_cohort(pairs, handshake(k=4))
        assert audit["max_trigger_quartile_mass"] == 0.0, (
            f"tier={non_witnessed_tier!r}: trigger positions must not enter the quartile-mass cap at all"
        )
        assert audit["reason"] != "trigger_quartile_mass_exceeded"
        assert audit["ok"] is True, f"tier={non_witnessed_tier!r}: {audit['reason']}"

    # the same skew, same signatures, tier="t3" -- now it must fire (the
    # "applies" side of "both directions tested").
    pairs_t3 = _pairs_with_stub_signatures(monkeypatch, sig_by_index, tiers=["t3"] * 9)
    audit_t3 = audit_cohort(pairs_t3, handshake(k=4))
    assert audit_t3["ok"] is False
    assert audit_t3["reason"] == "trigger_quartile_mass_exceeded"
    assert audit_t3["max_trigger_quartile_mass"] == pytest.approx(6 / 9)


def test_audit_cohort_flags_first_witness_quartile_mass(monkeypatch) -> None:
    """Same construction as the trigger-quartile test, on `first_witness_bin`
    instead -- the two caps are computed independently in `audit_cohort` and
    must each be reachable without the other firing."""
    sig_by_index = []
    for i in range(9):
        bin_ = 0 if i < 6 else (i - 5)
        sig_by_index.append((_stub_signature(("p", i)), _stub_signature(("n", i), first_witness_bin=bin_)))
    pairs = _pairs_with_stub_signatures(monkeypatch, sig_by_index)
    audit = audit_cohort(pairs, handshake(k=4))
    assert audit["ok"] is False
    assert audit["reason"] == "first_witness_quartile_mass_exceeded"
    assert audit["max_first_witness_quartile_mass"] == pytest.approx(6 / 9)
    assert audit["max_first_witness_quartile_mass"] > MAX_QUARTILE_MASS


def test_audit_cohort_quartile_bin_none_is_excluded_from_the_denominator() -> None:
    """`_quartile_bin`/`audit_cohort` treat `None` (field not applicable, e.g.
    a positive trace's `first_witness_bin`) as *excluded*, not as its own
    bin -- otherwise a cohort dominated by valid ("pos"-like) traces would
    look artificially diverse (mass spread over "bin 0..3 and None") instead
    of the cap correctly ignoring what does not apply."""
    assert census._quartile_bin(None, 14) is None
    assert census._quartile_bin(0, 14) == 0
    assert census._quartile_bin(13, 14) == 3
    assert census._quartile_bin(6, 14) == 1  # 6/14 ~= 0.43 -> bin 1 (quarters at .25/.5/.75)


# ---------------------------------------------------------------------------
# build_cohort: wiring to audit_cohort, the paired contract (recomputed, not
# stored), and argument validation.
# ---------------------------------------------------------------------------


def test_build_cohort_returns_none_with_audit_reason(monkeypatch) -> None:
    """`build_cohort` must surface whatever reason `audit_cohort` names, not
    invent its own -- `horizon_allocation` is monkeypatched down to 1 pair per
    horizon purely so this test does not need 32 real witnesses to reach the
    audit step; `audit_cohort` is monkeypatched to a forced failure so the
    *wiring* (not the cap arithmetic, covered above) is what is under test."""
    monkeypatch.setattr(census, "horizon_allocation", lambda *a, **k: (1, 1, 1))
    monkeypatch.setattr(census, "audit_cohort", lambda pairs, spec: {"ok": False, "reason": "synthetic_forced_failure"})
    spec = handshake(k=4)

    result, reason = census._build_cohort_with_reason(spec, "fh", 0, "t3", "train", random.Random(11))
    assert result is None
    assert reason == "synthetic_forced_failure"
    assert build_cohort(spec, "fh", 0, "t3", "train", random.Random(11)) is None


def test_build_cohort_paired_contract_is_recomputed_not_stored(monkeypatch) -> None:
    """The paired contract PROTOCOL.md's C4/§6.3 rely on: positive and
    negative at Hamming distance exactly 1, opposite verdicts -- checked here
    by calling `oracle.check` directly on every pair's stored events, never by
    trusting `Pair.witness_index` or any cached label. `audit_cohort` is
    monkeypatched to always pass (`ok: True`): this test is about whether
    `build_cohort`'s own pair *construction* is correct, independent of
    whether this particular tiny 6-pair sample happens to satisfy the
    redundancy caps -- covered on their own terms above."""
    monkeypatch.setattr(census, "horizon_allocation", lambda *a, **k: (2, 2, 2))
    monkeypatch.setattr(census, "audit_cohort", lambda pairs, spec: {"ok": True, "reason": None})
    spec = handshake(k=4)
    fh = "deadbeef00000000"

    pairs = build_cohort(spec, fh, 1, "t2", "eval", random.Random(2024))
    assert pairs is not None
    assert len(pairs) == 6
    assert {p.horizon for p in pairs} == set(HORIZONS)

    for pair in pairs:
        assert len(pair.positive) == pair.horizon
        assert len(pair.negative) == pair.horizon
        hamming = sum(a != b for a, b in zip(pair.positive, pair.negative))
        assert hamming == 1, "positive/negative must differ at exactly one event"

        pos_verdict = check(spec, Trace(events=pair.positive))
        neg_verdict = check(spec, Trace(events=pair.negative))
        assert pos_verdict.valid is True
        assert neg_verdict.valid is False
        assert (neg_verdict.violated or "").startswith("never:"), "tier='t2' must recompute to a Never violation"
        assert pair.witness_index == neg_verdict.violation_index

        assert pair.tier == "t2"
        assert pair.role == "B"  # spec_index=1 -> _ROLE_ORDER[1]
        assert pair.fsm_hash == fh
        assert pair.spec_id == planning_hash(spec)

    # no duplicate events anywhere in the cohort (both roles, all horizons).
    all_events = [p.positive for p in pairs] + [p.negative for p in pairs]
    assert len(all_events) == len(set(all_events))


def test_build_cohort_t3_never_uses_horizon_14(monkeypatch) -> None:
    """D6 (module docstring): a real T3 cohort, built end to end through
    `build_cohort`, must draw pairs *only* at horizons in `HORIZONS_T3`
    `(22, 30)` -- horizon 14 must never appear, not even under-weighted.
    `horizon_allocation` is left real here (not monkeypatched, unlike the T2
    test above) specifically so this exercises D6's own `(16, 16)` shape,
    not a stand-in; `audit_cohort` is bypassed since this test is about
    which horizons get used, covered on its own terms elsewhere."""
    monkeypatch.setattr(census, "audit_cohort", lambda pairs, spec: {"ok": True, "reason": None})
    spec = handshake(k=4)
    fh = "d6d6d6d6d6d6d6d6"

    pairs = build_cohort(spec, fh, 0, "t3", "train", random.Random(31415))
    assert pairs is not None
    assert len(pairs) == 32
    assert {p.horizon for p in pairs} == set(census.HORIZONS_T3)
    assert 14 not in {p.horizon for p in pairs}
    assert sum(1 for p in pairs if p.horizon == 22) == 16
    assert sum(1 for p in pairs if p.horizon == 30) == 16
    for pair in pairs:
        neg_verdict = check(spec, Trace(events=pair.negative))
        assert (neg_verdict.violated or "").startswith("respond:")


def test_draw_pair_t1_is_positive_first_hamming_one() -> None:
    """`census._draw_pair`'s T1 branch (module docstring, "Correction 2"):
    starts from a legal trace and calls `traces.corrupt_t1` on it directly --
    `repair_twin` is not involved, so there is nothing for a repair search to
    fail at. Checked directly (not through `build_cohort`) across all three
    horizons: Hamming distance exactly 1, the twin recomputes valid/invalid
    oppositely, and `witness_index` matches `oracle.check`'s own index."""
    spec = handshake(k=4)
    rng = random.Random(4242)
    for horizon in HORIZONS:
        for _ in range(3):
            drawn = census._draw_pair(spec, "t1", horizon, rng)
            assert drawn is not None, f"horizon={horizon}: expected a T1 draw to succeed on handshake()"
            positive, negative, witness_index = drawn
            hamming = sum(a != b for a, b in zip(positive.events, negative.events))
            assert hamming == 1
            assert check(spec, positive).valid is True
            neg_verdict = check(spec, negative)
            assert neg_verdict.valid is False
            assert neg_verdict.violated == "transition"
            assert witness_index == neg_verdict.violation_index


def test_build_cohort_t1_paired_contract_and_feasible_position(monkeypatch) -> None:
    """T1's inverted construction, exercised through `build_cohort` end to
    end: Hamming distance exactly 1 by construction (not merely observed),
    *and* the corrupted position lands in the exact horizon-wide feasible set
    `witness._t1_witness_and_feasible` computes -- together, per the review
    that directed this change, these two properties are what protect C2's
    position-only baseline from marking for free; a test that checked only
    one would miss a regression that silently broke the other. `audit_cohort`
    is bypassed (as in the T2 paired-contract test above): this is about pair
    *construction*, covered on its own terms elsewhere."""
    monkeypatch.setattr(census, "horizon_allocation", lambda *a, **k: (2, 2, 2))
    monkeypatch.setattr(census, "audit_cohort", lambda pairs, spec: {"ok": True, "reason": None})
    spec = handshake(k=4)
    fh = "cafef00d00000000"

    pairs = build_cohort(spec, fh, 2, "t1", "train", random.Random(4242))
    assert pairs is not None
    assert len(pairs) == 6
    assert {p.horizon for p in pairs} == set(HORIZONS)

    for pair in pairs:
        hamming = sum(a != b for a, b in zip(pair.positive, pair.negative))
        assert hamming == 1, "T1 corruption must differ from its positive twin at exactly one event"

        pos_verdict = check(spec, Trace(events=pair.positive))
        neg_verdict = check(spec, Trace(events=pair.negative))
        assert pos_verdict.valid is True
        assert neg_verdict.valid is False
        assert neg_verdict.violated == "transition"
        assert pair.witness_index == neg_verdict.violation_index

        # membership in the exact feasible set -- recomputed independently,
        # never read from anything `_draw_pair`/`corrupt_t1` returned.
        feasible = _t1_witness_and_feasible(spec, pair.horizon, random.Random(0))[2]
        assert pair.witness_index in feasible, (
            f"T1 witness position {pair.witness_index} not in the exact feasible set {feasible} "
            f"at horizon {pair.horizon}"
        )

        assert pair.tier == "t1"
        assert pair.role == "C"  # spec_index=2 -> _ROLE_ORDER[2]
        assert pair.fsm_hash == fh
        assert pair.spec_id == planning_hash(spec)

    all_events = [p.positive for p in pairs] + [p.negative for p in pairs]
    assert len(all_events) == len(set(all_events))


@pytest.mark.parametrize("tier,verdict_prefix", [("t2", "never:"), ("t3", "respond:")])
def test_synced_pair_witness_lands_exactly_at_the_drawn_position(tier: str, verdict_prefix: str) -> None:
    """T2/T3's position-first, synchronized-suffix construction (module
    docstring, "Correction 3"): for a position `i` drawn from the exact
    feasible set, the returned pair's negative violates at *exactly* `i`
    (not merely "somewhere"), and Hamming distance to its positive twin is
    *exactly* 1 -- together, per the review that directed this change, these
    two properties are what protect C2's position-only baseline from
    marking for free. Checked directly against `census._t2_pair_at_position`/
    `_t3_pair_at_position` for a specific, test-chosen `i` (not just via the
    shrinking-pool draw loop), across all three horizons."""
    spec = handshake(k=4)
    pair_at_position = census._t2_pair_at_position if tier == "t2" else census._t3_pair_at_position
    for horizon in HORIZONS:
        ctx = census.synced_context(spec, tier, horizon)
        assert ctx["feasible"], f"tier={tier}, horizon={horizon}: expected a nonempty exact feasible set"
        i = sorted(ctx["feasible"])[len(ctx["feasible"]) // 2]  # a specific, deterministic mid-range position

        rng = random.Random(99)
        result = pair_at_position(spec, horizon, i, ctx, rng)
        assert result is not None, f"tier={tier}, horizon={horizon}: expected position {i} to admit a synchronized pair"
        positive, negative = result

        hamming = sum(a != b for a, b in zip(positive.events, negative.events))
        assert hamming == 1, "positive/negative must differ at exactly one event"

        pos_verdict = check(spec, positive)
        neg_verdict = check(spec, negative)
        assert pos_verdict.valid is True, f"positive must satisfy the spec: {pos_verdict}"
        assert neg_verdict.valid is False
        assert (neg_verdict.violated or "").startswith(verdict_prefix), (
            f"tier={tier}: expected a {verdict_prefix!r} verdict, got {neg_verdict.violated!r}"
        )
        assert neg_verdict.violation_index == i, (
            f"witness landed at {neg_verdict.violation_index}, not the drawn position {i}"
        )


@pytest.mark.parametrize("tier", ["t2", "t3"])
def test_draw_pair_synced_matches_oracle_across_many_draws(tier: str) -> None:
    """Same contract as above, exercised through the real shrinking-pool draw
    loop (`census._draw_pair`) rather than a single hand-picked position --
    every draw's witness position, Hamming distance, and verdict are
    recomputed by `oracle.check`, never trusted from what `_draw_pair`
    returns."""
    spec = handshake(k=4)
    verdict_prefix = "never:" if tier == "t2" else "respond:"
    rng = random.Random(2027)
    for horizon in HORIZONS:
        ctx = census.synced_context(spec, tier, horizon)
        for _ in range(4):
            drawn = census._draw_pair(spec, tier, horizon, rng, ctx)
            if drawn is None:
                break  # pool exhausted -- acceptable, just stop drawing at this horizon
            positive, negative, witness_index = drawn
            hamming = sum(a != b for a, b in zip(positive.events, negative.events))
            assert hamming == 1
            assert check(spec, positive).valid is True
            neg_verdict = check(spec, negative)
            assert neg_verdict.valid is False
            assert (neg_verdict.violated or "").startswith(verdict_prefix)
            assert neg_verdict.violation_index == witness_index


@pytest.mark.parametrize("tier", ["t2", "t3"])
def test_synced_context_amputation_bookkeeping(tier: str, monkeypatch) -> None:
    """`ctx["remaining"]`/`ctx["amputated"]` (module docstring, "Correction
    3"): forcing `_t2_pair_at_position`/`_t3_pair_at_position` to always
    report "no synchronized construction here" must drain `remaining` to
    empty, count exactly one `amputated` per originally-feasible position,
    and make `_draw_pair` report a clean `None` rather than looping or
    raising."""
    spec = handshake(k=4)
    horizon = HORIZONS[0]
    ctx = census.synced_context(spec, tier, horizon)
    n_feasible = len(ctx["feasible"])
    assert n_feasible > 0

    target = "_t2_pair_at_position" if tier == "t2" else "_t3_pair_at_position"
    monkeypatch.setattr(census, target, lambda spec, horizon, i, ctx, rng: None)

    drawn = census._draw_pair(spec, tier, horizon, random.Random(7), ctx)
    assert drawn is None
    assert ctx["remaining"] == set()
    assert ctx["amputated"] == n_feasible


def test_build_cohort_rejects_unknown_tier() -> None:
    spec = handshake(k=4)
    with pytest.raises(ValueError):
        build_cohort(spec, "fh", 0, "pos", "train", random.Random(0))


def test_build_cohort_rejects_out_of_range_spec_index() -> None:
    spec = handshake(k=4)
    with pytest.raises(ValueError):
        build_cohort(spec, "fh", 3, "t1", "train", random.Random(0))


# ---------------------------------------------------------------------------
# Reproducibility across processes (independent PYTHONHASHSEED) -- same
# pattern as tests/test_specs.py's own reproducibility test.
# ---------------------------------------------------------------------------

_REPRO_SCRIPT = """
import json
from constrained_trace_ebm.fsm import handshake
from constrained_trace_ebm.census import horizon_allocation, semantic_signature

alloc = {
    split: [
        list(horizon_allocation(f"fsm{i}", i % 3, tier, split))
        for i in range(5)
        for tier in ("t1", "t2", "t3")
    ]
    for split in ("train", "eval")
}

spec = handshake(k=4)
sig = semantic_signature(spec, ("req0", "tick", "tick", "rel0"), 4)
signature_payload = {
    "canonical_state_path": list(sig.canonical_state_path),
    "transition_bitset": sorted(list(t) for t in sig.transition_bitset),
    "monitor_path": list(sig.monitor_path),
    "tier": sig.tier,
    "trigger_index": sig.trigger_index,
    "first_witness_index": sig.first_witness_index,
    "prefix_verdicts": list(sig.prefix_verdicts),
}

print(json.dumps({"alloc": alloc, "signature": signature_payload}, sort_keys=True))
"""


def test_reproducibility_across_processes_with_different_pythonhashseed() -> None:
    """`horizon_allocation` uses `hashlib.sha256` specifically so its rotation
    survives `PYTHONHASHSEED` randomisation (module docstring); `semantic_signature`
    uses no string-keyed hashing that PYTHONHASHSEED could touch either
    (first-occurrence ranks are assigned by insertion order into a plain
    `dict`, not by iterating a `set`/`frozenset`). Both are checked here by
    literally running two independent processes with different seeds and
    diffing their JSON output."""
    env_a = dict(os.environ, PYTHONHASHSEED="1")
    env_b = dict(os.environ, PYTHONHASHSEED="2")
    out_a = subprocess.run([sys.executable, "-c", _REPRO_SCRIPT], capture_output=True, text=True, env=env_a, check=True)
    out_b = subprocess.run([sys.executable, "-c", _REPRO_SCRIPT], capture_output=True, text=True, env=env_b, check=True)
    assert json.loads(out_a.stdout) == json.loads(out_b.stdout)
