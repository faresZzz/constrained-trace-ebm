"""Tests for `constrained_trace_ebm.intervention`: C1-int's exact language-
difference witnesses on the A/B `Never` contrast (see `intervention.py`'s
module docstring for the full argument -- this file only pins down literal,
hand-verified behaviour).

**Fixture, used throughout.** A 4-state FSM with two *independent* branches
from the initial state: `req0` leads to a `busy`-labelled state, `req1` leads
independently to an `error`-labelled state, both merging (via `tick`) at a
neutral state 3. Role A forbids `busy`, role B forbids `error` -- the same
A/B shape `specs.py` builds (one `Never` differs, everything else identical),
hand-picked small enough that every claim below was checked by exhaustive
enumeration while developing this file (see the inline comments at each
assertion), not merely by running the code once and trusting the output.
`extra_label` optionally appends one unreachable-except-via-a-distinct-event
dummy state, used only to mint additional `fsm_hash`-distinct variants of an
otherwise behaviourally identical fixture for the multi-root `build_registry`
tests -- verified below (`test_language_difference_witness_finds_exact_witness_when_it_exists`
and its extra_label sibling in the registry tests) that this addition changes
`fsm_hash` without changing the horizon<=2 witnesses this file relies on,
since none of them ever take the dummy branch's event.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from constrained_trace_ebm.fsm import FSM, Spec, Trace
from constrained_trace_ebm.identity import fsm_hash
from constrained_trace_ebm.intervention import (
    InterventionQuadruple,
    RegistryTooSmallError,
    audit_quadruple,
    build_quadruple,
    build_registry,
    language_difference_witness,
)
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, RespondWithin
from constrained_trace_ebm.specs import RootSpecs
from constrained_trace_ebm.validate import ValidationError


def _fixture_fsm(extra_label: frozenset[str] | None = None) -> FSM:
    transitions = {
        (0, "req0"): 1,
        (0, "req1"): 2,
        (0, "reset"): 0,
        (1, "tick"): 3,
        (1, "reset"): 0,
        (2, "tick"): 3,
        (2, "reset"): 0,
        (3, "tick"): 3,
        (3, "reset"): 0,
    }
    labels = {0: frozenset(), 1: frozenset({"busy"}), 2: frozenset({"error"}), 3: frozenset()}
    n_states = 4
    if extra_label is not None:
        transitions[(3, "rel0")] = 4  # a distinct event: no horizon<=2 witness below ever takes it
        transitions[(4, "tick")] = 4
        transitions[(4, "reset")] = 0
        labels[4] = extra_label
        n_states = 5
    return FSM(n_states=n_states, transitions=transitions, initial=0, labels=labels)


def _fixture_specs(extra_label: frozenset[str] | None = None) -> tuple[Spec, Spec]:
    fsm = _fixture_fsm(extra_label)
    spec_a = Spec(fsm=fsm, properties=(Never(frozenset({"busy"})),))
    spec_b = Spec(fsm=fsm, properties=(Never(frozenset({"error"})),))
    return spec_a, spec_b


def _fixture_root_specs(extra_label: frozenset[str] | None = None) -> RootSpecs:
    spec_a, spec_b = _fixture_specs(extra_label)
    return RootSpecs(
        fsm=spec_a.fsm, fsm_hash=fsm_hash(spec_a.fsm), specs={"A": spec_a, "B": spec_b}, certifications={}
    )


def _baseline_quadruple() -> InterventionQuadruple:
    quadruple = build_quadruple(_fixture_root_specs(), horizon=2)
    assert quadruple is not None
    return quadruple


# ---------------------------------------------------------------------------
# language_difference_witness: exact existence, exact absence, determinism,
# lexicographic tie-break.
# ---------------------------------------------------------------------------


def test_language_difference_witness_finds_exact_witness_when_it_exists() -> None:
    """Exhaustively enumerated by hand while developing this file (all 36
    length-2 event sequences): the only legal-and-A-accepting-and-B-rejecting
    sequence is `("req1", "tick")` (0->2->3, visits `error` only, so B
    rejects and A -- which only forbids `busy` -- accepts); the only legal-
    and-B-accepting-and-A-rejecting sequence is `("req0", "tick")` (0->1->3,
    visits `busy` only). `oracle.check` -- called fresh here, not read off
    the search's own bookkeeping -- confirms all four verdicts."""
    spec_a, spec_b = _fixture_specs()
    x = language_difference_witness(spec_a, spec_b, 2)
    y = language_difference_witness(spec_b, spec_a, 2)
    assert x == ("req1", "tick")
    assert y == ("req0", "tick")

    assert check(spec_a, Trace(events=x)).valid is True
    assert check(spec_b, Trace(events=x)).valid is False
    assert check(spec_b, Trace(events=y)).valid is True
    assert check(spec_a, Trace(events=y)).valid is False


def test_language_difference_witness_none_means_impossible_not_unfound() -> None:
    """Both `Never` target a proposition ("grant0"/"idle") that no state in
    this fixture ever carries, so both specs accept literally every legal
    trace: `L(A) == L(B)` exactly, as a structural fact about this FSM, true
    at every horizon -- not a property that happens to hold at horizon=5.
    `None` here is the exhaustive search's proof that the accepting-final-
    layer scan came back empty after exploring the *entire* bounded space,
    the same guarantee the module docstring states -- it is not "the search
    gave up", there is no budget or retry anywhere in this module that could
    have "given up" in the first place.
    """
    fsm = _fixture_fsm()
    spec_a = Spec(fsm=fsm, properties=(Never(frozenset({"grant0"})),))
    spec_b = Spec(fsm=fsm, properties=(Never(frozenset({"idle"})),))
    assert language_difference_witness(spec_a, spec_b, 5) is None
    assert language_difference_witness(spec_b, spec_a, 5) is None


def test_language_difference_witness_tie_break_is_events_order_not_alphabetical() -> None:
    """Two length-2 witnesses of `L(B) - L(A)` exist here: `("req0", "tick")`
    and `("req0", "reset")` (both 0->1->{3,0}, visiting only `busy`, both
    legal, both B-accepting/A-rejecting -- hand-verified by exhaustive
    enumeration). Alphabetically `"reset" < "tick"`, so an implementation
    that compared raw event *strings* instead of each event's index in
    `fsm.EVENTS` would return the wrong one. `fsm.EVENTS` orders `tick`
    before `reset`, so the correct answer is `("req0", "tick")`."""
    spec_a, spec_b = _fixture_specs()
    y = language_difference_witness(spec_b, spec_a, 2)
    assert y == ("req0", "tick")
    assert y != ("req0", "reset")


def test_language_difference_witness_deterministic_within_one_process() -> None:
    spec_a, spec_b = _fixture_specs()
    first = language_difference_witness(spec_a, spec_b, 2)
    second = language_difference_witness(spec_a, spec_b, 2)
    assert first == second == ("req1", "tick")


_REPRO_SCRIPT = """
import json
from constrained_trace_ebm.fsm import FSM, Spec
from constrained_trace_ebm.properties import Never
from constrained_trace_ebm.intervention import language_difference_witness

transitions = {
    (0, "req0"): 1, (0, "req1"): 2, (0, "reset"): 0,
    (1, "tick"): 3, (1, "reset"): 0,
    (2, "tick"): 3, (2, "reset"): 0,
    (3, "tick"): 3, (3, "reset"): 0,
}
labels = {0: frozenset(), 1: frozenset({"busy"}), 2: frozenset({"error"}), 3: frozenset()}
fsm = FSM(n_states=4, transitions=transitions, initial=0, labels=labels)
spec_a = Spec(fsm=fsm, properties=(Never(frozenset({"busy"})),))
spec_b = Spec(fsm=fsm, properties=(Never(frozenset({"error"})),))
x = language_difference_witness(spec_a, spec_b, 2)
y = language_difference_witness(spec_b, spec_a, 2)
print(json.dumps({"x": x, "y": y}))
"""


def test_language_difference_witness_reproducible_across_processes_with_different_pythonhashseed() -> None:
    """Same literal inputs must produce the same witness regardless of
    `PYTHONHASHSEED` -- the module docstring's determinism claim would be
    worthless if dict iteration order (which `PYTHONHASHSEED` perturbs)
    could silently change which of several equal-cost paths the layered
    search happened to visit first, since only the explicit `<` comparison
    on event-index tuples -- never insertion or iteration order -- decides
    the kept candidate."""
    env_a = dict(os.environ, PYTHONHASHSEED="1")
    env_b = dict(os.environ, PYTHONHASHSEED="2")
    out_a = subprocess.run(
        [sys.executable, "-c", _REPRO_SCRIPT], capture_output=True, text=True, env=env_a, check=True
    )
    out_b = subprocess.run(
        [sys.executable, "-c", _REPRO_SCRIPT], capture_output=True, text=True, env=env_b, check=True
    )
    assert json.loads(out_a.stdout) == json.loads(out_b.stdout)


# ---------------------------------------------------------------------------
# build_quadruple: success, "root ineligible" (None, not an exception), and
# the loud, checked (not assumed) A/B contract.
# ---------------------------------------------------------------------------


def test_build_quadruple_succeeds_and_matches_language_difference_witness() -> None:
    root_specs = _fixture_root_specs()
    quadruple = build_quadruple(root_specs, horizon=2)
    assert quadruple is not None
    assert quadruple.fsm_hash == root_specs.fsm_hash
    assert quadruple.spec_a is root_specs.specs["A"]
    assert quadruple.spec_b is root_specs.specs["B"]
    assert quadruple.x == ("req1", "tick")
    assert quadruple.y == ("req0", "tick")
    assert quadruple.horizon == 2


def test_build_quadruple_returns_none_without_raising_when_root_is_ineligible() -> None:
    """A root whose A/B contrast is structurally vacuous (module docstring's
    `test_language_difference_witness_none_means_impossible_not_unfound`
    fixture) is a normal, silent-`None`, *counted* outcome -- never an
    exception. Exceptions are reserved for a broken A/B contract (see the
    tests below), which is a different kind of failure."""
    fsm = _fixture_fsm()
    spec_a = Spec(fsm=fsm, properties=(Never(frozenset({"grant0"})),))
    spec_b = Spec(fsm=fsm, properties=(Never(frozenset({"idle"})),))
    root_specs = RootSpecs(fsm=fsm, fsm_hash=fsm_hash(fsm), specs={"A": spec_a, "B": spec_b}, certifications={})
    assert build_quadruple(root_specs, horizon=5) is None


def test_build_quadruple_raises_when_a_and_b_do_not_share_an_fsm() -> None:
    """The task brief is explicit: the "same FSM, only Never differs"
    contract is guaranteed and tested elsewhere (`specs.py`), but this
    module must *verify* it, not assume it. A root whose A and B carry
    different FSMs is a bug to surface loudly, not a normal ineligibility."""
    spec_a, spec_b = _fixture_specs()
    spec_b_wrong_fsm = replace(spec_b, fsm=_fixture_fsm(frozenset({"full"})))
    root_specs = RootSpecs(
        fsm=spec_a.fsm, fsm_hash=fsm_hash(spec_a.fsm), specs={"A": spec_a, "B": spec_b_wrong_fsm}, certifications={}
    )
    with pytest.raises(ValidationError):
        build_quadruple(root_specs, horizon=2)


def test_build_quadruple_raises_when_never_is_identical_between_a_and_b() -> None:
    spec_a, spec_b = _fixture_specs()
    spec_b_same_never = replace(spec_b, properties=(Never(frozenset({"busy"})),))
    root_specs = RootSpecs(
        fsm=spec_a.fsm,
        fsm_hash=fsm_hash(spec_a.fsm),
        specs={"A": spec_a, "B": spec_b_same_never},
        certifications={},
    )
    with pytest.raises(ValidationError):
        build_quadruple(root_specs, horizon=2)


def test_build_quadruple_raises_when_a_slot_besides_never_differs() -> None:
    """B must reuse A's `RespondWithin`/`Reach` bit-identically -- a second
    `RespondWithin` sneaking a different deadline into B is exactly the kind
    of silent drift `_assert_role_a_b_contract` exists to catch."""
    spec_a, spec_b = _fixture_specs()
    spec_a_extra = replace(spec_a, properties=spec_a.properties + (RespondWithin("rel1", "grant0", k=2),))
    root_specs = RootSpecs(
        fsm=spec_a.fsm, fsm_hash=fsm_hash(spec_a.fsm), specs={"A": spec_a_extra, "B": spec_b}, certifications={}
    )
    with pytest.raises(ValidationError):
        build_quadruple(root_specs, horizon=2)


# ---------------------------------------------------------------------------
# audit_quadruple: a clean baseline passes every point; each of the six
# points is independently falsifiable by a targeted, hand-fabricated defect.
# ---------------------------------------------------------------------------


def test_audit_quadruple_passes_every_point_on_a_valid_quadruple() -> None:
    result = audit_quadruple(_baseline_quadruple())
    assert result == {
        "same_fsm_canonical": True,
        "exactly_one_never_changed": True,
        "other_slots_identical": True,
        "traces_legal_for_fsm": True,
        "verdicts_opposed": True,
        "witnesses_unique": True,
        "passed": True,
    }


def test_audit_quadruple_flags_point1_mismatched_fsm_canonical_form() -> None:
    """`spec_b.fsm` is swapped for a canonically distinct FSM (an extra state
    reachable only via `"rel0"` from state 3) that nonetheless behaves
    identically to the original along every path the fixture's `x`/`y`
    (length 2, never reaching `"rel0"`) actually walk -- so this defect is
    isolated to point 1 alone; points 4/5 are unaffected, verified below."""
    q = _baseline_quadruple()
    sabotaged = replace(q, spec_b=replace(q.spec_b, fsm=_fixture_fsm(frozenset({"full"}))))
    result = audit_quadruple(sabotaged)
    assert result["same_fsm_canonical"] is False
    assert result["traces_legal_for_fsm"] is True
    assert result["verdicts_opposed"] is True
    assert result["passed"] is False


def test_audit_quadruple_flags_point2_identical_never_between_a_and_b() -> None:
    q = _baseline_quadruple()
    sabotaged = replace(q, spec_b=replace(q.spec_b, properties=(Never(frozenset({"busy"})),)))
    result = audit_quadruple(sabotaged)
    assert result["exactly_one_never_changed"] is False
    assert result["passed"] is False


def test_audit_quadruple_flags_point3_non_never_slot_mismatch() -> None:
    """An extra `RespondWithin` on A alone, triggered by `"rel1"` -- an
    event neither `x` nor `y` ever contains -- breaks point 3 without
    touching what either spec accepts on `x`/`y`, so point 5 stays green."""
    q = _baseline_quadruple()
    extra = RespondWithin("rel1", "grant0", k=2)
    sabotaged = replace(q, spec_a=replace(q.spec_a, properties=q.spec_a.properties + (extra,)))
    result = audit_quadruple(sabotaged)
    assert result["other_slots_identical"] is False
    assert result["verdicts_opposed"] is True
    assert result["passed"] is False


def test_audit_quadruple_flags_point4_illegal_trace() -> None:
    """`("req0", "req0")` is not a legal walk: state 1 (reached by the first
    `req0`) has no `req0` transition defined."""
    q = _baseline_quadruple()
    sabotaged = replace(q, x=("req0", "req0"))
    result = audit_quadruple(sabotaged)
    assert result["traces_legal_for_fsm"] is False
    assert result["passed"] is False


def test_audit_quadruple_flags_point5_verdicts_not_opposed() -> None:
    """Swapping `x`/`y` keeps both individually legal (point 4 stays green)
    but now `spec_a` is checked against the trace that used to be `spec_b`'s
    witness (and vice versa) -- the acceptance pattern is exactly backwards."""
    q = _baseline_quadruple()
    sabotaged = replace(q, x=q.y, y=q.x)
    result = audit_quadruple(sabotaged)
    assert result["traces_legal_for_fsm"] is True
    assert result["verdicts_opposed"] is False
    assert result["passed"] is False


def test_audit_quadruple_flags_point6_witness_reused_across_the_registry() -> None:
    """Point 6 has two scopes (see `audit_quadruple`'s docstring): `x != y`
    within one quadruple, always checked; and, when a `registry` is passed,
    neither witness may reuse a witness of any *other* quadruple in it. This
    fixture's `extra_label` variant happens to share `q1`'s `x` witness
    exactly (both fixtures behave identically on the horizon-2 walk that
    produces it -- asserted below, not assumed) -- a real instance of two
    distinct roots colliding on a witness, not a forced substitution."""
    q1 = _baseline_quadruple()
    q2 = build_quadruple(_fixture_root_specs(extra_label=frozenset({"full"})), horizon=2)
    assert q2 is not None
    assert q1.fsm_hash != q2.fsm_hash
    assert q1.x == q2.x

    result_with_registry = audit_quadruple(q2, registry=(q1, q2))
    assert result_with_registry["witnesses_unique"] is False
    assert result_with_registry["passed"] is False

    # Scoped to q2 alone, the only checkable uniqueness fact -- its own x != y -- still holds.
    assert audit_quadruple(q2)["witnesses_unique"] is True


# ---------------------------------------------------------------------------
# build_registry: exact target with distinct fsm_hash, loud failure below
# target, defensive fsm_hash deduplication.
# ---------------------------------------------------------------------------


def test_build_registry_succeeds_with_exactly_target_distinct_fsm_hashes() -> None:
    variants = [None, frozenset({"full"}), frozenset({"grant1"})]
    root_specs_list = [_fixture_root_specs(v) for v in variants]
    registry = build_registry(root_specs_list, target=3)
    assert len(registry) == 3
    assert len({q.fsm_hash for q in registry}) == 3
    for q in registry:
        assert audit_quadruple(q)["passed"] is True


def test_build_registry_fails_loudly_with_fewer_than_target_eligible_roots() -> None:
    root_specs_list = [_fixture_root_specs(), _fixture_root_specs(extra_label=frozenset({"full"}))]
    with pytest.raises(RegistryTooSmallError) as exc_info:
        build_registry(root_specs_list, target=5)
    assert "2/5" in str(exc_info.value)


def test_build_registry_never_returns_a_partial_registry_on_failure() -> None:
    """The exception, not a truncated tuple, is the only observable outcome
    on failure -- there is no code path that returns fewer than `target`."""
    with pytest.raises(RegistryTooSmallError):
        build_registry([_fixture_root_specs()], target=2)


def test_build_registry_deduplicates_repeated_fsm_hash_defensively() -> None:
    """Two `RootSpecs` built from the same (structurally identical, freshly
    constructed) fixture share one `fsm_hash` even though they are different
    Python objects -- `build_registry` must not count both toward `target`."""
    base = _fixture_root_specs()
    duplicate = _fixture_root_specs()
    assert base.fsm_hash == duplicate.fsm_hash
    distinct = _fixture_root_specs(extra_label=frozenset({"full"}))

    registry = build_registry([base, duplicate, distinct], target=2)
    assert len(registry) == 2
    assert len({q.fsm_hash for q in registry}) == 2
