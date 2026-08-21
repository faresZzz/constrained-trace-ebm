"""Canonical identity is what keeps C1 honest (PLAN.md Rock 2).

Two specs that differ only by a renaming of state ids are the same spec. If one
lands in training and its relabelled twin in the structural-test split, "unseen
specification" measures memorisation instead of structural generalisation. So
the property under test is **invariance under every relabelling**, checked
exhaustively at sizes where "every" is affordable.
"""

from __future__ import annotations

import itertools

import pytest

from constrained_trace_ebm.canonical import (
    canonical_form,
    canonical_hash,
    planning_hash,
    safety_hash,
)
from constrained_trace_ebm.fsm import FSM, Spec, arbiter, bounded_counter, handshake
from constrained_trace_ebm.properties import Never, Reach, RespondWithin


def relabel(spec: Spec, permutation: tuple[int, ...]) -> Spec:
    """`permutation[i]` is the new id of state `i`."""
    fsm = spec.fsm
    return Spec(
        fsm=FSM(
            n_states=fsm.n_states,
            transitions={
                (permutation[state], event): permutation[target]
                for (state, event), target in fsm.transitions.items()
            },
            initial=permutation[fsm.initial],
            labels={permutation[state]: labels for state, labels in fsm.labels.items()},
        ),
        properties=spec.properties,
        goal=spec.goal,
    )


_TINY = Spec(
    fsm=FSM(
        n_states=4,
        transitions={(0, "tick"): 1, (1, "req0"): 2, (2, "rel0"): 3, (3, "tick"): 0},
        initial=0,
        labels={
            0: frozenset({"idle"}),
            1: frozenset({"busy"}),
            2: frozenset({"grant0"}),
            3: frozenset({"error"}),
        },
    ),
    properties=(Never(frozenset({"error"})), RespondWithin("req0", "grant0", 4)),
)


def test_canonical_form_is_invariant_under_every_relabelling() -> None:
    reference = canonical_form(_TINY)
    for permutation in itertools.permutations(range(_TINY.fsm.n_states)):
        assert canonical_form(relabel(_TINY, permutation)) == reference, permutation


@pytest.mark.parametrize(
    "spec", [arbiter(2, 4), handshake(4), bounded_counter(4, 4)], ids=["arbiter", "handshake", "counter"]
)
def test_shipped_families_are_relabelling_invariant(spec: Spec) -> None:
    reference = canonical_form(spec)
    permutations = list(itertools.permutations(range(spec.fsm.n_states)))
    # 5-7 states: sample rather than enumerate 5040 relabellings per family.
    for permutation in permutations[:: max(1, len(permutations) // 40)]:
        assert canonical_form(relabel(spec, permutation)) == reference, permutation


def test_structurally_different_specs_get_different_identities() -> None:
    families = [arbiter(2, 4), arbiter(2, 5), handshake(4), bounded_counter(4, 4), bounded_counter(5, 4)]
    assert len({canonical_hash(spec) for spec in families}) == len(families)


def test_property_order_does_not_change_the_identity() -> None:
    """Conjunctive slots are unordered, so a spec listing its constraints the
    other way round is the same spec."""
    swapped = Spec(fsm=_TINY.fsm, properties=tuple(reversed(_TINY.properties)))
    assert canonical_form(swapped) == canonical_form(_TINY)


def test_different_properties_over_one_fsm_get_different_identities() -> None:
    """The converse guard: identity must not collapse specs that share an FSM but
    differ in properties -- C1-int's quadruples are built from exactly that pair."""
    other = Spec(fsm=_TINY.fsm, properties=(Never(frozenset({"busy"})), RespondWithin("req0", "grant0", 4)))
    assert canonical_hash(other) != canonical_hash(_TINY)


def test_the_goal_splits_planning_identity_but_not_the_split_key() -> None:
    """The two identities, and why there must be two. C1-C5 never evaluate the
    goal -- `oracle.check` sees `spec.properties` only -- so two specs differing
    only in their goal are the *same* verification problem and must share a split
    key, or one lands in `train` and its twin in `test_structural` while the
    model has already seen that FSM and those constraints. C6 does evaluate the
    goal, so for planning they are different instances."""
    a = Spec(fsm=_TINY.fsm, properties=_TINY.properties, goal=Reach(frozenset({"grant0"}), 3))
    b = Spec(fsm=_TINY.fsm, properties=_TINY.properties, goal=Reach(frozenset({"grant0"}), 5))
    assert safety_hash(a) == safety_hash(b)  # same verification problem -> same split
    assert planning_hash(a) != planning_hash(b)  # different planning instances
    assert canonical_hash is safety_hash  # the unqualified name is the split key


def test_canonical_form_is_deterministic() -> None:
    assert canonical_form(_TINY) == canonical_form(_TINY)
    assert canonical_hash(_TINY) == canonical_hash(_TINY)
