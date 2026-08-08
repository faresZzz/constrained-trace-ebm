"""Permutation-invariant canonical identity for specifications (PLAN.md Rock 2).

Splits are the one place where a sloppy identity silently invalidates C1: two
specs that differ only by a relabelling of state ids are the *same* spec, and if
one lands in training and the other in the structural test split, the "unseen
spec" claim is measuring memorisation. So identity is defined structurally, not
by construction order or by an id assigned at generation.

**This module is the slow, exhaustive TEST REFERENCE -- not the production
identity.** Production identity lives in `identity.py`, layered on `fsm_hash`.
What is kept here is kept on purpose: the canonical form is the lexicographic
**minimum** serialisation over all state permutations that send the initial
state to 0, which is exhaustive by construction and therefore the only thing a
faster identity can be *measured* against rather than merely asserted correct.
The planned replacement -- reachability reduction + Hopcroft minimisation +
Bliss canonical labelling -- must reproduce **the same isomorphism partition**
as this function on FSMs of 4..8 states; without an independent exhaustive
reference that proof does not exist, which is why deleting this module was
rejected. Note that the partition is what must match: the two functions pick
different canonical *representatives* and their digests never agree.

Its cost is why it cannot ship: at the declared 10-state bound, `9! = 362880`
candidates per FSM explain the measured slowdown. The legacy v1 corpus path
still calls it, and stops doing so when that generator is replaced.

Pinning the initial state is itself relabelling-invariant: every relabelling of
a spec produces exactly the same candidate set, because the initial state is
carried along with it.

Properties need no permutation treatment: they name atomic propositions and
events, never state ids. They are sorted by `id()`, which already sorts the
label sets inside `Never` and `Reach`.
"""

from __future__ import annotations

import hashlib
import itertools

from constrained_trace_ebm.fsm import Spec
from constrained_trace_ebm.validate import validate_spec


def canonical_form(spec: Spec, include_goal: bool = False) -> str:
    """The exact minimum serialisation over relabellings. Equal strings mean the
    two specs are the same up to a renaming of states.

    `include_goal=False` (the default, and the **split key**) deliberately
    ignores `spec.goal`; `include_goal=True` is the planning identity. See
    `safety_hash` / `planning_hash` for why there must be two.
    """
    validate_spec(spec)
    fsm = spec.fsm
    n = fsm.n_states
    others = [s for s in range(n) if s != fsm.initial]
    properties = "|".join(sorted(prop.id() for prop in spec.properties))
    goal = spec.goal.id() if spec.goal is not None and include_goal else ""

    best: str | None = None
    for permutation in itertools.permutations(others):
        mapping = {fsm.initial: 0}
        for new_id, old_id in enumerate(permutation, start=1):
            mapping[old_id] = new_id
        inverse = [0] * n
        for old_id, new_id in mapping.items():
            inverse[new_id] = old_id

        labels = ";".join(
            ",".join(sorted(fsm.labels.get(inverse[i], frozenset()))) for i in range(n)
        )
        transitions = ";".join(
            sorted(
                f"{mapping[state]}:{event}>{mapping[target]}"
                for (state, event), target in fsm.transitions.items()
            )
        )
        candidate = f"n={n}|L={labels}|T={transitions}|P={properties}|G={goal}"
        if best is None or candidate < best:
            best = candidate
    assert best is not None  # permutations of an empty tuple still yields one candidate
    return best


def _digest(form: str) -> str:
    return hashlib.sha256(form.encode()).hexdigest()[:16]


def safety_hash(spec: Spec) -> str:
    """Identity for **verification** (C1-C5) and therefore for **splits**.

    The goal is excluded on purpose. C1-C5 never evaluate it -- `oracle.check`
    sees `spec.properties` only -- so two specs sharing an FSM and its safety
    constraints but aiming at different goals pose the *identical* verification
    problem. Splitting on a goal-inclusive hash would put one in `train` and its
    twin in `test_structural` with zero hash overlap, while the model had
    already seen that exact FSM-and-constraints pair in training: C1's
    "structurally unseen specification" would be measuring memorisation. Splits,
    grouping and the spec-level bootstrap all key on this.
    """
    return _digest(canonical_form(spec, include_goal=False))


def planning_hash(spec: Spec) -> str:
    """Identity for **planning** (C6), and the corpus `spec_id`.

    Here the goal *is* part of the problem: the same FSM and constraints with a
    different `Reach` target is a different planning instance, and two such
    specs must not collide on one id."""
    return _digest(canonical_form(spec, include_goal=True))


# Splits are the reason this module exists, so the unqualified name is the split
# key. Anything keyed by planning identity must say so explicitly.
canonical_hash = safety_hash
