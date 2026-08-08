"""Tests for `constrained_trace_ebm.identity`'s Moore-minimisation + BLISS
canonicalisation backend -- the M1 gate (see `CLAUDE.md`).

If this identity is wrong, two isomorphic FSMs receive two different
`fsm_hash` values (or two non-isomorphic ones collide), a split puts one copy
in `train` and the other in `test`, and the project reports generalisation
numbers that are actually measuring memorisation. No downstream test would
catch that: the corpus pipeline trusts `identity.py` unconditionally. This
file is the check.

Blocks, in order:

A. An independent Moore-equivalence oracle (round refinement, Moore 1956),
   short enough to be correct by inspection -- the thing `minimal_fsm` is
   measured against.
B. `minimal_fsm` / `minimal_state_count` vs the oracle, on >=500 random
   machines plus small hand-built cases for each way a merge can go wrong.
C. `identity`'s partition vs `canonical.py`'s exhaustive partition, on a
   pool of already-minimal, fully-reachable 4..8-state machines (the only
   condition under which comparing the two is meaningful at all).
D. The four things `fsm_hash` must be sensitive to (event identity, initial
   state, proposition labelling, and NOT state ids), plus idempotence.
E. A pin test for BLISS/igraph's `canonical_permutation` convention, which
   has already inverted once across an igraph release with no exception on
   either side.
F. `canonicalisation_provenance()`'s contract with the corpus manifest.
"""

from __future__ import annotations

import random
import re
from collections import deque

import igraph

from constrained_trace_ebm import canonical, identity
from constrained_trace_ebm.fsm import ATOMIC_PROPS, EVENTS, FSM, SINK, Spec
from constrained_trace_ebm.properties import Never, RespondWithin
from constrained_trace_ebm.validate import validate_fsm

_SEED = 20260807  # fixed literal seed everywhere in this file -- no unseeded randomness


def _relabel_fsm(fsm: FSM, permutation: tuple[int, ...]) -> FSM:
    """`permutation[i]` is the new id of state `i`. Standalone here (not
    imported from tests/test_identity.py): this repo has no conftest.py, so
    cross-test imports are not reliable (see that file's own copy)."""
    return FSM(
        n_states=fsm.n_states,
        transitions={
            (permutation[state], event): permutation[target]
            for (state, event), target in fsm.transitions.items()
        },
        initial=permutation[fsm.initial],
        labels={permutation[state]: labels for state, labels in fsm.labels.items()},
    )


def _random_permutation(rng: random.Random, n: int) -> tuple[int, ...]:
    states = list(range(n))
    rng.shuffle(states)
    return tuple(states)


# =============================================================================
# Block A -- an independent Moore-equivalence oracle, evidently correct.
# =============================================================================

# Sentinel label for the oracle's own totalisation sink. Deliberately a
# DIFFERENT literal string from identity.py's private `_SINK_LABEL`: the
# oracle must not depend on identity.py's internals in any way, only on the
# public contract (a label outside ATOMIC_PROPS can never collide with a
# real state's label, which is all the correctness argument below needs).
_ORACLE_SINK_LABEL: frozenset[str] = frozenset({"__oracle_sink__"})


def moore_classes(fsm: FSM) -> dict[int, int]:
    """Moore-equivalence classes of every state in `fsm`'s totalised machine
    (its reachable states, plus one fresh sink state totalising every
    event), by textbook round refinement (Moore, 1956):

        class_0(s)     = label(s)
        class_{k+1}(s) = (class_k(s), tuple(class_k(delta(s, a)) for a in EVENTS))

    **Why this is evidently correct.** Two states are trace/Moore-equivalent
    exactly when they produce the same output at every prefix of every event
    sequence. `class_k(s)` is, by induction, precisely "the output sequence
    produced along every event sequence of length <= k starting from s" --
    round 0 is just the immediate output (the label), and round k+1 pairs
    each state's own current signature with its one-step successors'
    round-k signatures, which is exactly "what round k already knows, one
    step further out". Two states share `class_k` iff no sequence of length
    <= k distinguishes them. Once a round produces no new split (the
    partition stops refining), no later round can ever split it further
    either -- refinement is monotonic (a class can only ever divide, never
    re-merge with another) -- so the fixpoint reached at that round IS full
    trace equivalence, not merely "equivalent up to some length". `n - 1`
    rounds (Hopcroft-Ullman) always suffice to reach that fixpoint for `n`
    states: each round that changes anything must add at least one class,
    and there are at most `n` classes total, so after at most `n - 1`
    rounds that actually split something, no further round can. This
    function always runs exactly `n - 1` rounds regardless of when the
    fixpoint is actually reached, which is always safe, only sometimes
    wasteful.

    This is a direct transcription of the definition, nothing
    minimisation-specific. It is run on the SAME totalised construction
    `identity.minimal_fsm` uses (reachable states plus a fresh sink with a
    sentinel label outside `ATOMIC_PROPS`, self-looping on every event) so
    that an undefined transition and a defined one to a genuinely different
    state can never be confused -- this is what makes partiality itself
    distinguishing (see the hand-built test below).

    **Performance note, not a correctness one**: each round's signature is
    recanonicalised down to small integers immediately (`_recanonicalise`
    below) rather than carrying the ever-growing nested tuple forward.
    Skipping that step would still be correct -- it changes only how a class
    is *represented*, never which states end up sharing one -- but the
    signature size would blow up as `|EVENTS|^round`, i.e. exponentially.

    Returns `{state: class_id}` for every state in `reachable(fsm) | {SINK}`.
    Class ids are arbitrary small integers, stable only within one call.
    """
    reachable = identity.reachable_states(fsm)
    states = sorted(reachable) + [SINK]

    def label_of(state: int) -> frozenset[str]:
        return _ORACLE_SINK_LABEL if state == SINK else fsm.labels.get(state, frozenset())

    def successor(state: int, event: str) -> int:
        if state == SINK:
            return SINK
        return fsm.transitions.get((state, event), SINK)

    def recanonicalise(signature_of: dict[int, object]) -> dict[int, int]:
        """Map each state's signature to a small int, grouping equal
        signatures together. Any consistent grouping is correct; iterating
        `states` (a fixed, sorted list) in the same order every call just
        makes the numbering reproducible, which correctness never needs."""
        seen: dict[object, int] = {}
        result: dict[int, int] = {}
        for state in states:
            signature = signature_of[state]
            if signature not in seen:
                seen[signature] = len(seen)
            result[state] = seen[signature]
        return result

    class_id = recanonicalise({state: label_of(state) for state in states})
    n = len(states)
    for _ in range(max(0, n - 1)):
        signature_of = {
            state: (class_id[state], tuple(class_id[successor(state, event)] for event in EVENTS))
            for state in states
        }
        class_id = recanonicalise(signature_of)
    return class_id


def oracle_class_count(fsm: FSM) -> int:
    """Number of Moore-equivalence classes among `fsm`'s reachable states,
    the sink's own class excluded -- mirrors `identity.minimal_state_count`,
    which drops the sink's class after minimising (see `minimal_fsm`)."""
    classes = moore_classes(fsm)
    reachable = identity.reachable_states(fsm)
    sink_class = classes[SINK]
    # The sink's class can only ever be {SINK}: _ORACLE_SINK_LABEL sits
    # outside every real state's possible label, class_0 is keyed on label,
    # and refinement only ever splits a class, never merges two -- so no
    # real state can ever land in the sink's class.
    assert all(classes[state] != sink_class for state in reachable)
    return len({classes[state] for state in reachable})


def oracle_partition(fsm: FSM) -> frozenset[frozenset[int]]:
    """`fsm`'s reachable states, grouped into Moore-equivalence classes, as a
    set of sets -- so it can be compared against another grouping (e.g. one
    derived from `minimal_fsm`'s output) without caring which numeric class
    id either side happened to assign."""
    classes = moore_classes(fsm)
    reachable = identity.reachable_states(fsm)
    groups: dict[int, set[int]] = {}
    for state in reachable:
        groups.setdefault(classes[state], set()).add(state)
    return frozenset(frozenset(members) for members in groups.values())


def minimal_fsm_partition(fsm: FSM) -> frozenset[frozenset[int]]:
    """The partition `identity.minimal_fsm` induces on `fsm`'s reachable
    states, recovered from the OUTSIDE: `minimal_fsm` exposes only the
    resulting FSM, not which original states merged into which minimised
    state.

    `minimal_fsm`'s own contract guarantees its (totalised) input and its
    output are Moore-output-equivalent, so a single BFS walking both in
    lockstep from their respective initial states -- following only events
    that are DEFINED in the original, since `minimal_fsm` keeps a
    transition defined only when it does not lead into the removed sink
    class -- determines, for every reachable original state, which
    minimised state it was folded into. This is bookkeeping over an
    already-computed result, not a second implementation of the
    minimisation decision itself, so it adds no risk of the oracle
    "agreeing with itself" instead of with `minimal_fsm`.
    """
    minimal = identity.minimal_fsm(fsm)
    origin_of: dict[int, int] = {fsm.initial: minimal.initial}
    queue: deque[int] = deque([fsm.initial])
    while queue:
        state = queue.popleft()
        for event in EVENTS:
            target = fsm.transitions.get((state, event))
            if target is None:
                continue
            if target not in origin_of:
                origin_of[target] = minimal.transitions[(origin_of[state], event)]
                queue.append(target)

    reachable = identity.reachable_states(fsm)
    assert set(origin_of) == set(reachable), (set(origin_of), set(reachable))

    groups: dict[int, set[int]] = {}
    for original_state, minimised_state in origin_of.items():
        groups.setdefault(minimised_state, set()).add(original_state)
    return frozenset(frozenset(members) for members in groups.values())


# =============================================================================
# Block B -- minimal_fsm / minimal_state_count proved against the oracle.
# =============================================================================


def _random_fsm(rng: random.Random, n_states: int) -> FSM:
    """Random partial FSM over `n_states` states, built so that Moore-equivalent
    states are COMMON rather than a coincidence.

    States are assigned to one of `n_templates <= n_states` templates, each
    template carrying a label and, per event, either no transition or a
    transition to some template. A concrete state's transition then targets
    an ARBITRARY member of the target template. This is sound: if every
    member of template `t'` is (by the same construction, inductively)
    behaviourally identical, it does not matter which specific member a
    template-`t` state's edge happens to point at -- the successor's future
    behaviour is the same either way. So every state sharing a template is
    Moore-equivalent to every other member of that template, by
    construction, regardless of how the concrete edges were instantiated.
    `n_templates < n_states` (which happens whenever `rng.randint(1,
    n_states)` draws less than `n_states`) forces at least one real merge;
    `density < 1` leaves many transitions undefined, producing partial
    machines; states never reached from `initial` or named as any
    transition's target occur naturally whenever `n_templates` is small
    relative to `n_states` and `initial`'s template does not reach every
    other template.
    """
    n_templates = rng.randint(1, n_states)
    template_labels = [
        frozenset(rng.sample(ATOMIC_PROPS, k=rng.randint(0, len(ATOMIC_PROPS))))
        for _ in range(n_templates)
    ]
    density = rng.uniform(0.3, 0.9)
    template_transition: dict[tuple[int, str], int] = {}
    for template in range(n_templates):
        for event in EVENTS:
            if rng.random() < density:
                template_transition[(template, event)] = rng.randrange(n_templates)

    template_of = [rng.randrange(n_templates) for _ in range(n_states)]
    members_of: dict[int, list[int]] = {}
    for state, template in enumerate(template_of):
        members_of.setdefault(template, []).append(state)

    transitions: dict[tuple[int, str], int] = {}
    for state in range(n_states):
        template = template_of[state]
        for event in EVENTS:
            target_template = template_transition.get((template, event))
            if target_template is not None and target_template in members_of:
                transitions[(state, event)] = rng.choice(members_of[target_template])

    labels = {state: template_labels[template_of[state]] for state in range(n_states)}
    return FSM(
        n_states=n_states,
        transitions=transitions,
        initial=rng.randrange(n_states),
        labels=labels,
    )


def test_minimal_fsm_agrees_with_the_oracle_on_random_machines() -> None:
    """If `minimal_fsm`'s merge decisions ever disagreed with the oracle --
    wrong class count, or the right count reached by grouping the wrong
    states together -- this is what would catch it. 500 machines, sizes 2..10
    cycled evenly, fixed seed. Both the class COUNT and the actual PARTITION
    are checked (a count match alone would also pass a scrambled but
    same-sized partition)."""
    rng = random.Random(_SEED)
    n_machines = 500
    merges = 0
    for i in range(n_machines):
        n_states = 2 + (i % 9)  # cycles 2..10 inclusive, evenly
        fsm = _random_fsm(rng, n_states)
        validate_fsm(fsm)

        reachable_count = len(identity.reachable_states(fsm))
        minimal_count = identity.minimal_state_count(fsm)
        assert oracle_class_count(fsm) == minimal_count, (i, n_states, fsm)
        if minimal_count < reachable_count:
            merges += 1

        assert oracle_partition(fsm) == minimal_fsm_partition(fsm), (i, n_states, fsm)

    # If almost nothing merges, this generator is not exercising the
    # minimiser at all and the loop above proves little.
    assert merges >= 100, f"only {merges}/{n_machines} machines had a real merge"


def test_two_moore_equivalent_states_merge() -> None:
    """States 1 and 2 share a label and, for every event, an identical
    (possibly undefined) successor -- textbook Moore-equivalent -- so they
    must collapse into a single class."""
    fsm = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"busy"})},
        transitions={(0, "tick"): 1, (0, "reset"): 2, (1, "tick"): 0, (2, "tick"): 0},
    )
    validate_fsm(fsm)
    assert identity.minimal_state_count(fsm) == 2


def test_same_label_but_distinguishable_successors_do_not_merge() -> None:
    """States 1 and 2 share a label ("busy"), but their `tick` successors
    carry different labels (state 3's "grant0" vs state 0's "idle") -- one
    round of refinement must split them apart, so they must NOT merge."""
    fsm = FSM(
        n_states=4,
        initial=0,
        labels={
            0: frozenset({"idle"}),
            1: frozenset({"busy"}),
            2: frozenset({"busy"}),
            3: frozenset({"grant0"}),
        },
        transitions={(0, "tick"): 1, (0, "reset"): 2, (1, "tick"): 3, (2, "tick"): 0},
    )
    validate_fsm(fsm)
    assert identity.minimal_state_count(fsm) == 4


def test_unreachable_state_is_dropped() -> None:
    """State 2 is never a transition target and is not initial: it is
    unreachable and must be removed entirely -- not counted, not merged with
    anything, simply absent from the minimised machine."""
    fsm = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
        transitions={(0, "tick"): 1, (1, "tick"): 0},
    )
    validate_fsm(fsm)
    assert 2 not in identity.reachable_states(fsm)
    assert identity.minimal_state_count(fsm) == 2


def test_partiality_prevents_a_merge() -> None:
    """States 1 and 2 share a label ("busy"); state 1 has `tick` defined (to
    state 0, "idle"), state 2 does not -- under totalisation state 2's `tick`
    goes to the sink instead, whose label is the sentinel, distinct from
    "idle". That single partial transition must be enough to keep 1 and 2
    apart: this is precisely the totalisation sink's reason to exist (module
    docstring, `identity.py`)."""
    fsm = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"busy"})},
        transitions={(0, "req0"): 1, (0, "req1"): 2, (1, "tick"): 0},  # (2, "tick") left undefined
    )
    validate_fsm(fsm)
    assert identity.minimal_state_count(fsm) == 3


# =============================================================================
# Block C -- identity's partition vs canonical.py's exhaustive reference,
# valid ONLY on already-minimal, fully-reachable machines (see module docstrings
# of identity.py and canonical.py: they answer different questions otherwise).
# =============================================================================

_POOL_PROPERTIES = (Never(frozenset({"error"})), RespondWithin("tick", "busy", 3))


def _random_fsm_dense(rng: random.Random, n_states: int) -> FSM:
    """Denser, un-templated generator, biased toward already-minimal, fully
    reachable machines by construction (labels drawn independently per
    state, density kept high) -- the opposite bias from `_random_fsm` above,
    which is built to make merges common. Used only to build Block C's pool:
    that block needs machines that are ALREADY minimal, not a minimiser
    stress test."""
    labels = {
        state: frozenset(rng.sample(ATOMIC_PROPS, k=rng.randint(0, 3))) for state in range(n_states)
    }
    density = rng.uniform(0.5, 1.0)
    transitions: dict[tuple[int, str], int] = {}
    for state in range(n_states):
        for event in EVENTS:
            if rng.random() < density:
                transitions[(state, event)] = rng.randrange(n_states)
    return FSM(
        n_states=n_states,
        transitions=transitions,
        initial=rng.randrange(n_states),
        labels=labels,
    )


def _build_filtered_pool() -> list[FSM]:
    """25 raw candidates (5 per size, 4..8 states), filtered down to those
    that are already minimal and fully reachable, then 2 relabelled copies
    of each filtered survivor appended -- so the final pool contains genuine
    duplicates (up to relabelling) as well as genuinely distinct machines,
    which is what makes the partition check below non-trivial."""
    rng = random.Random(_SEED + 2)
    candidates = [_random_fsm_dense(rng, 4 + (i % 5)) for i in range(25)]  # 5 per size, 4..8
    filtered = [
        fsm
        for fsm in candidates
        if len(identity.reachable_states(fsm)) == fsm.n_states
        and identity.minimal_state_count(fsm) == fsm.n_states
    ]

    pool = list(filtered)
    for fsm in filtered:
        for _ in range(2):
            pool.append(_relabel_fsm(fsm, _random_permutation(rng, fsm.n_states)))
    return pool


def test_identity_partition_matches_canonical_reference_on_minimal_fsms() -> None:
    """`identity.fsm_hash` and `canonical.canonical_form` must agree on which
    FSMs are the same machine up to relabelling -- checked as an
    equality-PATTERN match, never as equal strings/digests (the two modules
    pick different canonical representatives on purpose; see both modules'
    docstrings). Valid only because every pool member is asserted, below, to
    already be minimal and fully reachable -- the filter this whole
    comparison depends on, made explicit rather than assumed."""
    pool = _build_filtered_pool()

    for fsm in pool:
        assert len(identity.reachable_states(fsm)) == fsm.n_states, (
            "pool member is not fully reachable: comparing identity.py against "
            "canonical.py is only valid when canonical.py's un-reduced state "
            "count already equals identity.py's reachable count"
        )
        assert identity.minimal_state_count(fsm) == fsm.n_states, (
            "pool member is not already minimal: canonical.py never minimises, "
            "so comparing it against identity.py's minimised identity is only "
            "valid when minimising would not have changed anything"
        )
    assert len(pool) >= 40, f"filtered pool too small ({len(pool)}) to be a meaningful check"

    # Identical properties on every spec, so only the FSM half of each
    # canonical_form string can differ between any two pool members.
    specs = [Spec(fsm=fsm, properties=_POOL_PROPERTIES, goal=None) for fsm in pool]
    fsm_hashes = [identity.fsm_hash(spec.fsm) for spec in specs]
    canonical_forms = [canonical.canonical_form(spec, include_goal=False) for spec in specs]

    n = len(pool)
    pairs_checked = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_under_identity = fsm_hashes[i] == fsm_hashes[j]
            same_under_canonical = canonical_forms[i] == canonical_forms[j]
            assert same_under_identity == same_under_canonical, (i, j)
            pairs_checked += 1
    assert pairs_checked == n * (n - 1) // 2

    n_identity_classes = len(set(fsm_hashes))
    n_canonical_classes = len(set(canonical_forms))
    # Anti-vacuity: if the pool collapsed to all-singletons (e.g. a leaked
    # state id somewhere) or to a single class (e.g. an over-eager digest),
    # the pairwise check above would still pass trivially. Both sides must
    # land strictly between 1 and the pool size, and the two counts must
    # agree with each other.
    assert 1 < n_identity_classes < n, (n_identity_classes, n)
    assert 1 < n_canonical_classes < n, (n_canonical_classes, n)
    assert n_identity_classes == n_canonical_classes, (n_identity_classes, n_canonical_classes)


# =============================================================================
# Block D -- the four sensitivities fsm_hash must have, plus idempotence.
# =============================================================================


def test_fsm_hash_is_idempotent_under_reminimisation() -> None:
    """Re-minimising an already-minimal machine must not change its
    identity: fsm_hash(minimal_fsm(f)) == fsm_hash(f). Uses a machine where a
    real merge happens (the Block B hand-built case), so minimal_fsm(f) is a
    genuinely different-shaped FSM from f, not a vacuous no-op call."""
    fsm = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"busy"})},
        transitions={(0, "tick"): 1, (0, "reset"): 2, (1, "tick"): 0, (2, "tick"): 0},
    )
    minimal = identity.minimal_fsm(fsm)
    assert minimal.n_states != fsm.n_states, "expected a real merge to make this check non-trivial"
    assert identity.fsm_hash(minimal) == identity.fsm_hash(fsm)


def test_fsm_canonical_form_is_deterministic_across_calls() -> None:
    """Two calls on the same FSM object must return the identical string --
    no hidden nondeterminism (dict/set iteration order, BLISS internals)
    leaking into repeated canonicalisation."""
    fsm = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
        transitions={(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 0},
    )
    assert identity.fsm_canonical_form(fsm) == identity.fsm_canonical_form(fsm)


def test_fsm_hash_is_relabelling_invariant_across_size_strata() -> None:
    """fsm_hash must be blind to which physical state ids a machine happens
    to use, at every declared size. If any size leaked state ids into the
    digest, a split keyed on fsm_hash would separate two renamings of the
    identical machine into train and test. 7 strata (sizes 4..10), 5 random
    base machines per stratum, 20 relabellings per base: 100 per stratum,
    >=700 total, fixed seed."""
    rng = random.Random(_SEED + 3)
    bases_per_stratum = 5
    relabellings_per_base = 20  # 5 * 20 = 100 per stratum
    total = 0
    for n_states in range(4, 11):
        for _ in range(bases_per_stratum):
            base = _random_fsm(rng, n_states)
            validate_fsm(base)
            reference = identity.fsm_hash(base)
            for _ in range(relabellings_per_base):
                permutation = _random_permutation(rng, n_states)
                relabelled = _relabel_fsm(base, permutation)
                assert identity.fsm_hash(relabelled) == reference, (n_states, permutation)
                total += 1

    assert total == 700
    assert total >= 100 * 7


def test_fsm_hash_is_sensitive_to_event_identity() -> None:
    """Swapping which of two events fires which transition must change
    fsm_hash. **Why the swap is genuinely structural, not absorbed by any
    state relabelling**: all three states here carry pairwise-distinct
    labels (idle / busy / error) plus the initial-state bit baked into the
    gadget's vertex colours (`identity.py`, `fsm_canonical_form`), so every
    colour-preserving graph automorphism BLISS could use must fix each state
    vertex individually -- there is no permutation of states that could
    reinterpret "reset" as "tick" here. If this assertion ever failed, event
    identity would have silently stopped being part of the coloured graph
    gadget (the module docstring: OUT/IN vertices are coloured per event
    specifically to prevent exactly this)."""
    original = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
        transitions={(0, "tick"): 1, (1, "reset"): 2},
    )
    swapped = FSM(
        n_states=3,
        initial=0,
        labels=original.labels,
        transitions={(0, "reset"): 1, (1, "tick"): 2},  # tick/reset roles exchanged
    )
    validate_fsm(original)
    validate_fsm(swapped)
    assert identity.fsm_hash(original) != identity.fsm_hash(swapped)


def test_fsm_hash_is_sensitive_to_the_initial_state() -> None:
    """Every state here carries a distinct label, so pinning a different
    physical state to the initial-bit changes that state's colour regardless
    of how the rest gets permuted -- a genuinely structural change."""
    fsm_a = FSM(
        n_states=3,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
        transitions={(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 0},
    )
    fsm_b = FSM(n_states=3, initial=1, labels=fsm_a.labels, transitions=fsm_a.transitions)
    validate_fsm(fsm_a)
    validate_fsm(fsm_b)
    assert identity.fsm_hash(fsm_a) != identity.fsm_hash(fsm_b)


def test_fsm_hash_is_sensitive_to_proposition_labelling() -> None:
    """Adding a proposition to a state's label is a labelling change, not a
    relabelling of state ids -- must not be absorbed by canonicalisation."""
    fsm_a = FSM(
        n_states=2,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"})},
        transitions={(0, "tick"): 1, (1, "tick"): 0},
    )
    fsm_b = FSM(
        n_states=2,
        initial=0,
        labels={0: frozenset({"idle", "full"}), 1: frozenset({"busy"})},
        transitions=fsm_a.transitions,
    )
    validate_fsm(fsm_a)
    validate_fsm(fsm_b)
    assert identity.fsm_hash(fsm_a) != identity.fsm_hash(fsm_b)


# =============================================================================
# Block E -- pin test for igraph's canonical_permutation convention.
# =============================================================================


def test_igraph_canonical_permutation_convention_is_pinned() -> None:
    """PIN TEST -- protects `identity.py`'s load-bearing, non-obvious reading
    of `canonical_permutation`'s return value (module docstring risk (b)).

    igraph's own English docstring for `canonical_permutation` reads as
    though `perm` maps OLD vertex index -> NEW vertex index (vertex `i`
    becomes vertex `perm[i]`). `fsm_canonical_form` instead relies on the
    OPPOSITE convention, verified empirically against the pinned
    `igraph==1.0.0` build: canonical vertex `k` comes from ORIGINAL vertex
    `perm[k]`. This convention has already inverted once across an igraph
    release, silently -- no exception on either side, just a `fsm_hash` that
    stops matching itself.

    This graph/colouring (a triangle with one pendant, all-distinct colours)
    was chosen because the `perm` it produces, `[0, 3, 1, 2]`, is NOT its own
    inverse. That matters: for an involutive `perm` (`perm[perm[k]] == k`),
    "index by `perm[k]`" and "index by `perm`'s inverse at `k`" give the SAME
    answer, so a test built on an involutive `perm` cannot actually tell the
    two conventions apart. Here they diverge, so this test is not vacuous:
    it demonstrably distinguishes the convention `identity.py` uses from its
    mirror image.

    If a future igraph release inverts the convention, `permute_vertices`'s
    actual output and the manual `vertices[perm[k]]` reconstruction below
    will disagree and this assertion fails loudly -- instead of `fsm_hash`
    quietly stopping to agree with itself across environments.
    """
    edges = [(0, 1), (1, 2), (2, 0), (0, 3)]  # triangle 0-1-2 + pendant 3 on 0
    graph = igraph.Graph(n=4, edges=edges, directed=False)
    graph.vs["label"] = ["A", "B", "C", "D"]
    colours = [0, 2, 3, 1]  # all-distinct: trivial automorphism group

    perm = list(graph.canonical_permutation(sh="fl", color=colours))
    assert perm != list(range(4)), "perm must be non-trivial for this pin to be meaningful"
    inverse = [0] * 4
    for i, p in enumerate(perm):
        inverse[p] = i
    assert perm != inverse, "perm must not be its own inverse, else both conventions agree vacuously"

    canonical_graph = graph.permute_vertices(perm)
    observed = [canonical_graph.vs[k]["label"] for k in range(4)]

    # The convention fsm_canonical_form relies on: canonical_keys[k] = vertices[perm[k]].
    reconstructed_under_pinned_convention = [graph.vs[perm[k]]["label"] for k in range(4)]
    assert observed == reconstructed_under_pinned_convention


# =============================================================================
# Block F -- canonicalisation_provenance()'s contract with the corpus manifest.
# =============================================================================


def test_canonicalisation_provenance_reports_expected_keys() -> None:
    """The corpus manifest embeds this dict verbatim (module docstring risks
    (a) and (b)). A missing key or an empty version string would make a
    manifest built from it silently un-reproducible, with nobody noticing at
    generation time -- this is the check that would catch it."""
    provenance = identity.canonicalisation_provenance()
    expected_keys = {
        "igraph_version",
        "igraph_c_version",
        "bliss_version",
        "dfa_version",
        "splitting_heuristic",
        "gadget",
    }
    assert set(provenance) == expected_keys

    assert provenance["igraph_version"].strip() != ""
    assert provenance["igraph_c_version"].strip() != ""
    # `dfa` decides which states merge, so its version is as load-bearing as
    # igraph's: a different minimiser changes fsm_hash for every non-minimal
    # machine. Unlike bliss_version this one *is* queryable, via the installed
    # distribution metadata, so it must read as a real version number.
    assert re.fullmatch(r"\d+(\.\d+)*", provenance["dfa_version"].strip()) is not None

    bliss_version = provenance["bliss_version"]
    assert bliss_version.strip() != ""
    # BLISS ships vendored inside igraph's C core with no runtime-queryable
    # version (module docstring risk (a)): the field must say so in prose,
    # not look like an invented version number such as "1.2.3".
    assert re.fullmatch(r"\d+(\.\d+)*", bliss_version.strip()) is None
    assert "not exposed" in bliss_version.lower()
