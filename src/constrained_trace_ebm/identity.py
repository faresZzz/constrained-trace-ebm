"""A third canonical identity, strictly coarser than `canonical.safety_hash` and
`canonical.planning_hash`, and independent of both (PLAN.md Rock 2, R6).

`canonical.py` answers "is this the same *spec*, up to relabelling?" -- its two
hashes differ only in whether the goal is part of the identity. Neither answers
the question this module exists for: "is this the same *FSM*, up to relabelling
and regardless of what is asked about it?" `fsm_hash` depends on `FSM.transitions`
and `FSM.labels` alone -- no `Property`, no `Reach`, no `spec.properties` -- so
three specs built over the same graph with three different property sets (or
three different goals) all collapse to the same `fsm_hash`.

**Why this needs to exist.** The corpus's unit of statistical independence is not
the spec but the FSM root that generated it. Sampling several specs from one FSM
(different property draws, different goals) is a deliberate corpus-diversity move,
not a source of new structural independence: the specs still share every state,
transition and label, so any confidence interval that treats them as independent
observations understates its own uncertainty. `fsm_hash` is the key a later
near-duplicate-clustering step groups on, and `split_ordering_key` fixes -- ahead
of that step existing -- the sole input a split decision is permitted to consult:
the resulting cluster id, never the spec, trace, property or downstream result.

`safety_hash` and `planning_hash` are re-derived here, layered strictly on top of
`fsm_hash`, so that a single import gives every identity level without this
module depending on `canonical.py` (which stays a test-only exhaustive reference,
per its own docstring) or `canonical.py` depending on this one.

**Canonicalisation backend.** `fsm_canonical_form` no longer does exhaustive
permutation search -- that stays in `canonical.py` as the slow test reference it
was always meant to be, and no factorial algorithm remains anywhere on this
module's path. The production pipeline is:

1. `reachable_states` -- BFS from `fsm.initial`; unreachable states are dropped.
2. `minimal_fsm` -- the reachable sub-FSM is *totalised* over `EVENTS` with one
   fresh sink state (reusing `fsm.SINK`), then *Moore-minimised* with
   `dfa.utils.minimize` (partition refinement keyed on each state's label, not
   an accept/reject bit), then the sink's equivalence class -- which can only
   ever contain the sink itself, since its label is outside `ATOMIC_PROPS` and
   the initial label partition is never merged, only refined -- is dropped,
   which makes the transitions that led into it undefined again.
3. `fsm_canonical_form` -- the minimal FSM is turned into an undirected,
   vertex-coloured graph gadget (one `state--OUT(event)--IN(event)--state` path
   per transition, so neither edge direction nor event identity can be
   permuted away), and BLISS (via `igraph.Graph.canonical_permutation`) computes
   a canonical vertex order. The returned string is built from canonical
   *colour keys*, not from BLISS's internal vertex integers, so it stays stable
   across graphs of different sizes.

**Two risks this backend carries, both load-bearing for the corpus manifest
(`canonicalisation_provenance`):**

(a) BLISS does not expose its own version at runtime -- it ships vendored
inside igraph's C core with no queryable symbol. Only the `igraph` version
(source and C library) is traceable, which is also why `igraph==1.0.0` is
pinned exactly rather than `>=` in `pyproject.toml`: upstream BLISS
documentation warns that the canonical form a given build produces depends on
the BLISS version and options baked into it, and igraph's own version is the
only proxy available for that.

(b) The convention relating `canonical_permutation`'s returned permutation to
the canonical vertex order was verified empirically against igraph==1.0.0 (see
the comment at the point of use in `fsm_canonical_form`) and found to
contradict that method's own English docstring. It has already inverted once
across an igraph release; a future bump could invert it again silently -- no
exception, just a canonical form that stops matching itself across environments
-- which is the other reason the version is pinned exactly and recorded in the
manifest rather than assumed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from collections import deque

import dfa
import dfa.utils
import igraph

from constrained_trace_ebm.fsm import EVENTS, FSM, SINK, Spec
from constrained_trace_ebm.validate import validate_fsm, validate_spec

# Sentinel label for the fresh sink state added by `minimal_fsm`'s totalisation
# step. It must sit *outside* `ATOMIC_PROPS` so the sink can never end up in the
# same Moore-partition initial block as a real state -- and therefore never
# merge with one during minimisation. `frozenset()` (no propositions at all) is
# a *legitimate* label for a real reachable state (e.g. an "idle" state with no
# flags set), so it cannot double as this sentinel without silently fusing the
# sink into whichever real states happen to carry no propositions either.
_SINK_LABEL: frozenset[str] = frozenset({"__sink__"})


def reachable_states(fsm: FSM) -> frozenset[int]:
    """States reachable from `fsm.initial` via any sequence of `EVENTS`, found by
    breadth-first search over the (partial) transition table."""
    seen = {fsm.initial}
    queue: deque[int] = deque([fsm.initial])
    while queue:
        state = queue.popleft()
        for event in EVENTS:
            target = fsm.transitions.get((state, event))
            if target is not None and target not in seen:
                seen.add(target)
                queue.append(target)
    return frozenset(seen)


def minimal_fsm(fsm: FSM) -> FSM:
    """The Moore-minimal FSM equivalent to `fsm` restricted to its reachable
    states: unreachable states are dropped, the result is totalised over
    `EVENTS` with a fresh sink, minimised, and the sink's class is removed
    again so the returned FSM stays partial. See the module docstring for the
    full pipeline and its two documented risks.
    """
    validate_fsm(fsm)
    reachable = reachable_states(fsm)

    # Step 1: restrict to reachable states, original ids kept as-is -- the
    # deterministic renumbering only happens once, at the very end (step 4).
    restricted_labels = {s: fsm.labels.get(s, frozenset()) for s in reachable}

    # Step 2: totalise over EVENTS with one fresh sink state, reusing fsm.SINK
    # (-1) since it is already the codebase-wide "never a real state id"
    # sentinel (fsm.py) -- no need to invent a second one. The transition table
    # is built *complete and immutable* before any DFA is constructed: `dfa`
    # wraps `label`/`transition` in `functools.cache`, so a closure over a dict
    # that is still being mutated at call time would risk caching a partial
    # read of it.
    full_transition: dict[tuple[int, str], int] = {}
    for state in reachable:
        for event in EVENTS:
            full_transition[(state, event)] = fsm.transitions.get((state, event), SINK)
    for event in EVENTS:
        full_transition[(SINK, event)] = SINK  # sink self-loops on every event

    def label_fn(state: int) -> frozenset[str]:
        return _SINK_LABEL if state == SINK else restricted_labels.get(state, frozenset())

    def transition_fn(state: int, event: str) -> int:
        return full_transition[(state, event)]

    all_outputs = {label_fn(s) for s in reachable} | {_SINK_LABEL}

    # Step 3: Moore-minimise. `label` is the *initial partition* passed to
    # dfa's Hopcroft implementation, which only ever refines a partition, never
    # merges across it -- this is what gives Moore semantics (states grouped by
    # output) instead of the library's default accept/reject semantics.
    original = dfa.DFA(
        start=fsm.initial,
        inputs=set(EVENTS),
        outputs=all_outputs,
        label=label_fn,
        transition=transition_fn,
    )
    minimised = dfa.utils.minimize(original)

    # `dfa.utils.minimize` returns a DFA already renumbered to plain integers
    # (it normalises internally) and does not expose which original states
    # collapsed into which minimised state. That mapping is exactly what step 4
    # needs (to sort classes by their original member ids), so it is recovered
    # here by walking `original` and `minimised` in lockstep from their
    # respective start states: both machines are Moore-output-equivalent by
    # construction, so a single BFS over `original`'s (already totalised, hence
    # fully defined) transitions determines, for every reachable original
    # state, the minimised state it was folded into.
    origin_of: dict[int, int] = {fsm.initial: minimised.start}
    queue: deque[int] = deque([fsm.initial])
    while queue:
        state = queue.popleft()
        for event in EVENTS:
            target = transition_fn(state, event)
            if target not in origin_of:
                origin_of[target] = minimised.transition((event,), start=origin_of[state])
                queue.append(target)

    classes: dict[int, set[int]] = {}
    for original_state, minimised_state in origin_of.items():
        classes.setdefault(minimised_state, set()).add(original_state)

    # The sink's class can only ever be `{SINK}`: `_SINK_LABEL` sits outside
    # every real state's label, Hopcroft's initial partition is keyed on that
    # label, and refinement only ever splits a partition block, never merges
    # two of them -- so no real state can share the sink's class.
    sink_class = origin_of.get(SINK)
    if sink_class is not None:
        assert classes[sink_class] == {SINK}
        del classes[sink_class]

    # Step 4: deterministic renumbering -- classes sorted by the sorted tuple
    # of the original ids they contain, assigned 0..m-1 in that order.
    ordered = sorted(classes.items(), key=lambda item: tuple(sorted(item[1])))
    new_id_of = {minimised_state: i for i, (minimised_state, _) in enumerate(ordered)}

    new_labels: dict[int, frozenset[str]] = {}
    new_transitions: dict[tuple[int, str], int] = {}
    for minimised_state, members in ordered:
        new_source = new_id_of[minimised_state]
        representative = min(members)  # any member's label/successors agree
        new_labels[new_source] = restricted_labels[representative]
        for event in EVENTS:
            successor = minimised.transition((event,), start=minimised_state)
            if sink_class is not None and successor == sink_class:
                continue  # the sink was removed: this event is undefined again
            new_transitions[(new_source, event)] = new_id_of[successor]

    result = FSM(
        n_states=len(ordered),
        transitions=new_transitions,
        initial=new_id_of[origin_of[fsm.initial]],
        labels=new_labels,
    )
    validate_fsm(result)
    return result


def minimal_state_count(fsm: FSM) -> int:
    """`minimal_fsm(fsm).n_states` -- the number of Moore-equivalence classes
    among `fsm`'s reachable states."""
    return minimal_fsm(fsm).n_states


def fsm_canonical_form(fsm: FSM) -> str:
    """Canonical serialisation of `fsm`, invariant under relabelling of states.

    Built by minimising `fsm` (see `minimal_fsm`), encoding the result as an
    undirected, vertex-coloured graph gadget, and canonicalising that graph
    with BLISS (`igraph.Graph.canonical_permutation`). See the module
    docstring for the full rationale and its two documented risks.
    """
    minimal = minimal_fsm(fsm)

    # Gadget: for each transition, two fresh auxiliary vertices and three
    # edges -- state(source) -- OUT(event) -- IN(event) -- state(target).
    # OUT and IN get distinct colours, and distinct colours *per event*: that
    # is what stops both edge direction and event identity from being
    # permuted away by the graph isomorphism search. The initial-state bit and
    # the exact proposition set live in the state vertex's colour.
    vertices: list[str] = []
    state_vertex: dict[int, int] = {}
    for state in range(minimal.n_states):
        props = minimal.labels.get(state, frozenset())
        state_vertex[state] = len(vertices)
        vertices.append(f"S:{int(state == minimal.initial)}:{','.join(sorted(props))}")

    edges: list[tuple[int, int]] = []
    for (state, event), target in minimal.transitions.items():
        out_vertex = len(vertices)
        vertices.append(f"O:{event}")
        in_vertex = len(vertices)
        vertices.append(f"I:{event}")
        edges.append((state_vertex[state], out_vertex))
        edges.append((out_vertex, in_vertex))
        edges.append((in_vertex, state_vertex[target]))

    # Colour integers are local to this graph: sort the distinct colour KEYS
    # present here and take the index. Cross-graph consistency comes from the
    # returned string embedding the keys themselves, never these integers.
    distinct_colours = sorted(set(vertices))
    colour_index = {key: i for i, key in enumerate(distinct_colours)}
    colours = [colour_index[key] for key in vertices]

    n_vertices = len(vertices)
    graph = igraph.Graph(n=n_vertices, edges=edges, directed=False)
    perm = graph.canonical_permutation(sh="fl", color=colours)
    canonical_graph = graph.permute_vertices(perm)

    # Convention verified empirically against igraph==1.0.0 (pinned exactly in
    # pyproject.toml for this reason -- see module docstring risk (b)):
    # canonical vertex `k` comes from ORIGINAL vertex `perm[k]`, i.e.
    # `canonical_keys[k] = vertices[perm[k]]`. `canonical_permutation`'s own
    # English docstring reads as though `perm` maps old index -> new index;
    # empirically, in this release, it does not. Do not "simplify" this line
    # to match the prose without re-verifying against the pinned igraph build.
    canonical_keys = [vertices[perm[k]] for k in range(n_vertices)]

    # Edges as vertex pairs, numerically normalised (min, max) and numerically
    # sorted -- not string-sorted, which would put "10-2" before "2-3".
    sorted_edges = sorted(tuple(sorted(edge)) for edge in canonical_graph.get_edgelist())

    return (
        f"V={n_vertices}"
        f"|C={';'.join(canonical_keys)}"
        f"|E={';'.join(f'{a}-{b}' for a, b in sorted_edges)}"
    )


def canonicalisation_provenance() -> dict[str, str]:
    """Runtime provenance for `fsm_canonical_form`, meant to be embedded verbatim
    in the corpus manifest. See module docstring risks (a) and (b) for why each
    field matters and what it does (and does not) let a reader reproduce."""
    return {
        "igraph_version": igraph.__version__,
        "igraph_c_version": igraph.__igraph_version__,
        "bliss_version": (
            "not exposed at runtime: BLISS ships vendored inside igraph's C "
            "core with no queryable version symbol -- igraph_c_version is the "
            "closest traceable proxy, not a substitute for it"
        ),
        # `dfa` exposes no `__version__` attribute, so the installed
        # distribution's metadata is the only runtime source. It matters
        # because `dfa.utils.minimize` decides which states merge, and a
        # different minimisation would change `fsm_hash` for every
        # non-minimal machine in the corpus.
        "dfa_version": importlib.metadata.version("dfa"),
        "splitting_heuristic": "fl",
        "gadget": (
            "v1: undirected graph, one state(source)--OUT(event)--IN(event)--"
            "state(target) path per transition; vertex colours "
            "S:<initial-bit>:<sorted props> | O:<event> | I:<event>"
        ),
    }


def _digest(form: str) -> str:
    return hashlib.sha256(form.encode()).hexdigest()[:16]


def fsm_hash(fsm: FSM) -> str:
    """Identity of the FSM's dynamics and labelling alone -- no property, no goal.

    This is the unit of statistical independence for splits and confidence
    intervals (see module docstring): two specs with equal `fsm_hash` were built
    over the same graph and must be treated as structurally related, whatever
    their properties or goal say.
    """
    return _digest(fsm_canonical_form(fsm))


def safety_hash(spec: Spec) -> str:
    """Identity for **verification** (C1-C5): `fsm_hash` plus the sorted
    constraint ids, goal excluded.

    C1-C5 never evaluate `spec.goal` -- `oracle.check` sees `spec.properties`
    only -- so two specs sharing an FSM and constraints but aiming at different
    goals pose the identical verification problem. Splitting on a goal-inclusive
    identity would place one such spec in `train` and its twin in
    `test_structural` with zero hash overlap, while the model had already seen
    exactly that FSM-and-constraints pair in training: the "structurally unseen
    specification" claim would really be measuring memorisation.
    """
    validate_spec(spec)
    properties = "|".join(sorted(prop.id() for prop in spec.properties))
    return _digest(f"F={fsm_hash(spec.fsm)}|P={properties}")


def planning_hash(spec: Spec) -> str:
    """Identity for **planning** (C6), and the corpus `spec_id`.

    Here the goal is part of the problem being posed, so it is folded on top of
    `safety_hash`: the same FSM and constraints with a different `Reach` target
    is a different planning instance and must not collide.
    """
    goal = spec.goal.id() if spec.goal is not None else ""
    return _digest(f"S={safety_hash(spec)}|G={goal}")


def split_ordering_key(near_cluster_id: str, seed: str) -> str:
    """The full sha256 hexdigest of `f"{seed}|{near_cluster_id}"`.

    Under R6, the unit of split is the FSM root and a near-duplicate cluster is
    atomic -- it never straddles train/test. `near_cluster_id` is therefore the
    **only** input a split decision is allowed to consult: not the spec, not the
    trace, not the property, not any downstream result, because consulting any
    of those would let a split decision depend on what it is meant to be blind
    to. Producing `near_cluster_id` itself is a later step; this function only
    fixes the contract a split ordering is computed under, independent of that
    step's implementation. A pure function of its two string inputs, so a fixed
    `seed` gives a reproducible, examinable ordering.
    """
    return hashlib.sha256(f"{seed}|{near_cluster_id}".encode()).hexdigest()
