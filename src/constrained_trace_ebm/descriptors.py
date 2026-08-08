"""Near-duplicate FSM descriptor and split-allocation machinery (PLAN.md Rock 2,
PROTOCOL.md §1.8).

**The problem this solves.** `identity.fsm_hash` proves *equality* (two FSMs are the
same canonical automaton) and nothing else -- a cryptographic hash has no meaningful
notion of "close but not equal", and treating hash-distance as a proximity measure is
a silent, plausible-looking bug (two different hashes tell you nothing about how
similar the underlying automata are). Two FSMs can have different `fsm_hash` values
while being behaviourally almost identical (one transition edited, say). If one lands
in `train` and its near-twin lands in `test_structural`, claim C1 partly measures
memorisation, and no hash-equality test will ever catch it. Every notion of proximity
in this module therefore goes through the *descriptor* defined below, never through
`fsm_hash` or any other identity string.

**The composite descriptor.** Three components, equal weight, each a metric
normalised to `[0,1]` (PROTOCOL.md §1.8):

1. `structural_component` -- `generator.structural_features` min-max normalised with
   scalers frozen on the committed pilot pool (`fit_scalers`); values are clipped
   into `[0,1]` so an unseen candidate outside the pilot's observed range still
   yields a bounded feature.
2. `wl_histogram` -- Weisfeiler-Lehman colour-refinement histograms, rounds 0..3.
   **WL is a similarity feature, never an identity oracle**: two non-isomorphic FSMs
   can share a WL histogram at some round (see `tests/test_descriptors.py`'s
   dedicated counter-example), so `fsm_hash` -- never WL -- is what decides identity
   anywhere in this codebase.
3. `dp_profile` -- exact, uniform-event dynamic-programming occupancy profile at
   horizons 1..30.

`descriptor(fsm, scalers)` bundles the three raw components (a float vector, a
per-round histogram dict, and a float vector) into one length-3 `dtype=object`
`np.ndarray` -- the components are heterogeneous in shape and type, so a single
homogeneous float array cannot hold them; `descriptor_distance` is what turns the
bundle into a single number, computing one normalised-to-`[0,1]` L1-based
sub-distance per component and averaging them with equal (1/3) weight.

**Blockwise scanning, never an N x N matrix.** With a corpus-scale candidate pool
(>= ~1,800, PROTOCOL.md `MIN_ADMISSIBLE_POOL_CLUSTERS`), materialising all pairwise
distances would need an N x N matrix that is needlessly large and never actually
required at once -- both `compute_d_near`'s nearest-neighbour pass and
`near_cluster_ids`'s near-edge scan only ever need one pair's distance at a time to
update a running per-row minimum (nearest neighbour) or a union-find edge decision
(clustering). `_iter_pairs_blockwise` is the single shared iterator both functions
use: worst case `O(N^2 d)` time, `O(N d + N)` memory, matching PROTOCOL.md §1.8's
declared cost model.

**Farthest-first is not `kmeans_plusplus`.** `sklearn.cluster.kmeans_plusplus`
samples centres with probability proportional to `D^2` -- a *randomised* algorithm
with no controllable tie-break, not the deterministic Gonzalez 1985 greedy argmax
this module needs. `farthest_first` is the ~15-line deterministic version, ties
broken by the smaller `fsm_hash` (PROTOCOL.md §1.8, "final roots are chosen by
deterministic farthest-first traversal, with ties broken by fsm_hash").

**`allocate_splits`'s exact 120/60 totals** (`TRAIN_FSM_COUNT`,
`TEST_STRUCTURAL_FSM_COUNT`) are frozen corpus constants from PROTOCOL.md §1.1, not
caller-supplied parameters: the function's contract is specifically the frozen
protocol split, not a generic N-way allocator. A near-duplicate cluster is atomic --
every member goes to the same split -- ordered by
`sha256(NEAR_CLUSTER_SEED || near_cluster_id)` (reusing `identity.split_ordering_key`,
the one function this codebase designates for that hash) and filled by deterministic
per-cluster deficit-preference, never by consulting any downstream result (R6).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import networkx as nx
import numpy as np
import scipy
from scipy.spatial.distance import cityblock

from constrained_trace_ebm.fsm import ATOMIC_PROPS, EVENTS, FSM, T_MAX
from constrained_trace_ebm.generator import FEATURE_NAMES, structural_features
from constrained_trace_ebm.identity import minimal_fsm, split_ordering_key

# WL rounds 0..3: round 0 is the raw-label colouring (no neighbourhood
# aggregation yet), rounds 1..3 are three refinement iterations --
# `networkx.weisfeiler_lehman_subgraph_hashes(..., iterations=3,
# include_initial_labels=True)` returns exactly this: a length-4 hash list per
# node, index 0 being the (hashed) initial label. Hashing the raw label instead
# of keeping it literal changes nothing observable here: a Counter's shape is
# invariant under any injective relabelling of its keys, and sha256-style
# digests are injective for practical purposes.
WL_ROUNDS: int = 4

# Horizons 1..T_MAX (30): matches PROTOCOL.md's declared trace horizon bound.
DP_HORIZONS: tuple[int, ...] = tuple(range(1, T_MAX + 1))

# PROTOCOL.md §1.1: frozen before the pre-registration tag.
NEAR_CLUSTER_SEED: str = "0"
TRAIN_FSM_COUNT: int = 120
TEST_STRUCTURAL_FSM_COUNT: int = 60

# ponytail: block size for the pairwise scans in compute_d_near/near_cluster_ids
# (via _iter_pairs_blockwise). This does not bound per-call memory by itself --
# each pair's distance is computed and discarded immediately regardless of block
# size, so no N x N matrix is ever built at any value of this constant. Its role
# is purely to keep the *scan structure* explicit and reviewable (an N=1800 pool
# is walked in ~9x9 blocks of 200x200 index pairs, never as one flat N^2 loop
# with no visible chunk boundary). Raise it only if profiling shows the block
# bookkeeping itself (not the O(N^2) distance work, which is unavoidable at this
# N) is the bottleneck -- unlikely below a block size of a few thousand.
_NEAR_BLOCK_SIZE: int = 200


# ---------------------------------------------------------------------------
# Component 1: structural features, min-max normalised on a frozen pilot pool.
# ---------------------------------------------------------------------------


def fit_scalers(pool: list[FSM]) -> dict[str, tuple[float, float]]:
    """Min/max per `generator.FEATURE_NAMES` feature, computed once over `pool`
    (the committed pilot pool, PROTOCOL.md §1.8: "calibrated once on the
    committed, outcome-free pilot pool") and frozen thereafter -- callers must
    not refit on the full candidate pool or on any downstream result.
    """
    if not pool:
        raise ValueError("fit_scalers: pool is empty")
    rows = [structural_features(fsm) for fsm in pool]
    return {name: (min(row[name] for row in rows), max(row[name] for row in rows)) for name in FEATURE_NAMES}


def structural_component(fsm: FSM, scalers: dict[str, tuple[float, float]]) -> np.ndarray:
    """`generator.structural_features(fsm)`, min-max normalised by `scalers` and
    clipped to `[0,1]`, in `generator.FEATURE_NAMES` order.

    Clipping (rather than letting a value fall outside `[0,1]`) matters because
    `scalers` is frozen on the *pilot* pool: a candidate from the full
    generation run can legitimately have a feature value outside the pilot's
    observed min/max, and every downstream consumer of this component assumes
    values live in `[0,1]`. A degenerate scaler (`hi <= lo`, every pilot FSM
    tied on that feature) maps to `0.0` unconditionally -- ponytail: there is no
    discriminating information left to normalise, and `0.0` keeps the value in
    range without inventing one.
    """
    features = structural_features(fsm)
    out = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    for i, name in enumerate(FEATURE_NAMES):
        lo, hi = scalers[name]
        if hi <= lo:
            out[i] = 0.0
        else:
            out[i] = min(1.0, max(0.0, (features[name] - lo) / (hi - lo)))
    return out


# ---------------------------------------------------------------------------
# Component 2: Weisfeiler-Lehman colour-refinement histograms, rounds 0..3.
# ---------------------------------------------------------------------------


def _wl_graph(fsm: FSM) -> nx.DiGraph:
    """`identity.minimal_fsm(fsm)` turned into a plain (non-multi) directed
    graph for `networkx.weisfeiler_lehman_subgraph_hashes`.

    Two deliberate encoding choices, both load-bearing:

    - **Parallel-edge merge.** A minimal FSM can have several transitions
      between the same `(u, v)` pair (different events, same source and
      target) -- a `MultiDiGraph`. Measured against networkx==3.6.1:
      `weisfeiler_lehman_subgraph_hashes` raises `NetworkXNotImplemented` on a
      multigraph. Parallel edges are therefore merged into one `(u, v)` edge
      whose `wl_events` attribute is the sorted, comma-joined list of events
      that transition -- no information is dropped, it is just moved from
      "which of several edges" to "which value of one edge's attribute".
    - **Node colour.** `wl_label` combines the sorted proposition set and the
      initial-state bit into one string, the same convention
      `identity.fsm_canonical_form` uses for its own vertex colours (module
      docstring there): `"<initial-bit>:<sorted props>"`.

    Using `minimal_fsm(fsm)` (not the raw `fsm`) is what makes the resulting
    histogram invariant under relabelling "for free": two differently-labelled
    but behaviourally identical FSMs minimise to isomorphic graphs, and WL
    colour refinement is a graph-isomorphism invariant -- isomorphic graphs
    always produce identical histograms, whatever numbering `minimal_fsm`
    happened to assign to either one's states.
    """
    minimal = minimal_fsm(fsm)
    graph = nx.DiGraph()
    for state in range(minimal.n_states):
        props = minimal.labels.get(state, frozenset())
        graph.add_node(state, wl_label=f"{int(state == minimal.initial)}:{','.join(sorted(props))}")

    events_by_pair: dict[tuple[int, int], list[str]] = {}
    for (state, event), target in minimal.transitions.items():
        events_by_pair.setdefault((state, target), []).append(event)
    for (u, v), events in events_by_pair.items():
        graph.add_edge(u, v, wl_events=",".join(sorted(events)))
    return graph


def wl_histogram(fsm: FSM) -> dict[int, Counter]:
    """Per-round colour histogram of `fsm`'s minimal FSM, rounds 0..3
    (`WL_ROUNDS`): `{round: Counter(colour_hash -> node_count)}`.

    **WL is a similarity feature, never an identity oracle** (module
    docstring): two non-isomorphic FSMs can land on the same histogram at some
    round (`tests/test_descriptors.py` constructs an explicit example at round
    0). `identity.fsm_hash` is what this codebase uses to decide "same FSM",
    always -- this function must never be used for that question.

    `networkx.__version__` matters here beyond the usual pin discipline: this
    project observed (networkx==3.6.1) a runtime `UserWarning` that directed-
    graph WL hash values changed semantics in v3.5, so the exact digests this
    function returns are versioned, not just their shape -- see
    `descriptor_provenance`.
    """
    graph = _wl_graph(fsm)
    hashes = nx.weisfeiler_lehman_subgraph_hashes(
        graph,
        edge_attr="wl_events",
        node_attr="wl_label",
        iterations=WL_ROUNDS - 1,
        include_initial_labels=True,
    )
    return {r: Counter(hashes[n][r] for n in graph.nodes) for r in range(WL_ROUNDS)}


def _wl_subdistance(a: dict[int, Counter], b: dict[int, Counter]) -> float:
    """Mean, over rounds 0..3, of the normalised `L1` distance between `a`'s
    and `b`'s per-round colour distributions.

    Each round's raw histogram is first turned into a probability distribution
    over colours (divide by that round's node count -- constant across rounds,
    since WL only recolours existing nodes, never adds or removes any), then
    compared by `L1`. Two probability distributions have `L1` distance at most
    2 (disjoint support), so dividing by 2 bounds every round's contribution to
    `[0,1]`; averaging over `WL_ROUNDS` keeps the overall value in `[0,1]`.
    """
    total = 0.0
    for r in range(WL_ROUNDS):
        counts_a, counts_b = a[r], b[r]
        n_a, n_b = sum(counts_a.values()), sum(counts_b.values())
        colours = sorted(set(counts_a) | set(counts_b))
        vec_a = np.array([counts_a.get(c, 0) / n_a for c in colours])
        vec_b = np.array([counts_b.get(c, 0) / n_b for c in colours])
        total += cityblock(vec_a, vec_b) / 2.0
    return total / WL_ROUNDS


# ---------------------------------------------------------------------------
# Component 3: exact uniform-event DP occupancy profile, horizons 1..30.
# ---------------------------------------------------------------------------


def dp_profile(fsm: FSM) -> np.ndarray:
    """Exact DP occupancy profile of a uniform-random walk over `EVENTS` from
    `fsm.initial`, flattened to one length `len(DP_HORIZONS) * (1 + len(ATOMIC_PROPS)
    + len(EVENTS))` = 30 * 13 = 390 float vector, horizon-major.

    At every step, probability mass at a real state splits `1/len(EVENTS)`
    across every event; an undefined `(state, event)` sends its share into the
    absorbing sink (mass that reaches the sink never leaves -- there is no
    `(sink, event)` transition to spread it through). Per horizon `t`, the
    recorded 13 values are, in order: the sink's cumulative mass; occupancy per
    proposition (`ATOMIC_PROPS` order -- total mass on states whose label
    contains that proposition, so a state carrying two propositions
    contributes to both sums, deliberately: propositions are not mutually
    exclusive labels); occupancy per event (`EVENTS` order).

    "Occupancy per event" is a deliberate, documented interpretive choice:
    PROTOCOL.md and this module's own build brief name it without a formula.
    Here it is the probability mass that *used* that event during this exact
    step, whether the resulting transition was defined or fell into the sink
    -- i.e. `sum(p_prev[s] / len(EVENTS) for s in real_states)` grouped by
    event, not conditioned on success. This is the natural reading of "how
    much flow took event e to reach horizon t", and it is a fixed quantity
    computable without any additional convention; a narrower "only successful
    transitions" reading was considered and rejected because it would silently
    double-count with the sink-mass entry above.

    Operating on `fsm` directly (not `identity.minimal_fsm(fsm)`) is
    intentional and lossless for this computation: unreachable states never
    receive probability mass from a walk starting at `fsm.initial`, so
    including or excluding them changes nothing; and Moore-equivalent states
    that minimisation would merge already contribute identical per-step
    proposition/event totals, so summing their (unmerged) individual masses
    here equals what a minimised graph's single merged state would report.
    """
    n = fsm.n_states
    n_events = len(EVENTS)
    prop_index = {prop: i for i, prop in enumerate(ATOMIC_PROPS)}
    state_prop_idxs = [[prop_index[p] for p in fsm.labels.get(s, frozenset())] for s in range(n)]

    p = np.zeros(n, dtype=np.float64)
    p[fsm.initial] = 1.0
    sink_mass = 0.0

    rows: list[np.ndarray] = []
    for _ in DP_HORIZONS:
        new_p = np.zeros(n, dtype=np.float64)
        event_mass = np.zeros(n_events, dtype=np.float64)
        for s in range(n):
            mass = p[s]
            if mass == 0.0:
                continue
            frac = mass / n_events
            for ei, event in enumerate(EVENTS):
                event_mass[ei] += frac
                target = fsm.transitions.get((s, event))
                if target is None:
                    sink_mass += frac
                else:
                    new_p[target] += frac
        p = new_p

        prop_mass = np.zeros(len(ATOMIC_PROPS), dtype=np.float64)
        for s in range(n):
            if p[s] == 0.0:
                continue
            for idx in state_prop_idxs[s]:
                prop_mass[idx] += p[s]

        rows.append(np.concatenate(([sink_mass], prop_mass, event_mass)))

    return np.concatenate(rows)


def _dp_subdistance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two `dp_profile` vectors. Every entry
    of a `dp_profile` is itself a probability mass in `[0,1]`, so every
    per-entry absolute difference is also in `[0,1]`; the mean of such
    differences (`L1` distance divided by vector length) is therefore a
    normalised `L1` distance bounded to `[0,1]`.
    """
    return float(cityblock(a, b) / len(a))


# ---------------------------------------------------------------------------
# Composite descriptor and distance.
# ---------------------------------------------------------------------------


def descriptor(fsm: FSM, scalers: dict[str, tuple[float, float]]) -> np.ndarray:
    """The three raw descriptor components for `fsm`, bundled as a length-3
    `dtype=object` array: `[structural_component(fsm, scalers), wl_histogram(fsm),
    dp_profile(fsm)]`. `descriptor_distance` is what turns this bundle into the
    single equal-weight `[0,1]` composite distance PROTOCOL.md §1.8 defines; the
    bundle itself stays as three heterogeneous raw pieces because a WL
    histogram (a dict of Counters) cannot be losslessly folded into a fixed-size
    float vector without inventing a pool-wide colour vocabulary this module has
    no reason to maintain.
    """
    return np.array([structural_component(fsm, scalers), wl_histogram(fsm), dp_profile(fsm)], dtype=object)


def descriptor_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Equal-weight (1/3 each) average of the three `[0,1]`-normalised
    per-component sub-distances (mean absolute structural-feature difference,
    mean WL-histogram total-variation distance, mean absolute DP-profile
    difference). Each sub-distance is itself a metric derived from `L1`
    distance (symmetric, zero iff equal, triangle inequality), and a positive
    equal-weight average of metrics is again a metric -- so `descriptor_distance`
    is a true metric on the composite descriptor space, not merely a bounded
    score.
    """
    d_structural = float(cityblock(a[0], b[0]) / len(a[0]))
    d_wl = _wl_subdistance(a[1], b[1])
    d_dp = _dp_subdistance(a[2], b[2])
    return (d_structural + d_wl + d_dp) / 3.0


def descriptor_provenance(scalers: dict[str, tuple[float, float]]) -> dict[str, str]:
    """Runtime provenance for the descriptor pipeline, meant to be embedded
    verbatim in the corpus manifest -- same spirit as
    `identity.canonicalisation_provenance` (see its docstring). `scalers` is
    required (unlike a bare `descriptor_provenance()`) because one declared
    field is a hash of the frozen pilot-pool scalers themselves: without them
    there is nothing to hash.
    """
    scaler_repr = ",".join(f"{name}={scalers[name][0]!r}:{scalers[name][1]!r}" for name in sorted(scalers))
    return {
        "networkx_version": nx.__version__,
        "scipy_version": scipy.__version__,
        "wl_rounds": str(WL_ROUNDS),
        "dp_horizons": f"{DP_HORIZONS[0]}..{DP_HORIZONS[-1]}",
        "weights": "equal (1/3 each): structural, wl_histogram, dp_profile",
        "d_near_rule": "nearest-rank empirical percentile, rank=max(1, ceil(q * n)) after ascending sort of nearest-neighbour distances",
        "near_cluster_seed": NEAR_CLUSTER_SEED,
        "scalers_hash": hashlib.sha256(scaler_repr.encode()).hexdigest()[:16],
    }


# ---------------------------------------------------------------------------
# D_NEAR, near-duplicate clusters, farthest-first selection, split allocation.
# ---------------------------------------------------------------------------


def _iter_pairs_blockwise(n: int, block_size: int):
    """Yield every `(i, j)` with `0 <= i < j < n` exactly once, walking the
    implicit upper triangle in `block_size x block_size` index blocks so a
    caller (`compute_d_near`, `near_cluster_ids`) never has to reason about
    more than one block's worth of index bookkeeping at a time. No distance
    value is buffered here -- callers compute and consume each pair
    immediately -- so this alone is what keeps both functions at `O(N)` memory
    regardless of `block_size`.
    """
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            for i in range(i0, i1):
                for j in range(max(j0, i + 1), j1):
                    yield i, j


def nn_percentiles(descriptors: np.ndarray) -> dict[str, float]:
    """`p5`/`p50`/`p95` of the nearest-neighbour composite-distance vector
    (one entry per candidate: its distance to its closest *other* candidate),
    using the nearest-rank definition PROTOCOL.md §1.8 specifies: rank
    `max(1, ceil(q * n))` after ascending sort -- deliberately not
    `numpy.percentile`, whose default interpolation method is a different
    (and here, un-declared) statistic. `compute_d_near` is exactly `p5` of
    this same vector; both are computed from one shared nearest-neighbour
    pass so the pool is only scanned once.
    """
    n = len(descriptors)
    if n < 2:
        raise ValueError("nn_percentiles: need at least 2 descriptors")
    nn = np.full(n, np.inf)
    for i, j in _iter_pairs_blockwise(n, _NEAR_BLOCK_SIZE):
        d = descriptor_distance(descriptors[i], descriptors[j])
        if d < nn[i]:
            nn[i] = d
        if d < nn[j]:
            nn[j] = d
    sorted_nn = np.sort(nn)

    def _rank_value(q: float) -> float:
        rank = max(1, math.ceil(q * n))
        return float(sorted_nn[rank - 1])

    return {"p5": _rank_value(0.05), "p50": _rank_value(0.50), "p95": _rank_value(0.95)}


def compute_d_near(descriptors: np.ndarray) -> float:
    """`D_NEAR`: the nearest-rank empirical 5th percentile of the
    nearest-neighbour composite-distance vector over `descriptors` (the
    committed pilot pool). See `nn_percentiles` for the exact rank rule and
    for the `p50`/`p95` values the corpus manifest also publishes.
    """
    return nn_percentiles(descriptors)["p5"]


def near_cluster_ids(descriptors: np.ndarray, fsm_hashes: list[str], d_near: float) -> list[int]:
    """`near_cluster_id` per candidate (same order as `fsm_hashes`): connected
    components under the near-edge relation `descriptor_distance(i, j) <= d_near`,
    found by union-find over a blockwise edge scan (`_iter_pairs_blockwise`) so
    no `N x N` distance matrix is ever materialised (PROTOCOL.md §1.8).

    Cluster ids are assigned deterministically by the sorted tuple of each
    component's member `fsm_hashes` -- not by the union-find root's internal
    index, which depends on scan order and carries no meaning of its own.
    """
    n = len(fsm_hashes)
    if len(descriptors) != n:
        raise ValueError("near_cluster_ids: descriptors and fsm_hashes length mismatch")

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, j in _iter_pairs_blockwise(n, _NEAR_BLOCK_SIZE):
        if descriptor_distance(descriptors[i], descriptors[j]) <= d_near:
            union(i, j)

    members_of_root: dict[int, list[int]] = {}
    for idx in range(n):
        members_of_root.setdefault(find(idx), []).append(idx)

    ordered_roots = sorted(members_of_root, key=lambda r: tuple(sorted(fsm_hashes[i] for i in members_of_root[r])))
    cluster_id_of_root = {root: cid for cid, root in enumerate(ordered_roots)}

    return [cluster_id_of_root[find(idx)] for idx in range(n)]


def farthest_first(descriptors: np.ndarray, k: int, fsm_hashes: list[str]) -> list[int]:
    """Deterministic Gonzalez (1985) farthest-first traversal: greedily picks
    `k` indices maximising, at each step, the distance to the nearest
    already-chosen point, ties broken by the smallest `fsm_hash`.

    `sklearn.cluster.kmeans_plusplus` is not a substitute here: it samples
    centres with probability proportional to `D^2` (randomised, with no
    controllable tie-break), not a deterministic argmax. This is deliberately
    a plain ~15-line loop instead.

    The very first centre has no reference distance to maximise against, so
    it uses the same tie-break rule the rest of the traversal uses:
    smallest `fsm_hash`.
    """
    n = len(fsm_hashes)
    if not (1 <= k <= n):
        raise ValueError(f"farthest_first: k={k} out of range [1, {n}]")

    first = min(range(n), key=lambda i: fsm_hashes[i])
    chosen = [first]
    chosen_set = {first}
    min_dist = np.full(n, np.inf)
    for i in range(n):
        if i != first:
            min_dist[i] = descriptor_distance(descriptors[i], descriptors[first])

    while len(chosen) < k:
        best = -1
        best_dist = -1.0
        for i in range(n):
            if i in chosen_set:
                continue
            d = min_dist[i]
            if d > best_dist or (d == best_dist and fsm_hashes[i] < fsm_hashes[best]):
                best, best_dist = i, d
        chosen.append(best)
        chosen_set.add(best)
        for i in range(n):
            if i in chosen_set:
                continue
            d = descriptor_distance(descriptors[i], descriptors[best])
            if d < min_dist[i]:
                min_dist[i] = d

    return chosen


def allocate_splits(cluster_ids: list[int], fsm_hashes: list[str], seed: str) -> dict[int, str]:
    """Assigns every position `0..len(fsm_hashes)-1` to `"train"` or
    `"test_structural"`, honouring exact totals `TRAIN_FSM_COUNT` /
    `TEST_STRUCTURAL_FSM_COUNT` (120/60, PROTOCOL.md §1.1) with every
    `near_cluster_id`'s members kept together (R6: the split unit is the
    cluster, never the individual FSM).

    Clusters (grouped by `cluster_ids`) are ordered by
    `identity.split_ordering_key(str(cluster_id), seed)` -- the codebase's one
    designated function for this hash, so this module does not restate
    `sha256(NEAR_CLUSTER_SEED || near_cluster_id)` a second time -- then filled
    by deterministic per-cluster deficit preference: at each step, a cluster
    goes to whichever split (a) still has room for it without overshooting its
    exact target and (b) currently has the larger remaining deficit, ties going
    to `"train"`. If neither split has room for the next cluster, that is a
    genuine infeasibility (e.g. the exact 120/60 split cannot be met without
    breaking cluster atomicity) and this function raises rather than silently
    overshoot -- PROTOCOL.md's own contract for this case is "pool construction
    continues", i.e. the caller resamples more candidates, not that this
    function guesses.

    The intended caller always passes exactly 180 singleton (one-`fsm_hash`)
    clusters (PROTOCOL.md §1.8: "the 180 one-root clusters"), for which this
    reduces to a simple deficit-proportional fill and the exact-totals
    invariant is easy to see holds; multi-member clusters are supported and
    kept atomic, but are not the pipeline's steady-state input.
    """
    if len(cluster_ids) != len(fsm_hashes):
        raise ValueError("allocate_splits: cluster_ids and fsm_hashes length mismatch")

    members_of_cluster: dict[int, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        members_of_cluster.setdefault(cid, []).append(idx)

    ordered_clusters = sorted(members_of_cluster, key=lambda cid: split_ordering_key(str(cid), seed))

    train_count = 0
    test_count = 0
    assignment: dict[int, str] = {}
    for cid in ordered_clusters:
        idxs = members_of_cluster[cid]
        size = len(idxs)
        train_deficit = TRAIN_FSM_COUNT - train_count
        test_deficit = TEST_STRUCTURAL_FSM_COUNT - test_count
        train_fits = train_deficit >= size
        test_fits = test_deficit >= size

        if train_fits and (not test_fits or train_deficit >= test_deficit):
            split = "train"
        elif test_fits:
            split = "test_structural"
        else:
            raise RuntimeError(
                f"allocate_splits: cluster {cid} (size {size}) fits neither split without "
                f"overshoot -- train deficit={train_deficit}, test deficit={test_deficit}"
            )

        for idx in idxs:
            assignment[idx] = split
        if split == "train":
            train_count += size
        else:
            test_count += size

    if train_count != TRAIN_FSM_COUNT or test_count != TEST_STRUCTURAL_FSM_COUNT:
        raise RuntimeError(
            f"allocate_splits: totals {train_count}/{test_count} != exact "
            f"{TRAIN_FSM_COUNT}/{TEST_STRUCTURAL_FSM_COUNT}"
        )
    return assignment
