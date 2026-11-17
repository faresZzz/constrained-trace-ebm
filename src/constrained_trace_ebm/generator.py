"""Certified construction of corpus root FSMs (PLAN.md Rock 2, révision 8).

**Why this replaces a rejection loop.** The prior corpus generator (`corpus.py`,
now dead) drew a fully random FSM and then filtered it through a chain of
acceptance guards; measured acceptance was 0.236% (42 865 draws for 116 specs).
A filter that heavy does not sample the declared domain -- it *chooses* a
distribution nobody can name, because whatever the filter happens to reject
correlates with whatever structural properties the filter checks. This module
instead builds each root by choosing, at each step, only among options that
are already valid (reachable, in-bounds, well-labelled) -- the randomness
picks *which* valid option, never "hope this valid by chance". Reachability
in particular is never checked-and-retried: it is true by construction (the
backbone step below), the same idea `corpus.py::_build_transitions` used for
its own transition table, transposed here into a full root-construction
pipeline (that function is not imported -- it dies with the rest of
`corpus.py`).

**Two separate concerns, two separate mechanisms.** `sample_root` builds one
FSM aimed at a given minimal-state-count stratum and, loosely, at the tertile
bin of a couple of continuous structural features (see its docstring for
exactly which, and the honest limits of that aim). `generate_roots` is what
actually *enforces* the corpus's two hard distributional rules -- exact
stratum membership (never silently reassigned) and per-feature marginal
quotas (never a cartesian product of bins). `sample_root` proposes; only
`generate_roots` accepts or rejects.

**Calibration is a separate, committed, blind step (R9).** `build_pilot_pool`
draws a pool from one literal fixed seed, before any of the roots that will
actually ship are sampled, and `pilot_bin_edges` reduces that pool to tertile
cut points for each structural feature. No result downstream of the pilot
pool is allowed to feed back into it -- that is what "blind to the result"
means here, and it is why `build_pilot_pool` takes its seed as a required
argument rather than picking one itself: the corpus-build call site is the
one place that literal has to be visible and versioned, not buried in this
module.

**Negative result, documented on purpose (2026-08-08): a T2 witness-spread
guard at root-generation time does not work, and was removed.** PROTOCOL.md:238
caps any one horizon-position quartile at 50% of T2 first-witness positions.
A guard was added here that computed the *exact* feasible set of T2
first-witness step positions from the raw FSM alone (forward safe layers
plus a backward legal-suffix table, `witness._safe_layers`/
`witness._can_walk_table`) and rejected a root whose set concentrated in one
quartile at any of horizons `(14, 22, 30)`. Measured over 27 train cohorts:
**11.1% passed (3/27), against 14.8% without the guard** -- essentially no
gain, and the specific cohort the guard was meant to fix (0/9 valid witnesses)
stayed at 0/9, still failing with the identical reason,
`first_witness_quartile_mass_exceeded`, on all 24 measured occurrences.

The cause is structural, not a tuning problem: the feasible set this module
can compute at generation time is necessarily a *superset* of the true one.
A real T2 witness must also keep every other constraint's monitor -- in
particular a `RespondWithin`'s deadline -- from firing first, but no other
constraint exists yet when a root is being generated; only `specs.py`, once
it has assembled the full `Spec`, knows what `RespondWithin` (if any) will
run alongside a given `Never`. A well-spread superset can -- and, measured,
does -- contain a badly concentrated true subset once that monitor is
applied. T2 witness-position spread is therefore not a property of the FSM
root alone: it is decided by the interaction between `Never` and whichever
`RespondWithin` a spec later pairs it with, so it cannot be certified here.
The control belongs in `specs.py`, at the point where the full spec (and
therefore the real feasible set) exists.

The guard's removal has a measured cost worth keeping on record too, so a
future attempt at the *right* level knows the ceiling it is competing
against: portage (fraction of gadget-passing candidates that also cleared
the now-removed guard), 500 raw candidates/stratum, was 38.0% / 36.4% /
35.1% / 35.6% for strata 7/8/9/10 respectively -- removing it recovers
roughly that much throughput in `generate_roots`.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import statistics
from collections import deque
from dataclasses import dataclass

import igraph

from constrained_trace_ebm.fsm import ATOMIC_PROPS, EVENTS, FSM, MAX_STATES
from constrained_trace_ebm.identity import fsm_hash, minimal_state_count
from constrained_trace_ebm.properties import Never
from constrained_trace_ebm.validate import ValidationError, validate_fsm
from constrained_trace_ebm.witness import _never_forbidden_states

# witness.py is safe to import from here (fsm/monitors/oracle/properties/
# traces/search only -- verified: none of those import generator.py). census.py
# and specs.py are NOT: specs.py imports generator.Root, so generator.py
# importing either would cycle -- relevant if a future check ever wants a
# specs.py/census.py constant again.

# The stratification axis (RULE DURE 1 below): minimal state counts 4..10,
# matching corpus.py's old N_STATES_MIN/N_STATES_MAX range, now expressed as
# a target on the *minimised* state count rather than the raw draw.
# Strata start at GADGET_MIN_STATES, not at 4 (user decision D4, 2026-08-08).
#
# A root can only carry claim C6 if forbidding a monitored proposition makes
# reaching the goal *strictly* more expensive while still leaving it reachable.
# That needs a unique shortest main path `s0 -> p1 -> p2 -> t` plus a detour
# chain `q1 -> q2 -> q3` avoiding both `p1` and `p2` -- seven states, and the
# floor is exact, not conservative (see GADGET_MIN_STATES for the worked proof
# that self-loops cannot pad a shortest path).
#
# Measured on 500 raw candidates per stratum: strata 4, 5 and 6 carry the gadget
# 0.00% of the time -- structurally, not by bad luck -- against 43.6%-49.6% for
# strata 7..10. Keeping 4..6 in the stratification would make `generate_roots`
# unable to ever return.
#
# This is reported as a *finding*, not a limitation worked around: below seven
# states a minimal FSM cannot host both a non-vacuous goal and a constraint that
# strictly raises the cost of reaching it. The corpus's declared domain is
# therefore minimal FSMs of 7..10 states, and it must be stated in the manifest.
# The split totals divide exactly on four strata: 120 = 4 x 30, 60 = 4 x 15.
# Defined below GADGET_MIN_STATES, since it is derived from it.

# Reference this replaces (module docstring): 0.236% acceptance, 42 865 draws
# for 116 specs, from the pre-révision-8 rejection-sampling pipeline.
OLD_PIPELINE_ACCEPTANCE_REFERENCE = 0.00236

# Hard abandon (RULE DURE 2's companion): generate_roots must never return a
# silently-incomplete corpus. Exhausting this budget without satisfying every
# stratum's quota is a loud RuntimeError, not a partial result.
#
# Raised from 10 000 to 30 000 on 2026-08-08, when restricting the strata to
# 7..10 (decision D4) left the run at 116/120 with stratum 8 short at 26/30 and
# six marginal bins simultaneously at cap. Measured at 30 000: 120/120, balanced
# exactly 30 per stratum, 12 987 candidates drawn, 10.2 s.
#
# This is a *termination* bound, not a measurement-affecting constant. The
# acceptance region is fixed entirely by the pilot-derived caps and the gadget
# check; drawing more candidates cannot make an unacceptable root acceptable, so
# it cannot bias *which* roots enter the corpus -- only whether enough are
# collected before giving up. Raising BIN_TOLERANCE instead would have moved the
# acceptance region after seeing a result, which R1 forbids.
HARD_ABANDON_CANDIDATES = 30_000

# Per-root share of the abandon budget, used to scale it with `n_target` (see
# `generate_roots`). Measured at ~108 candidates per accepted root for
# n_target = 120; 200 leaves roughly 2x margin.
_CANDIDATES_PER_ROOT_BUDGET = 200

# Minimum raw states for the certified-goal gadget (see sample_root's
# docstring for the construction). This is 7, not the 5 an initial estimate
# assumed -- that estimate relied on self-loops padding a detour's shortest-
# path length ("s0 -> q1 -> q1 -> t is 3 steps"), which is false: BFS shortest
# distance never uses a self-loop when a direct edge exists, so a detour
# q1 -(self-loop)-> q1 -> t has real distance 2, identical to a plain
# s0 -> q1 -> t with no self-loop at all. Verified directly (not assumed):
#
#   transitions = {(0,'e1'): 1, (1,'e2'): 1, (1,'e3'): 2}   # s0=0, q1=1, t=2
#   bfs_distance(transitions, 0, 2) == 2   # not 3
#
# A detour strictly longer than a length-3 main path therefore needs a real
# chain with no shortcut edge into the target from any but its last node --
# for a length-4 detour that is 3 fresh states (q1, q2, q3), verified the
# same way:
#
#   transitions = {(0,'e1'):1, (1,'e2'):2, (2,'e3'):3,            # main: s0-p1-p2-t
#                  (0,'e4'):4, (4,'e5'):5, (5,'e6'):6, (6,'e7'):3} # detour: s0-q1-q2-q3-t
#   bfs_distance(transitions, 0, 3) == 3
#   bfs_distance(transitions, 0, 3, forbidden={1}) == 4  # avoiding p1
#   bfs_distance(transitions, 0, 3, forbidden={2}) == 4  # avoiding p2
#
# So the true floor is 1 (s0) + 3 (p1, p2, t on the main path) + 3 (q1, q2,
# q3 on the detour chain) = 7, not 5.
GADGET_MIN_STATES = 7

_STRATA: tuple[int, ...] = tuple(range(GADGET_MIN_STATES, MAX_STATES + 1))  # (7, 8, 9, 10)

FEATURE_NAMES: tuple[str, ...] = (
    "minimal_states",
    "transition_density",
    "n_scc",
    "max_scc_size",
    "reachable_diameter",
    "cyclomatic_rank",
    "self_loop_rate",
)

# ponytail: bootstrapping build_pilot_pool needs *some* bin_edges to hand
# sample_root (it only reads the "transition_density" and "self_loop_rate"
# entries -- see sample_root's docstring), but bin_edges is exactly what the
# pilot pool exists to compute -- using the real bin_edges here would be
# circular, and re-deriving them from a not-yet-built pool is impossible.
# These two entries are a fixed, literal, never-tuned guess wide enough to
# give the pilot pool real spread; they are never used past pilot-pool
# construction, and never read for any of the other five feature names.
_NEUTRAL_BIN_EDGES: dict[str, tuple[float, float]] = {
    "transition_density": (0.35, 0.65),
    "self_loop_rate": (0.10, 0.30),
}

# ponytail: a flat tertile-index -> back-edge probability table, used only to
# vary SCC/cyclomatic structure across candidates (see sample_root step 3).
# It is not an inverse of cyclomatic_rank's own bin edges -- those are raw
# integer counts with no closed-form mapping back to a per-edge probability
# at construction time -- so this table is a coarse, literal, three-level
# knob instead. Revisit with an explicit inverse if measured bin coverage on
# n_scc/max_scc_size/cyclomatic_rank in generate_roots.bin_counts is thin.
_CYCLE_BIAS_BY_TERTILE: tuple[float, float, float] = (0.05, 0.25, 0.55)

# Marginal quota tolerance (R1: declared once, never adjusted after seeing a
# run's outcome). The cap per (feature, bin) is NOT n_target/3 -- a uniform
# "1/3 per bin" assumption is false by construction for several features: an
# earlier version of this module used a flat slack multiplier tuned upward
# (1.5 -> 2.0 -> 2.5) until a specific run stopped failing, which is exactly
# what R1 forbids, and it made the mechanism decorative besides (at slack
# 2.5, n_target=1800, the cap was 1500 per bin -- nothing this module can
# plausibly produce ever gets close to that). The cap is now read off the
# pilot pool's own realised bin shares instead (`pilot_bin_shares`): a bin
# the pilot pool rarely populates gets a proportionally small cap, a bin it
# never populates (measured: n_scc's low bin, structurally unreachable --
# n_scc >= 1 always) gets a cap of 0, and BIN_TOLERANCE only pads each of
# those pilot-measured shares by a fixed 10%, decided here once and not
# reopened to make any particular seed or n_target pass. If a run hits
# HARD_ABANDON_CANDIDATES with this tolerance, that is real information about
# which (feature, bin) the construction cannot fill at the rate the pilot
# pool predicts -- report it, do not raise this constant to clear it.
BIN_TOLERANCE = 0.10

# D6 "non-private labels" pools (see `sample_root`'s docstring, step 0): the
# 15 size-2 subsets of ATOMIC_PROPS, and the 22 subsets of size 0..2 built
# from them (1 empty + 6 singletons + 15 pairs). Both are static -- no rng
# involved in building them -- so defining them here adds no randomness and
# does not reorder any of sample_root's existing draws.
_ATOMIC_PROP_PAIRS: tuple[frozenset[str], ...] = tuple(
    frozenset(pair) for pair in itertools.combinations(ATOMIC_PROPS, 2)
)  # C(6, 2) == 15
_SUBSETS_SIZE_0_TO_2: tuple[frozenset[str], ...] = (
    (frozenset(),) + tuple(frozenset({p}) for p in ATOMIC_PROPS) + _ATOMIC_PROP_PAIRS
)  # 1 + 6 + 15 == 22

_LABEL_REDRAW_BUDGET = 50  # D6 step (5): re-draw step (3) at most this many times


# ---------------------------------------------------------------------------
# 1. Structural features -- deterministic, relabelling-invariant, igraph-based.
# ---------------------------------------------------------------------------


def structural_features(fsm: FSM) -> dict[str, float]:
    """Seven structural features of `fsm`, computed on `fsm` **as drawn**.

    **Never on `identity.minimal_fsm(fsm)`** (DO-18, 2026-09-08). Moore
    minimisation partitions states on their labels, so routing the quota
    features through it made bin occupancy depend on the label vocabulary:
    corpus v3's non-private labels (rule 1) silently moved candidates between
    bins, and `generate_roots` starved on `bin_full` without anything saying
    why. The quotas measure topology; topology is what they now read. For any
    root actually delivered the two computations agree anyway --
    `generate_roots` rejects `minimal_state_count(fsm) != stratum` as
    `wrong_stratum`, and a bijective Moore quotient leaves the graph
    isomorphic, so every metric below is unchanged (asserted by a test).

    Renaming-invariant "for free": every feature below is a graph isomorphism
    invariant (vertex/edge counts, component structure, diameter) computed
    with igraph, which does not care how vertices happen to be numbered --
    isomorphic graphs return the same value on every metric here. The edge
    list below is built by iterating `fsm.transitions`, whose insertion order
    `sample_root` fixes by construction -- so nothing here depends on dict/set
    iteration order or `PYTHONHASHSEED`.

    - `minimal_states`: `fsm.n_states` (equal to the minimal count for every
      delivered root, see above).
    - `transition_density`: `len(fsm.transitions) / (n_states * len(EVENTS))`.
    - `n_scc` / `max_scc_size`: strongly-connected-component count and largest
      size, via `Graph.connected_components(mode="strong")`.
    - `reachable_diameter`: `Graph.diameter(directed=True, unconn=True)`.
      Convention chosen explicitly (a documented pitfall, not a default left
      alone): `minimal_fsm` only guarantees every state is reachable *from*
      the initial state, not that every pair is mutually reachable, so most
      minimal FSMs are not strongly connected (transient states feeding a
      cyclic core). `unconn=False` would then return +inf for nearly every
      candidate, which is useless as a tertile-binned feature; `unconn=True`
      takes the longest *finite* shortest path instead (0 for a
      single-vertex or edgeless graph -- verified empirically, see
      `tests/test_generator.py`).
    - `cyclomatic_rank`: `ecount - vcount + n_weakly_connected_components`.
      No dedicated igraph method for a directed circuit rank, so computed by
      hand from `Graph.ecount()`/`vcount()`/`connected_components(mode="weak")`.
    - `self_loop_rate`: `sum(Graph.is_loop()) / ecount` (0.0 if `ecount == 0`).

    Two measured igraph==1.0.0 pitfalls this deliberately avoids: `Graph.girth()`
    ignores edge direction (returns 3 on a DAG whose true shortest *directed*
    cycle is 5 -- not used anywhere here), and `Graph.simple_cycles` requires
    the integer constant `igraph.OUT`, not the string `"out"` its own
    docstring shows (not used here either -- no short-cycle count is computed
    by this function).
    """
    n = fsm.n_states
    edges = [(state, target) for (state, _event), target in fsm.transitions.items()]

    graph = igraph.Graph(n=n, edges=edges, directed=True)
    ecount = len(edges)

    scc_sizes = graph.connected_components(mode="strong").sizes()
    n_wcc = len(graph.connected_components(mode="weak"))
    self_loops = sum(graph.is_loop())
    diameter = graph.diameter(directed=True, unconn=True)

    return {
        "minimal_states": float(n),
        "transition_density": ecount / (n * len(EVENTS)),
        "n_scc": float(len(scc_sizes)),
        "max_scc_size": float(max(scc_sizes)) if scc_sizes else 0.0,
        "reachable_diameter": float(diameter),
        "cyclomatic_rank": float(ecount - n + n_wcc),
        "self_loop_rate": (self_loops / ecount) if ecount else 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Calibration -- one committed, result-blind pilot pool, reduced to tertiles.
# ---------------------------------------------------------------------------


def build_pilot_pool(seed: int, n_candidates: int) -> list[FSM]:
    """`n_candidates` FSMs from `sample_root`, cycling the 7 strata in order,
    built with a fixed neutral `bin_edges` guess (module-level constant, see
    its docstring) rather than real tertiles -- this pool is what produces
    those tertiles (`pilot_bin_edges`), so it cannot depend on them.

    Samples **the delivered population** (DO-20, 2026-09-08): same strata
    `7..10` in cycle, gadget verified, exact stratum -- the same filters as
    `generate_roots` minus the quotas themselves. It used to keep drifted and
    gadget-less roots ("still useful pilot data"), so the tertiles and bin
    shares were calibrated on a population that is not the one shipped; that
    mismatch is what put 46% of v2's production attempts on `bin_full`, and
    rule 1 widened it because gadget roots change labels and the rest do not.
    Size rule and seed derivation are unchanged (R9).

    R9 (module docstring): `seed` must be one literal, fixed value, chosen
    once at the corpus-build call site and never re-picked after seeing a
    downstream result -- this function only executes that choice, it does
    not make it.
    """
    rng = random.Random(seed)
    pool: list[FSM] = []
    attempts = 0
    max_attempts = max(1, n_candidates) * 20
    while len(pool) < n_candidates:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"build_pilot_pool: only {len(pool)}/{n_candidates} valid candidates "
                f"after {attempts} attempts (seed={seed})"
            )
        target = _STRATA[attempts % len(_STRATA)]
        attempts += 1
        try:
            candidate = sample_root(rng, target, _NEUTRAL_BIN_EDGES)
        except NonPrivateLabelsExhausted:
            continue  # D6 condition (4) unmet after its own retries -- same as a None candidate here
        if candidate is None:
            continue
        if minimal_state_count(candidate.fsm) != target:
            continue  # DO-20: exact stratum, as generate_roots requires
        if not _gadget_verified(candidate):
            continue  # DO-20: gadget verified, as generate_roots requires
        pool.append(candidate.fsm)
    return pool


def pilot_bin_edges(pool: list[FSM]) -> dict[str, tuple[float, float]]:
    """Two tertile cut points per feature in `FEATURE_NAMES`, computed over
    `pool` with `statistics.quantiles(..., n=3)` (stdlib, default "exclusive"
    method). `sample_root`'s bins are `[lo, b1)`, `[b1, b2)`, `[b2, hi]` --
    see `_bin_index`."""
    if not pool:
        raise ValueError("pilot_bin_edges: pool is empty")
    rows = [structural_features(fsm) for fsm in pool]
    edges: dict[str, tuple[float, float]] = {}
    for name in FEATURE_NAMES:
        values = sorted(row[name] for row in rows)
        b1, b2 = statistics.quantiles(values, n=3)
        edges[name] = (b1, b2)
    return edges


def pilot_bin_shares(
    pool: list[FSM], bin_edges: dict[str, tuple[float, float]]
) -> dict[str, tuple[float, float, float]]:
    """For each feature, the fraction of `pool` landing in bin 0 / 1 / 2 of
    `bin_edges` (via `_bin_index`) -- the realised share `generate_roots`'s
    marginal quota caps are derived from (R9: read off the same committed,
    result-blind pool that produced `bin_edges`, never assumed to be a
    uniform 1/3 each).

    This is *not* redundant with `bin_edges` being tertile cut points:
    `statistics.quantiles` only guarantees the pool splits close to evenly
    when feature values are continuous and rarely tied. Several features
    here are small-range integers with heavy ties at their minimum (`n_scc`,
    `max_scc_size` are both bounded below by 1 -- a graph always has >= 1
    SCC), so the realised split can be far from even; measured on a 500-FSM
    pilot pool (`build_pilot_pool(20260807, 500)`): `n_scc` shares came out
    `(0.0, 0.598, 0.402)` and `max_scc_size` `(0.0, 0.622, 0.378)` -- nowhere
    near `(0.33, 0.33, 0.33)` -- while `self_loop_rate`, a genuinely
    continuous ratio, came out close to even at `(0.332, 0.332, 0.336)`.
    Reporting that lopsidedness honestly, not smoothing it into a fake
    uniform target, is the entire point of this function existing separately
    from `pilot_bin_edges`.
    """
    if not pool:
        raise ValueError("pilot_bin_shares: pool is empty")
    rows = [structural_features(fsm) for fsm in pool]
    n = len(rows)
    shares: dict[str, tuple[float, float, float]] = {}
    for name in FEATURE_NAMES:
        counts = [0, 0, 0]
        for row in rows:
            counts[_bin_index(row[name], bin_edges[name])] += 1
        shares[name] = (counts[0] / n, counts[1] / n, counts[2] / n)
    return shares


def pilot_pool_hash(pool: list[FSM]) -> str:
    """sha256 hex digest of the sorted, `|`-joined `fsm_hash` values of `pool`
    -- a compact, order-independent fingerprint of exactly which committed
    pilot pool a given `bin_edges` (and, downstream, a manifest) came from,
    without embedding the whole pool. Sorting the hash strings (not the FSMs)
    makes this independent of pool construction order."""
    return hashlib.sha256("|".join(sorted(fsm_hash(fsm) for fsm in pool)).encode()).hexdigest()


def _bin_index(value: float, edges: tuple[float, float]) -> int:
    """0 if `value < b1`, 1 if `b1 <= value < b2`, else 2."""
    b1, b2 = edges
    if value < b1:
        return 0
    if value < b2:
        return 1
    return 2


# ---------------------------------------------------------------------------
# 3. sample_root -- the certified construction.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Root:
    """One `sample_root` candidate: `fsm`, plus the certified-goal gadget's
    three states if the gadget was buildable at this size (`n_states >=
    GADGET_MIN_STATES`) -- `goal_state` is the Reach target `t`, `p1`/`p2`
    are the two path-only states whose labels each independently force a
    strictly-longer detour when forbidden (see `sample_root`'s docstring).
    All three are `None` together when the gadget could not be attempted
    (too few states); `generate_roots` is what turns that into a counted
    `"no_goal_gadget"` rejection, not this dataclass.

    `specs.py` reads `goal_state`/`p1`/`p2` directly to build a `Reach` goal
    and two `Never` constraints that are certified, by construction and by
    `generate_roots`'s own BFS re-verification, to satisfy C6's strict cost
    inequality -- it does not need to re-derive them by search.

    `label_retries` is D6's own bookkeeping: how many times step (3) (the
    non-gadget label fill) was re-drawn before condition (4) held, `0` when
    it held on the first draw. Only meaningful when `goal_state` is not
    `None`; `generate_roots` folds it into `mean_label_retries_by_stratum`.
    """

    fsm: FSM
    goal_state: int | None
    p1: int | None
    p2: int | None
    label_retries: int = 0


class NonPrivateLabelsExhausted(Exception):
    """Raised by `sample_root` when D6's certified condition (4) -- every
    atom of `C_A`/`C_B`/`G` appears on some state outside `{p1, p2,
    goal_state}` -- still fails after `_LABEL_REDRAW_BUDGET` re-draws of step
    (3) alone (the leurre from step (2) is never re-drawn). `generate_roots`
    counts this under its own rejection reason, `"non_private_labels"`, never
    folded into `"invalid_construction"` (which is `ValidationError`, a
    structurally different failure)."""

    def __init__(self, retries: int) -> None:
        super().__init__(f"D6 condition (4) still unmet after {retries} re-draws of step (3)")
        self.retries = retries


def _bfs_distance(
    transitions: dict[tuple[int, str], int],
    start: int,
    target: int,
    forbidden: frozenset[int] = frozenset(),
) -> int | None:
    """Fewest transitions from `start` to `target`, or `None` if unreachable.
    A `forbidden` state (including `start` itself) can never appear on the
    walk -- `forbidden` is meant to be `witness._never_forbidden_states`'s
    output (every state whose label is a superset of the forbidden props),
    used here to answer "is the goal still reachable, and how far, if this
    Never constraint is in force" with a plain BFS rather than the
    monitor-aware search `witness.py` itself needs for a full multi-property
    spec (there is no spec yet at this point, only the raw FSM)."""
    if start in forbidden:
        return None
    if start == target:
        return 0
    seen = {start}
    queue: deque[tuple[int, int]] = deque([(start, 0)])
    while queue:
        state, dist = queue.popleft()
        for event in EVENTS:
            nxt = transitions.get((state, event))
            if nxt is None or nxt in seen or nxt in forbidden:
                continue
            if nxt == target:
                return dist + 1
            seen.add(nxt)
            queue.append((nxt, dist + 1))
    return None


def sample_root(
    rng: random.Random,
    target_size: int,
    bin_edges: dict[str, tuple[float, float]],
) -> Root | None:
    """Build one candidate FSM with `target_size` raw states, aimed loosely at
    the structural bins described by `bin_edges`, and return it (wrapped in a
    `Root`, with the certified-goal gadget's states if built) iff it passes
    `validate_fsm` -- else `None`.

    In order:

    0. **Certified-goal gadget**, only when `n_states >= GADGET_MIN_STATES`
       (else skipped entirely -- see step 0's own note below): a main path
       `s0 -> p1 -> p2 -> t` (length 3, the minimum this project's gadget
       contract allows) and a detour `s0 -> q1 -> q2 -> q3 -> t` (length 4,
       a real 3-state chain with no shortcut edge into `t` from any state
       but its last -- see `GADGET_MIN_STATES`'s comment for why a
       self-loop-padded 1-state detour does *not* work: BFS shortest
       distance ignores self-loops whenever a direct edge exists). `p1`,
       `p2`, and `t` each get a certified size-2 label (D6's "non-private
       labels" construction, `_ATOMIC_PROP_PAIRS`/`_SUBSETS_SIZE_0_TO_2`):
       three *distinct* size-2 subsets `C_A`, `C_B`, `G` of `ATOMIC_PROPS`
       drawn uniformly without replacement (atom overlap between them is
       explicitly allowed -- only the three *sets* differ), assigned
       `labels[p1] = C_A`, `labels[p2] = C_B`, `labels[t] = G`. Unlike the
       old reserved-singleton scheme this replaces, `C_A`/`C_B`/`G`'s
       individual *atoms* are deliberately not excluded from every other
       state's label pool -- D6's whole point is that privacy would leak
       the certified conjunctions' identity to a learner, so a "leurre"
       (decoy) state and every other non-gadget state instead draw from a
       pool that only excludes the four *exact* conjunctions (`C_A`, `C_B`,
       `G`, and the decoy's own), and condition (4) then requires every
       individual atom of `C_A`/`C_B`/`G` to still surface on at least one
       state outside `{p1, p2, t}` -- see the label-assignment code below
       for the full construction and its bounded retry. By construction:
       `Never(labels[p1])` forbids exactly the states whose label is a
       superset of `C_A` (at construction time, just `{p1}` itself), which
       lies on the *only* length-3 route to `t`, so `t` stays reachable
       solely via the length-4 detour -- a strictly larger cost, which is
       C6's whole requirement -- and `Never(labels[p2])` gives the same
       guarantee independently, from the *other* main-path state, for
       whichever second constraint a spec needs it for.

       **This is "by construction", not "verified here".** Steps 1-4 below
       still add random extra edges over the *whole* FSM including the
       gadget's states, and any one of them could accidentally create a
       shortcut into `t` that undercuts the detour, or into `p1`/`p2` that
       wasn't there before. `sample_root` does not re-check this -- it only
       proposes it -- because the check needs two real BFS runs on the
       *fully constructed* transition table, and `generate_roots` is what
       counts and reports the result (`"no_goal_gadget"`); duplicating that
       check here would just hide the same rejection under a different name.
       When the gadget cannot be attempted at all (`n_states <
       GADGET_MIN_STATES`), the returned `Root` carries
       `goal_state=p1=p2=None` and step 5 below falls back to its pre-gadget
       form -- `generate_roots` turns that `None` directly into
       `"no_goal_gadget"` too, which is exactly the measurement this
       floor's whole point is to expose per stratum.
    1. **Reachable backbone for whatever states the gadget didn't claim**: a
       random permutation of the states outside the gadget (all of `1..n-1`
       when no gadget was built), walked from state 0, one random legal
       event per hop -- transposed from `corpus.py::_build_transitions`'s
       same backbone idea, not imported (that module dies with the
       rejection-sampling pipeline). Every state is reachable from the
       initial state *by construction*, gadget or not.
    2. **Density-targeted extra edges**: a target transition density is drawn
       from one of `bin_edges["transition_density"]`'s three tertile bins
       (bin chosen uniformly, value uniform within it), and that many extra
       `(state, event) -> state` slots are filled -- picked from the *unused*
       event slots only, so no backbone/gadget assignment is ever overwritten.
    3. **Self-loop rate + cycle closure**: among those same extra slots, a
       sampled count (from `bin_edges["self_loop_rate"]`) is forced to
       self-loop; the remainder each become a "back edge" (target drawn from
       backbone/gadget positions at or before the source's own position --
       the only way a cycle can appear over a backbone that is otherwise a
       simple forward path) with probability `_CYCLE_BIAS_BY_TERTILE[bin]`,
       `bin` drawn uniformly per candidate. This is a real but *loose* aim at
       `n_scc`/`max_scc_size`/`cyclomatic_rank`'s bins: those four features
       have no closed-form construction-time inverse (see the module-level
       comment on `_CYCLE_BIAS_BY_TERTILE`), so what is targeted exactly is
       density and self-loop rate; SCC/cyclomatic *variety* is what this step
       produces, and `generate_roots`'s marginal quotas are what actually
       curate it into per-bin balance.
    4. Any `(state, event)` slot beyond the sampled density target is simply
       left undefined -- the FSM stays partial (deliberately permissive, per
       `fsm.py`'s module docstring), and since `transitions` is a plain dict
       keyed on `(state, event)`, no slot is ever assigned twice.
    5. **Constructive proposition assignment for whatever the gadget didn't
       already label.** When the gadget was built (step 0), `p1`/`p2`/`t` are
       already labelled with `C_A`/`C_B`/`G`; `s0` and the detour states draw
       a leurre plus D6's non-private fill (see step 0's own paragraph above
       for the full construction, including condition (4)'s bounded retry),
       and any states beyond the base 7-state gadget (strata 8-10) draw from
       the same 18-subset pool the fill used -- condition (4) is already
       satisfied by the base gadget states alone, so these extra states never
       participate in the retry. When no gadget was built, this
       falls back to the pre-gadget scheme: one atomic proposition is picked
       as the future `Reach` target and *excluded* from the initial state's
       label; a non-initial state is given that proposition explicitly; and,
       whenever there are at least two non-initial states, the last one is
       forced to the complement of the first non-initial state's label
       (guaranteed distinct: a proper subset of a nonempty universe is never
       equal to its own complement) -- this is the pre-gadget substitute for
       "at least two distinct label sets", which the gadget path already gets
       for free from `p1`/`p2`'s distinct reserved propositions. Certifying
       the T1/T2/T3 tier witnesses themselves is a separate, later plan step
       (see the module docstring) -- this step only avoids ruling them out
       structurally.
    6. `validate_fsm(fsm)`; return the `Root` on success, `None` on
       `ValidationError` (e.g. `target_size` outside `[1, MAX_STATES]`).

    **Why the returned FSM is normally already minimal.** Step 5 (either
    branch) forces at least two distinct label sets among non-initial states,
    which is most of what makes states mutually distinguishable
    (Moore-equivalence merges two states only when every reachable pair of
    them agrees on label *and* transition behaviour). It is not a proof --
    two states could still coincide on both by chance -- but it is why
    `minimal_state_count(fsm) == target_size` holds in practice for nearly
    every candidate (measured pre-gadget: 350/350 on a real run -- see
    `generate_roots`'s docstring), rather than being a rare fluke
    `generate_roots`'s `"wrong_stratum"` rejection has to do most of the
    work filtering out.
    """
    n = target_size
    transitions: dict[tuple[int, str], int] = {}
    events_used: dict[int, set[str]] = {s: set() for s in range(n)}
    labels: dict[int, frozenset[str]] = {}

    goal_state = p1 = p2 = None
    reserved_order = [0]  # states the gadget (if any) wires directly, construction order
    label_retries = 0  # D6 step (5)'s redraw count; stays 0 below GADGET_MIN_STATES

    # Step 0: certified-goal gadget, only if there is room for it.
    if n >= GADGET_MIN_STATES:
        p1, p2, goal_state, q1, q2, q3 = 1, 2, 3, 4, 5, 6
        reserved_order = [0, p1, p2, goal_state, q1, q2, q3]

        e_s0_main, e_s0_detour = rng.sample(EVENTS, 2)
        e_p1, e_p2, e_q1, e_q2, e_q3 = (rng.choice(EVENTS) for _ in range(5))
        transitions[(0, e_s0_main)] = p1
        transitions[(p1, e_p1)] = p2
        transitions[(p2, e_p2)] = goal_state
        transitions[(0, e_s0_detour)] = q1
        transitions[(q1, e_q1)] = q2
        transitions[(q2, e_q2)] = q3
        transitions[(q3, e_q3)] = goal_state
        events_used[0] |= {e_s0_main, e_s0_detour}
        events_used[p1].add(e_p1)
        events_used[p2].add(e_p2)
        events_used[q1].add(e_q1)
        events_used[q2].add(e_q2)
        events_used[q3].add(e_q3)

        # D6 "non-private labels": C_A, C_B, G are three *distinct* size-2
        # subsets of ATOMIC_PROPS drawn uniformly without replacement from
        # the 15 possible pairs -- rng.sample already guarantees pairwise
        # distinctness and a uniform ordered triple; atom overlap between
        # them is explicitly allowed, only the three *sets* must differ.
        pair_a, pair_b, pair_g = rng.sample(_ATOMIC_PROP_PAIRS, 3)
        labels[p1] = pair_a
        labels[p2] = pair_b
        labels[goal_state] = pair_g
        certified = (pair_a, pair_b, pair_g)
        certified_atoms = pair_a | pair_b | pair_g

        # Leurre (step 2): one state other than p1/p2/goal -- "tiré
        # uniformément parmi tous les autres états de la racine (0 et les
        # états du détour q1, q2, q3 inclus, puits exclu)", so at strata 8-10
        # the states the gadget did not claim are candidates too, not only
        # {0, q1, q2, q3}. It gets a size-2 label distinct from the three
        # certified ones, uniform among the 12 remaining pairs.
        non_certified_states = tuple(s for s in range(n) if s not in (p1, p2, goal_state))
        decoy_state = rng.choice(non_certified_states)
        decoy_pool = [pair for pair in _ATOMIC_PROP_PAIRS if pair not in certified]
        decoy_label = rng.choice(decoy_pool)
        labels[decoy_state] = decoy_label

        # Step 3 (with step 5's bounded retry, step 4's certified condition):
        # every other gadget state besides the leurre draws a subset of size
        # 0-2 uniform among the 18 subsets that are none of C_A/C_B/G/leurre
        # -- guaranteeing each of those four conjunctions is carried by
        # exactly one state -- then condition (4) checks every atom of
        # C_A/C_B/G surfaces on at least one of these non-certified states
        # (leurre included). Re-draws step (3) alone, up to
        # _LABEL_REDRAW_BUDGET times, on failure; `label_retries` records how
        # many were needed (0 == held on the first draw).
        fillable_states = [s for s in non_certified_states if s != decoy_state]
        fill_pool = [subset for subset in _SUBSETS_SIZE_0_TO_2 if subset not in (*certified, decoy_label)]
        for label_retries in range(_LABEL_REDRAW_BUDGET + 1):
            for state in fillable_states:
                labels[state] = rng.choice(fill_pool)
            covered = frozenset().union(*(labels[s] for s in non_certified_states))
            if certified_atoms <= covered:
                break
        else:
            raise NonPrivateLabelsExhausted(_LABEL_REDRAW_BUDGET)

    # Step 1: reachable backbone for every state the gadget didn't claim --
    # reduces to the original full backbone when no gadget was built (n < 7).
    remaining_states = [s for s in range(n) if s not in reserved_order]
    rng.shuffle(remaining_states)
    extra_path = [0] + remaining_states
    for src, dst in itertools.pairwise(extra_path):
        event = rng.choice([e for e in EVENTS if e not in events_used[src]])
        transitions[(src, event)] = dst
        events_used[src].add(event)

    full_order = reserved_order + remaining_states
    position = {state: i for i, state in enumerate(full_order)}

    # Step 2: density-targeted extra edges.
    total_slots = n * len(EVENTS)
    target_density = _sample_from_bin(rng, bin_edges["transition_density"], lo=0.0, hi=1.0)
    target_count = max(len(transitions), min(total_slots, round(target_density * total_slots)))
    n_extra = target_count - len(transitions)

    target_self_loop_rate = _sample_from_bin(rng, bin_edges["self_loop_rate"], lo=0.0, hi=1.0)
    self_loop_budget = min(n_extra, round(target_self_loop_rate * target_count))
    cycle_bias = _CYCLE_BIAS_BY_TERTILE[rng.randrange(3)]

    available_slots = [(s, e) for s in range(n) for e in EVENTS if e not in events_used[s]]
    rng.shuffle(available_slots)
    for state, event in available_slots[:n_extra]:
        if self_loop_budget > 0:
            target = state
            self_loop_budget -= 1
        elif rng.random() < cycle_bias:
            # Step 3: back edge -- the only way a cycle appears over a
            # backbone that is otherwise a simple forward path.
            target = full_order[rng.randint(0, position[state])]
        else:
            target = rng.randrange(n)
        transitions[(state, event)] = target
        events_used[state].add(event)
    # Step 4 (remaining slots): every (state, event) pair not touched above
    # stays undefined -- deliberately, the FSM is partial by design.

    # Step 5: constructive proposition assignment for whatever the gadget
    # (step 0) didn't already label.
    if goal_state is not None:
        # Nothing to do: step 0 already labelled every state other than
        # p1/p2/goal -- the leurre and step (3)'s fill both range over all of
        # them, so strata 8-10's extra states take part in condition (4)'s
        # coverage check and in step (5)'s retry, as the rule says.
        pass
    else:
        reach_target = rng.choice(ATOMIC_PROPS)
        others = [p for p in ATOMIC_PROPS if p != reach_target]
        labels[0] = frozenset(rng.sample(others, rng.randint(0, min(2, len(others)))))
        non_initial = list(range(1, n))
        if non_initial:
            witness_state = non_initial[0]
            base = set(rng.sample(ATOMIC_PROPS, rng.randint(1, min(3, len(ATOMIC_PROPS)))))
            base.add(reach_target)
            labels[witness_state] = frozenset(base)
            for state in non_initial[1:]:
                labels[state] = frozenset(rng.sample(ATOMIC_PROPS, rng.randint(0, min(3, len(ATOMIC_PROPS)))))
            if len(non_initial) >= 2:
                # Guaranteed distinct from labels[witness_state]: a proper
                # subset of a nonempty universe is never equal to its own
                # complement.
                labels[non_initial[-1]] = frozenset(ATOMIC_PROPS) - labels[witness_state]

    fsm = FSM(n_states=n, transitions=transitions, initial=0, labels=labels)
    try:
        validate_fsm(fsm)
    except ValidationError:
        return None
    return Root(fsm=fsm, goal_state=goal_state, p1=p1, p2=p2, label_retries=label_retries)


def _sample_from_bin(rng: random.Random, edges: tuple[float, float], lo: float, hi: float) -> float:
    """Pick one of the three tertile bins `[lo, b1)`, `[b1, b2)`, `[b2, hi]`
    uniformly, then a uniform value within it."""
    b1, b2 = edges
    bin_idx = rng.randrange(3)
    if bin_idx == 0:
        return rng.uniform(lo, b1)
    if bin_idx == 1:
        return rng.uniform(b1, b2)
    return rng.uniform(b2, hi)


# ---------------------------------------------------------------------------
# 4. generate_roots -- the two hard rules, and everything else is bookkeeping.
# ---------------------------------------------------------------------------


def _forbidden_for(fsm: FSM, p: int) -> frozenset[int]:
    """`witness._never_forbidden_states(fsm, Never(fsm.labels[p]))`, as a
    `frozenset` -- every state whose label is a superset of `p`'s label, not
    just `{p}` itself. One-line wrapper only to fix the `Never(...)`
    construction and the `frozenset` cast at a single call site; the
    forbidden-set computation itself is `witness.py`'s, not reimplemented."""
    return frozenset(_never_forbidden_states(fsm, Never(fsm.labels.get(p, frozenset()))))


def _gadget_verified(candidate: Root) -> bool:
    """`True` iff `candidate` actually satisfies C6's strict cost inequality
    on its *fully constructed* transition table: `goal_state` reachable, and
    forbidding `labels[p1]` (respectively `labels[p2]`) via `Never` -- using
    the real forbidden-state set (`_forbidden_for`), not just `{p1}` -- still
    leaves it reachable, strictly farther away, for *both* `p1` and `p2`
    independently. `False` whenever the gadget was never attempted
    (`goal_state is None`, below `GADGET_MIN_STATES`) or whenever it was
    attempted but a later construction step (density/self-loop/cycle-closure
    edges, `sample_root` steps 2-4) happened to undercut it."""
    if candidate.goal_state is None:
        return False
    fsm = candidate.fsm
    d_normal = _bfs_distance(fsm.transitions, fsm.initial, candidate.goal_state)
    if d_normal is None:
        return False
    for p in (candidate.p1, candidate.p2):
        d_avoid = _bfs_distance(fsm.transitions, fsm.initial, candidate.goal_state, _forbidden_for(fsm, p))
        if d_avoid is None or d_avoid <= d_normal:
            return False
    return True


@dataclass(frozen=True)
class GenerationResult:
    roots: tuple[Root, ...]
    attempts: int
    acceptance_rate: float
    rejection_counts: dict[str, int]
    acceptance_rate_by_stratum: dict[int, float]
    gadget_rate_by_stratum: dict[int, float]
    mean_label_retries_by_stratum: dict[int, float]
    bin_counts: dict[str, tuple[int, int, int]]
    seed: int
    pilot_pool_hash: str


def generate_roots(
    seed: int,
    n_target: int,
    bin_edges: dict[str, tuple[float, float]],
    bin_shares: dict[str, tuple[float, float, float]],
    pilot_pool_hash: str = "",
) -> GenerationResult:
    """Accept `n_target` roots, balanced across `_STRATA` (`(7, 8, 9, 10)` by
    default, post decision D4 -- see its own comment) to within one root, and
    within the marginal per-feature-bin quota caps below. Beats
    `OLD_PIPELINE_ACCEPTANCE_REFERENCE` (0.236%) by
    construction, not by a heavier filter: `sample_root` only ever proposes
    reachable, in-bounds FSMs (see its docstring), so nearly every rejection
    here is a *targeting* miss (wrong stratum, quota already full), not a
    structural-validity failure.

    `bin_shares` is `pilot_bin_shares(pool, bin_edges)` for the same
    committed pilot pool `bin_edges` came from -- a separate argument, not
    folded into `bin_edges`, because `bin_edges` is pinned to
    `dict[str, tuple[float, float]]` (`pilot_bin_edges`'s own return type,
    two cut points) with no room to also carry three per-bin shares.

    `pilot_pool_hash` is accepted but not required: a caller that has the
    actual committed pool (typically via `pilot_pool_hash(pool)`, computed
    once alongside `pilot_bin_edges(pool)` and `pilot_bin_shares(pool, ...)`)
    passes it through here for the manifest; ad hoc `bin_edges`/`bin_shares`
    (as in most tests) can simply omit it.

    **Every root returned is already minimal by construction, not filtered
    into minimality.** `sample_root` builds exactly `target_size` raw states
    and step 5 of its construction (see its docstring) forces at least two
    distinct label sets among non-initial states, which is most of what
    makes Moore-minimisation unable to merge any of them. Measured on a real
    run: 350/350 accepted roots were already minimal
    (`minimal_state_count(root) == root.n_states` for every one) --
    `minimal_state_count` below is therefore a *verification* that
    construction did what it was supposed to, not a reduction step doing
    real work. `"wrong_stratum"` accordingly
    should be at most an occasional miss in normal operation (chance
    coincidence of label *and* transition behaviour between two states); a
    `"wrong_stratum"` rate that is not small is a real regression signal --
    it means step 5's distinguishability guarantee has stopped holding, not
    that this rejection reason is doing its normal job.

    **RULE DURE 1 -- no silent reassignment.** `sample_root` is asked for a
    specific stratum `s`. If the returned FSM's `minimal_state_count` is not
    exactly `s`, it is rejected here with reason `"wrong_stratum"` and
    *never* credited to whichever stratum it actually landed in. Reversing a
    hard-to-hit stratum's failures into an easy stratum's success count would
    silently drain the hard cells while inflating the easy ones -- the
    corpus's claimed per-stratum balance would then measure how permissive
    minimisation happened to be that day, not the sampler.

    **The certified-goal gadget is re-verified here, not trusted from
    construction.** A candidate whose `sample_root` gadget fields are `None`
    (impossible below `GADGET_MIN_STATES` states) is rejected with
    `"no_goal_gadget"` immediately. Otherwise two real BFS runs are made on
    the *fully constructed* transition table (`_bfs_distance`): the plain
    distance from `initial` to `goal_state`, and the distance avoiding every
    state `_never_forbidden_states` reports for `labels[p1]` (respectively
    `labels[p2]`). The candidate is accepted as gadget-bearing only if *both*
    avoided distances are finite *and* strictly greater than the plain
    distance -- exactly C6's strict cost inequality, `cost(goal only) <
    cost(goal + Never)`. This is a real filter, not a formality: steps 2-4 of
    `sample_root` add random extra edges over the whole FSM, including the
    gadget's own states, after the gadget is wired, and any one of them can
    accidentally create a shortcut that undercuts it -- `gadget_rate_by_stratum`
    reports how often that actually happens, per stratum, instead of assuming
    the construction is self-evidently correct.

    `GADGET_MIN_STATES` states are required at minimum (7, not a smaller
    number -- see its own comment for the corrected, BFS-verified reasoning),
    so strata below it can *never* carry the gadget: every candidate for
    those strata has `goal_state is None` and is rejected `"no_goal_gadget"`
    every time, giving `gadget_rate_by_stratum[s] == 0.0` for every `s <
    GADGET_MIN_STATES` by construction, not by bad luck. This was a real
    tension with PLAN.md's original "strata 4..10, balanced to within one
    root" -- surfaced here as a measured number (0.00% for strata 4-6 against
    43.6%-49.6% for 7-10), not resolved by this module -- and it is why
    decision D4 (`_STRATA`'s own comment) narrowed the corpus's declared
    domain to `GADGET_MIN_STATES..MAX_STATES` instead: this function still
    does not make that call for any future tension of the same shape, it
    only ever reports the number. (One such tension -- T2 witness-position
    spread -- was tried as a generation-time guard here and removed: see the
    module docstring's "Negative result" section for why it cannot be
    decided at this level.)

    **D6's non-private-labels condition (4) is its own rejection reason,
    never folded into `"invalid_construction"`.** `sample_root` raises
    `NonPrivateLabelsExhausted` when 50 re-draws of step (3) still leave some
    atom of `C_A`/`C_B`/`G` absent from every state outside `{p1, p2,
    goal_state}`; caught here and counted `"non_private_labels"`. Every
    gadget-eligible attempt's label-redraw count (`Root.label_retries`, or
    the exhausted exception's own count) is also folded into
    `mean_label_retries_by_stratum`, per requested stratum -- `sample_root`'s
    own docstring (step 0) has the full D6 construction.

    **RULE DURE 2 -- marginal quotas, never a cartesian product.** Each
    feature in `FEATURE_NAMES` has its own 3 bins and its own cap -- read off
    `bin_shares` (`BIN_TOLERANCE`'s docstring explains why a uniform "1/3
    each" cap is wrong for several of these features), checked independently
    per feature; a candidate is rejected (`"bin_full"`) the moment *any
    single* feature's bin is already at cap. A cartesian product over 7
    features x 3 bins would need up to `3**7` simultaneously-populated
    cells, almost all of which would stay empty for any realistic
    `n_target` -- making the quota infeasible by construction, not merely
    hard.

    **Hard abandon**: `HARD_ABANDON_CANDIDATES` (30 000, raised from 10 000 on
    2026-08-08 -- see the constant's own comment) candidates without
    satisfying every stratum's quota raises `RuntimeError` naming the exact
    `(feature, bin)` cells found saturated at that point, plus the stratum
    shortfall and full rejection counts -- an incomplete corpus is never
    returned silently, and the constant is never adjusted after seeing a run
    fail (R1) -- a caller that hits this reports the numbers, it does not
    raise `BIN_TOLERANCE` or `HARD_ABANDON_CANDIDATES` to make a specific run
    pass.

    **Stratum order is round-robin, not sequential.** Four of the seven
    marginal-quota features (`n_scc`, `max_scc_size`, `reachable_diameter`,
    `cyclomatic_rank`) scale with `target_size` itself, so a small stratum's
    candidates and a large stratum's candidates do not compete for a shared
    bin on equal terms -- finishing stratum 4 entirely before starting
    stratum 8 would let the small strata exhaust a bin the large strata also
    need, before the large strata get a single attempt. Cycling one attempt
    per not-yet-satisfied stratum at a time keeps every stratum drawing
    against the same bin state throughout, rather than one stratum
    monopolising it early. (Measured without this: bin caps deadlocked at
    9981/10000 rejections for a 14-root target; with it, 14/14 in 14
    attempts.)
    """
    rng = random.Random(seed)

    base, extra = divmod(n_target, len(_STRATA))
    quota_per_stratum = {s: base + (1 if i < extra else 0) for i, s in enumerate(_STRATA)}

    bin_cap: dict[str, tuple[int, int, int]] = {
        name: tuple(max(0, math.ceil(n_target * share * (1 + BIN_TOLERANCE))) for share in bin_shares[name])
        for name in FEATURE_NAMES
    }
    bin_counts_acc: dict[str, list[int]] = {name: [0, 0, 0] for name in FEATURE_NAMES}

    roots: list[Root] = []
    rejection_counts: dict[str, int] = {}
    attempts_by_stratum: dict[int, int] = {s: 0 for s in _STRATA}
    accepted_by_stratum: dict[int, int] = {s: 0 for s in _STRATA}
    got_by_stratum: dict[int, int] = {s: 0 for s in _STRATA}
    gadget_checked_by_stratum: dict[int, int] = {s: 0 for s in _STRATA}
    gadget_passed_by_stratum: dict[int, int] = {s: 0 for s in _STRATA}
    label_retries_by_stratum: dict[int, list[int]] = {s: [] for s in _STRATA}
    attempts = 0

    # The abandon budget scales with the target, because it is a *termination*
    # bound and nothing else: the acceptance region is fixed entirely by the
    # pilot-derived caps and the gadget check, so drawing more candidates can
    # never make an unacceptable root acceptable. A fixed 30 000 was sized for
    # n_target = 120 (measured: ~108 candidates per accepted root) and silently
    # became a *scale* limit rather than a runaway guard -- a 1 400-root build
    # aborted at 1 254/1 400 with the budget exhausted, which says nothing about
    # feasibility. `_CANDIDATES_PER_ROOT_BUDGET = 200` leaves roughly 2x margin
    # over the measured rate; the floor keeps small builds unaffected.
    budget = max(HARD_ABANDON_CANDIDATES, _CANDIDATES_PER_ROOT_BUDGET * n_target)

    remaining = [s for s in _STRATA if quota_per_stratum[s] > 0]
    pos = 0
    while remaining:
        if attempts >= budget:
            starved = [
                (name, idx, bin_counts_acc[name][idx], bin_cap[name][idx])
                for name in FEATURE_NAMES
                for idx in range(3)
                if bin_counts_acc[name][idx] >= bin_cap[name][idx]
            ]
            gadget_rate_so_far = {
                s: (
                    gadget_passed_by_stratum[s] / gadget_checked_by_stratum[s]
                    if gadget_checked_by_stratum[s]
                    else None
                )
                for s in _STRATA
            }
            raise RuntimeError(
                f"generate_roots: hit HARD_ABANDON_CANDIDATES={HARD_ABANDON_CANDIDATES} "
                f"without satisfying every stratum's quota; accepted={len(roots)}/{n_target}, "
                f"still short: {[(s, got_by_stratum[s], quota_per_stratum[s]) for s in remaining]}, "
                f"gadget_rate_so_far (None = not yet checked): {gadget_rate_so_far}, "
                f"starved (feature, bin, count, cap): {starved}, "
                f"rejection_counts={rejection_counts}"
            )
        s = remaining[pos % len(remaining)]
        attempts += 1
        attempts_by_stratum[s] += 1
        try:
            candidate = sample_root(rng, s, bin_edges)
        except NonPrivateLabelsExhausted as exc:
            rejection_counts["non_private_labels"] = rejection_counts.get("non_private_labels", 0) + 1
            label_retries_by_stratum[s].append(exc.retries)
        else:
            if candidate is None:
                rejection_counts["invalid_construction"] = rejection_counts.get("invalid_construction", 0) + 1
            else:
                if candidate.goal_state is not None:
                    label_retries_by_stratum[s].append(candidate.label_retries)
                if minimal_state_count(candidate.fsm) != s:
                    rejection_counts["wrong_stratum"] = rejection_counts.get("wrong_stratum", 0) + 1
                else:
                    gadget_checked_by_stratum[s] += 1
                    if not _gadget_verified(candidate):
                        rejection_counts["no_goal_gadget"] = rejection_counts.get("no_goal_gadget", 0) + 1
                    else:
                        gadget_passed_by_stratum[s] += 1
                        features = structural_features(candidate.fsm)
                        bin_idxs = {name: _bin_index(features[name], bin_edges[name]) for name in FEATURE_NAMES}
                        if any(bin_counts_acc[name][idx] >= bin_cap[name][idx] for name, idx in bin_idxs.items()):
                            rejection_counts["bin_full"] = rejection_counts.get("bin_full", 0) + 1
                        else:
                            for name, idx in bin_idxs.items():
                                bin_counts_acc[name][idx] += 1
                            roots.append(candidate)
                            got_by_stratum[s] += 1
                            accepted_by_stratum[s] += 1

        if got_by_stratum[s] >= quota_per_stratum[s]:
            remaining.pop(pos % len(remaining))  # satisfied -- drop out of rotation
        else:
            pos += 1

    acceptance_rate = len(roots) / attempts if attempts else 0.0
    acceptance_rate_by_stratum = {
        s: (accepted_by_stratum[s] / attempts_by_stratum[s] if attempts_by_stratum[s] else 0.0) for s in _STRATA
    }
    gadget_rate_by_stratum = {
        s: (gadget_passed_by_stratum[s] / gadget_checked_by_stratum[s] if gadget_checked_by_stratum[s] else 0.0)
        for s in _STRATA
    }
    mean_label_retries_by_stratum = {
        s: (statistics.mean(label_retries_by_stratum[s]) if label_retries_by_stratum[s] else 0.0) for s in _STRATA
    }
    bin_counts = {name: (counts[0], counts[1], counts[2]) for name, counts in bin_counts_acc.items()}

    return GenerationResult(
        roots=tuple(roots),
        attempts=attempts,
        acceptance_rate=acceptance_rate,
        rejection_counts=rejection_counts,
        acceptance_rate_by_stratum=acceptance_rate_by_stratum,
        gadget_rate_by_stratum=gadget_rate_by_stratum,
        mean_label_retries_by_stratum=mean_label_retries_by_stratum,
        bin_counts=bin_counts,
        seed=seed,
        pilot_pool_hash=pilot_pool_hash,
    )
