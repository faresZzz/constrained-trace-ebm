"""Three specs per FSM root, certified by exact search (PLAN.md Rock 2, revision 8).

**The problem this replaces.** In the old corpus, every spec had its own FSM. A
model could then solve the whole task by reading the dynamics alone, never
touching the property/goal encoding, and the claim "the spec matters" was
untestable -- nothing forced it to be read. Attaching three specs to the same
FSM root gives contrastive pairs at *identical* dynamics: whatever a model
gets right or wrong between them can only be attributed to reading the spec.

**The three roles -- provenance only, never a feature.** `RootSpecs.specs` is
keyed `"A"` / `"B"` / `"C"`, but that key is an audit label for *how the spec
was produced*, exactly like a random seed. It must never be encoded, passed to
a model, or otherwise leak past this module and the manifest that logs it.

- **A**: `Never(labels[p1])` -- `root.p1` is one of the two states
  `generator.sample_root`'s certified-goal gadget guarantees force a strictly
  longer route to the goal when forbidden -- plus a `RespondWithin`, plus
  `Reach(labels[goal_state], k)`.
- **B**: only the `Never` differs from A: `Never(labels[p2])`, the gadget's
  *other* independent detour-forcing state. `RespondWithin` (trigger,
  response, deadline) and `Reach` (target, deadline) are the *same objects*
  as A's, so they compare bit-identical (`==` on the frozen dataclasses) by
  construction, not by chance equality.
- **C**: changes the *temporal obligation* -- `RespondWithin`'s trigger,
  response, or deadline. C reuses A's `Never` (`labels[p1]`) and `Reach`
  target. The FSM -- the physical dynamics -- is identical across all three.

**Reuse, not reimplementation.** All the exact machinery -- witness
construction, the non-vacuity guards, the optimal-cost/repair searches -- is
`witness.py`/`search.py`'s, called here unchanged via `certify`, which this
module never modifies. This module's only job is (1) reading a `(Never,
RespondWithin, Reach)` triple off a `generator.Root` and (2) running the
exact certification pipeline over each horizon, per PROTOCOL.md's frozen
bounds.

**Read the gadget, don't search for it (revision 3).** Revision 2 searched
every FSM for a detour-forcing `Never` after the fact -- BFS over the
shortest-path DAG, widened to every reachable state when that came up empty
-- and, measured honestly on 40 `generator.sample_root` roots, found one
**zero times** (0/40): a state whose forbidding leaves a target *strictly
farther but still reachable*, not disconnected and not tied, is a narrow
structural feature that a backbone-plus-random-extra-edges FSM essentially
never has "for free". `generator.py` now builds that structure in
deliberately, as part of `sample_root` itself (`Root.goal_state`/`p1`/`p2`:
a length-3 main path `s0 -> p1 -> p2 -> t` with a length-4 detour `s0 -> q1 ->
q2 -> q3 -> t` reconvening only at `t`), and `generate_roots` re-verifies it
with the same two-BFS test revision 2 used, on the *fully constructed*
transition table, before a root is ever handed out. This module's only job
regarding the `Never`/goal is therefore to **read** `p1`/`p2`/`goal_state`
off the `Root` it is given -- the detour is already proven to exist upstream,
by construction and by re-verification, not something this module has to
find. `_respond_within_candidates` (unchanged from revision 2: a trigger
event actually present in the transition table, a response proposition
actually reachable from where it fires) is the one piece revision 3 keeps
searching for, since the gadget says nothing about `RespondWithin`.

`certify` still has the last word: every triple this module proposes is
still run through the exact tier/vacuity/C6/repair pipeline unchanged, and a
root is rejected (returning `None`, never raising) if nothing certifies. If
the gadget is what it claims to be, this should almost never happen -- a
`certify` rejection here means either the gadget's own BFS guarantee didn't
survive to this root (shouldn't happen past `generate_roots`, but this
module does not assume it) or the independently-constructed `RespondWithin`
collided with it (e.g. its own deadline not fitting the detour).

**Tried and reverted: picking `RespondWithin` by witness-quartile spread.**
`census.py`'s per-cohort caps (`PROTOCOL.md:238-239`, `MAX_QUARTILE_MASS =
0.50`) rejected almost every T2 cohort (14.8% pass) and many T3 cohorts
(48.1%) for `first_witness_quartile_mass_exceeded`: over half of a cohort's
32 drawn witnesses landing in one quartile of the horizon. A version of this
module scored every certifying `RespondWithin` candidate by the worst-case
max-quartile-mass of its *exact* T2/T3 feasible sets (`TierWitness.feasible`)
and kept the lowest-scoring one, on the reasoning that the concentration was
a property of *which spec* got built, not of the bare FSM (true: the
generator's own T2 feasible-set computation has no `RespondWithin` monitor to
consult, so it cannot see this at all). Measured on 14 roots, seed 555, 27
cohorts/tier: T2 went 3.7% -> 11.1%, T3 went 48.1% -> 40.7% (worse, despite
being part of the same score), roots with all 9 cohorts stayed 0/14, and
per-root cost rose ~18.5x (0.072s -> 1.337s mean, 8.4s peak) from evaluating
the full candidate pool every time instead of stopping at the first success.
Followed up (outside this module): the *exact feasible set*'s own
max-quartile-mass was already comfortably under the cap (0.267-0.286) for
the specs measured -- the concentration was not in the feasible set at all,
it was in `census.py`'s own *draw* from it (measured: 31/32 witnesses for
one cohort landed in the last quartile). The cause is `census.py`'s pairing
construction: a T2 negative is built by corrupting one event and requires
the *entire suffix* to stay legal from the forbidden state onward, which is
mechanically easier the later the corruption sits in the trace -- nothing
about which temporal constraint this module picks. No choice of
`RespondWithin` can fix a bias in how the *cohort* samples from an already-
well-spread feasible set, so this module reverted to the first candidate
that certifies (plus the joint A+B search below, which is a real fix and
stays). Recorded here so the same attempt is not repeated blind.

**Tried and reverted: k-ascending candidate order.** With `census.py`'s T2 fix
in place, T3 became the weak tier (29.6% of cohorts), almost entirely
(`11/15` measured) `synced_positions_exhausted_horizon_14`: a T3 witness
needs the `RespondWithin` deadline (`trigger index + k`) to land *inside* the
trace, so at `horizon=14` a large `k` forces the trigger into the first few
positions to leave room for the deadline at all, and `census.py`'s
synchronised-suffix requirement narrows that window further. `respond_candidates`
was stable-sorted by `k` ascending (after the existing shuffle) before the
first-that-certifies search, on the reasoning that a smaller `k` widens the
horizon-14 triggering window at negligible extra cost (no extra `certify`
calls, just a different order). Measured on 12 roots, seed 31415: it did
**not** fix T3 (60.0% -> 33.3% on the train split, flat at 46.7% on eval)
and it silently violated a separate, undeclared constraint (below) --
`RESPOND_K_MIN` did not exist yet, so sorting toward small `k` pushed the
realised distribution to `{1: 12, 2: 3}` (out of `1..10`'s structurally
valid range), i.e. nearly the entire corpus at `k <= 2`. Follow-up check
(`_respond_within_candidates` fixed to always fire from the single nearest
trigger-firing state) found the T3 failures shifted from
`synced_positions_exhausted_horizon_14` to `trigger_quartile_mass_exceeded`
(16/23) under the smaller `k`: shrinking `k` relieves the deadline-fit
pressure, but the trigger position was *already* structurally early because
of that single-nearest-state anchoring, independent of `k` -- so the sort
was fixing a symptom it happened to share a horizon with, not the cause.
Reverted; the real fixes for both defects are below.

**`RESPOND_K_MIN`/`RESPOND_K_MAX` and multi-source trigger sampling (kept).**
Auditing `_respond_within_candidates` after the above turned up two separate
defects, PROTOCOL.md:191: "RespondWithin deadlines 4..10 ... The lower
bounds prevent the long-dependency cohort from collapsing into purely
immediate obligations."

1. `k = reach_dist + 1` had no lower bound at all -- structurally valid
   (`validate.py` only enforces `1..K_MAX`) but a silent departure from the
   corpus's *declared* balancing domain `4..10`, and exactly what the
   k-ascending attempt above pushed on (`k=1`, "respond at the very next
   step", is the immediate-obligation collapse PROTOCOL.md:191 names).
   Fixed by `k = max(RESPOND_K_MIN, reach_dist + 1)`, dropped (never
   truncated) if it exceeds `RESPOND_K_MAX` -- widening a deadline can only
   ever make an obligation easier to satisfy, so raising a too-small
   `reach_dist + 1` up to the floor is always safe; a genuinely
   long-`reach_dist` candidate that would need more than `RESPOND_K_MAX` is
   dropped rather than clamped down, since that would misrepresent what the
   `RespondWithin` actually guarantees.
2. Every trigger was fired from only the single reachable state closest to
   `fsm.initial` -- so the trigger position was structurally early
   regardless of `k`, tripping `census.py`'s T3 trigger-quartile-mass cap
   (confirmed above: shrinking `k` alone did not fix T3, because this was
   the actual cause). Fixed by sampling a *distance-covering* set of
   trigger-firing states per event (`_distance_covering_sample`, capped at
   `_MAX_TRIGGER_STATES_PER_EVENT`) instead of only the nearest one --
   diversity in the trigger's source distance is what spreads its position
   across the trace, not a ranking pass over the resulting candidates.

Restoring `k >= 4` is expected to re-tighten horizon 14's triggering window
(the k-ascending attempt's diagnosis was correct about *that* mechanism, even
though sorting on it wasn't the fix) -- see the measurement this revision
reports for whether horizon 14 can still carry T3 under a protocol-compliant
`k`, or whether that is a structural incompatibility to raise to the user
alongside `GADGET_MIN_STATES`.

**Follow-up: the floor alone collapsed the corpus onto a single `k`.**
`k = max(RESPOND_K_MIN, reach_dist + 1)` fixed the domain violation, but
measured on 24 roots the realised deadline distribution was `{4: 48}`:
every single `RespondWithin` in the corpus, because `reach_dist` is almost
always 1 or 2 in practice, so the floor is what `k` landed on every time.
`PROTOCOL.md:191` asks for deadlines balanced *across* `4..10`, not merely
inside it, and a model that never sees any deadline but 4 could learn
"four steps" as a constant instead of reading the deadline out of the spec
-- the capability `RespondWithin` exists to test. `_respond_within_candidates`
now emits one candidate per feasible `k` in `[max(RESPOND_K_MIN, reach_dist
+ 1), RESPOND_K_MAX]` for every `(trigger, response, source)` combination,
instead of only the smallest -- still no separate random draw, the existing
fixed-seed shuffle plus first-that-certifies search in
`_build_specs_for_root_with_reason` is what picks among them, same as every
other candidate dimension here. Whether a wide realised `k` distribution and
an acceptable T3 rate can both hold at once is a real tension (a longer
deadline makes a Hamming-distance-1 T3 pair *harder* to construct: the one
changed event must flip "responds in time" into "misses the deadline", and
at `k = 10` none of the other nine steps may accidentally respond either)
-- see the measurement this revision reports for the actual `T3 x k` table.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from constrained_trace_ebm.fsm import EVENTS, FSM, K_MAX_V2, Spec
from constrained_trace_ebm.generator import Root
from constrained_trace_ebm.identity import fsm_hash
from constrained_trace_ebm.properties import Never, Reach, RespondWithin
from constrained_trace_ebm.search import min_hamming_repair, shortest_goal_plan
from constrained_trace_ebm.witness import (
    TierWitness,
    _all_idle_trace_satisfies_goal,
    _goal_satisfied_within_one_event,
    _tier_witness_records,
    tier_witnesses_full,
)

HORIZONS: tuple[int, ...] = (14, 22, 30)
B_EDIT: int = 3  # C4's head-registry repair-distance cap; certify() records every distance unconditionally -- filtering to <= B_EDIT is a downstream (C4 registry) concern, not a certification-time rejection, so a cell one edit past budget is still visible to whoever audits the root instead of silently vanishing here.

_GOAL_K_MARGIN = 2  # slack added on top of the exact (re-derived) detour distance when setting the goal's deadline: RespondWithin (constructed independently of the gadget) can add its own delay on top of the detour, and a deadline equal to the bare detour distance would leave no room for that -- certify's C6 step is still the exact arbiter either way.

# Thoroughness caps on the one remaining constructive search (RespondWithin):
# the candidate pool is already small (a handful to a few dozen -- bounded by
# actually-used events times actually-used propositions) and already valid
# by construction, so trying most of it is cheap. Measured on 40
# `generate_roots` roots at _MAX_RESPOND_TRIES_A=4: 15/40 roots rejected
# "certify_failed_for_a", and for several of those a working candidate
# existed in the pool (e.g. 6/30) but simply wasn't among the first 4 tried
# after shuffling -- a budget too small for the pool it was drawing from,
# not a sign the candidates were bad. Raised well past the typical pool size
# so "ran out of tries" stops being the common failure mode; this is still
# exhausting an already-valid, already-small set, not guessing blindly over
# EVENTS/ATOMIC_PROPS.
_MAX_RESPOND_TRIES_A = 20
_MAX_RESPOND_TRIES_C = 20

# PROTOCOL.md:191: "Across the corpus, proposition choices, trigger/response
# events, RespondWithin deadlines 4..10, Reach deadlines 2..10, and
# property-slot order are balanced subject to feasibility. The lower bounds
# prevent the long-dependency cohort from collapsing into purely immediate
# obligations." `_respond_within_candidates` used to compute
# `k = reach_dist + 1` with no floor at all -- measured realised
# distribution `{1: 2, 2: 8, 3: 1, 4: 4}` before an unrelated k-ascending
# change made it worse (`{1: 12, 2: 3}`), i.e. the corpus was already
# skewing almost entirely into k in {1, 2, 3}, exactly the "purely immediate
# obligations" collapse this bound exists to prevent. `RESPOND_K_MAX` is
# `K_MAX_V2` (the corpus v2 bound, 10) under a name that matches `RESPOND_K_MIN`'s
# citation, not a different bound.
RESPOND_K_MIN = 4
RESPOND_K_MAX = K_MAX_V2

# `_respond_within_candidates` used to fire every trigger from only the
# single reachable state closest to `fsm.initial` -- structurally anchoring
# the trigger position early regardless of k, which is what tripped
# `census.py`'s T3 trigger-quartile-mass cap. Sample at most this many
# trigger-firing states per event, spread across the *whole* reachable
# distance range (`_distance_covering_sample`), not just the nearest ones.
_MAX_TRIGGER_STATES_PER_EVENT = 5


@dataclass(frozen=True)
class CellCertification:
    """Everything `certify` established for one `(spec, horizon)` cell: the
    four tier witnesses, the C6 cost comparison that proves the spec's
    constraints impose a real planning cost (not merely an unexercised
    label), and the minimum-Hamming repair distance for each negative tier.
    """

    horizon: int
    tier_witnesses: dict[str, TierWitness]
    cost_goal_only: int
    cost_goal_and_constraints: int
    repair_distances: dict[str, int]  # "t1"/"t2"/"t3" -> minimum Hamming edit distance to an oracle-valid trace


@dataclass(frozen=True)
class RootSpecs:
    """Three specs (`"A"`/`"B"`/`"C"`, provenance only -- see module docstring)
    sharing one FSM root, each certified at every horizon in `HORIZONS`.
    """

    fsm: FSM
    fsm_hash: str
    specs: dict[str, Spec]
    certifications: dict[str, tuple[CellCertification, ...]]  # role -> one CellCertification per HORIZONS entry, same order


def certify(spec: Spec, horizon: int, rng: random.Random) -> CellCertification | None:
    """Exactly certify `spec` at `horizon`, or return `None` if any required
    property fails to hold exactly. Never retries with a different draw to
    turn a `None` into a pass. Unchanged since revision 1: this is still the
    exact verification `build_specs_for_root`'s proposals answer to, and it
    has the last word regardless of how a triple was proposed -- read off a
    gadget (revision 3) or searched for (revision 2).

    In order:

    1. All four tiers (`pos`/`t1`/`t2`/`t3`) must have an exact witness
       (`tier_witnesses_full`); if any tier is unconstructible, `None`.
    2. The goal must be non-vacuous, checked by three independent guards, plus
       a deadline-fit precondition they all implicitly assume:
       - the goal's own deadline `k` must fit inside `horizon` (otherwise
         `shortest_goal_plan`'s internal `min(k, horizon)` would silently
         search a truncated deadline and the guards below would be answering
         the wrong question);
       - the goal must not already be satisfied at the initial state (step 0)
         -- trivially true, proves nothing about planning;
       - the goal must not be satisfiable within a single event
         (`_goal_satisfied_within_one_event`);
       - the goal must not be satisfiable by an all-idle trace
         (`_all_idle_trace_satisfies_goal`) -- a plan that "arrives" by
         doing nothing is not a plan.
    3. C6's cost comparison must be **strictly** unequal: the cheapest
       constraint-respecting plan to the goal (`cost_goal_and_constraints`)
       must cost strictly more than the cheapest plan ignoring the
       constraints entirely (`cost_goal_only`). A non-strict (`<=`) reading
       would accept a spec whose shortest goal-only plan *already* happens to
       respect every constraint -- which proves the constraints cost nothing
       to satisfy here, the opposite of what C6 needs to demonstrate. Both
       costs come from `shortest_goal_plan`, an exact search, not an estimate.
    4. Each negative tier's witness (`t1`/`t2`/`t3`) gets its exact minimum
       Hamming repair distance via `min_hamming_repair` (an exact Dijkstra,
       PROTOCOL.md's C4 reference). Every distance is recorded, not only
       those within `B_EDIT` -- see `B_EDIT`'s module-level docstring.
    """
    full = tier_witnesses_full(spec, horizon, rng)
    if full is None:
        return None
    tier_witnesses = _tier_witness_records(spec, full)

    goal = spec.goal
    if goal.k > horizon:
        return None
    if goal.props <= spec.fsm.labels.get(spec.fsm.initial, frozenset()):
        return None
    if _goal_satisfied_within_one_event(spec):
        return None
    if _all_idle_trace_satisfies_goal(spec, horizon):
        return None

    goal_only_spec = Spec(fsm=spec.fsm, properties=(), goal=goal)
    goal_only_result = shortest_goal_plan(goal_only_spec, horizon)
    if goal_only_result is None:
        return None
    full_result = shortest_goal_plan(spec, horizon)
    if full_result is None:
        return None
    cost_goal_only, cost_goal_and_constraints = goal_only_result[1], full_result[1]
    if not (cost_goal_only < cost_goal_and_constraints):
        return None

    repair_distances: dict[str, int] = {}
    for tier in ("t1", "t2", "t3"):
        repaired = min_hamming_repair(spec, tier_witnesses[tier].events)
        if repaired is None:
            return None
        repair_distances[tier] = repaired[1]

    return CellCertification(
        horizon=horizon,
        tier_witnesses=tier_witnesses,
        cost_goal_only=cost_goal_only,
        cost_goal_and_constraints=cost_goal_and_constraints,
        repair_distances=repair_distances,
    )


# ---------------------------------------------------------------------------
# RespondWithin construction (unchanged from revision 2) plus a small BFS
# helper used to re-derive the gadget's detour distances (needed to size the
# goal's deadline -- the Root only carries states, not distances).
# ---------------------------------------------------------------------------


def _bfs_distances(fsm: FSM, start: int, forbidden: frozenset[int] = frozenset()) -> dict[int, int]:
    """Unconstrained (or `forbidden`-avoiding) shortest-path distances from
    `start` in event-steps, ignoring every spec property. If `start` itself
    is in `forbidden`, the result is empty."""
    if start in forbidden:
        return {}
    dist = {start: 0}
    queue: deque[int] = deque([start])
    while queue:
        state = queue.popleft()
        for event in EVENTS:
            target = fsm.transitions.get((state, event))
            if target is None or target in forbidden or target in dist:
                continue
            dist[target] = dist[state] + 1
            queue.append(target)
    return dist


def _never_forbidden_states(fsm: FSM, props: frozenset[str]) -> set[int]:
    """States whose label is a superset of `props` -- the set a `Never(props)`
    forbids. Same definition as `witness._never_forbidden_states` and
    `generator._never_forbidden_states`, restated here rather than imported
    since this module needs it before a `Never` is ever constructed and
    neither of those modules is meant to be a dependency of the other."""
    return {state for state, label in fsm.labels.items() if props <= label}


def _distance_covering_sample(states_by_distance: list[int], cap: int) -> list[int]:
    """At most `cap` entries of `states_by_distance` (already sorted
    ascending by distance from `fsm.initial`), evenly spread across the
    whole list rather than taken from the front -- always includes the
    first (nearest) and last (farthest) entry when `cap >= 2`, so the
    sample spans the full distance range instead of clustering near the
    minimum. Returns the input unchanged if it already fits within `cap`."""
    n = len(states_by_distance)
    if n <= cap:
        return states_by_distance
    if cap <= 1:
        return [states_by_distance[0]]
    idxs = sorted({round(i * (n - 1) / (cap - 1)) for i in range(cap)})
    return [states_by_distance[i] for i in idxs]


def _respond_within_candidates(fsm: FSM, dist: dict[int, int]) -> list[RespondWithin]:
    """Constructible `RespondWithin` candidates: a trigger event actually
    present in the transition table, fired from a *distance-covering
    sample* of the reachable states carrying it (`_distance_covering_sample`,
    capped at `_MAX_TRIGGER_STATES_PER_EVENT` -- not just the nearest one,
    which left the trigger position structurally early regardless of `k` and
    tripped `census.py`'s T3 trigger-quartile-mass cap), paired with a
    response proposition actually reachable from the state that firing leads
    to.

    **Every** feasible deadline is emitted, not one. A single `(trigger,
    response, source)` combo yields one candidate per `k` in
    `[max(RESPOND_K_MIN, reach_dist + 1), RESPOND_K_MAX]`, not just the
    smallest one -- measured with only the smallest deadline emitted, the
    realised corpus was `{4: 48}` (every single `RespondWithin`, 24 roots),
    because `reach_dist` is almost always 1 or 2 in practice, so `k` fell
    straight to the `RESPOND_K_MIN` floor every time. `PROTOCOL.md:191`
    balances deadlines *across* `4..10`, not just above 4, and a model that
    never sees a deadline other than 4 can learn "four steps" as a constant
    of the world instead of reading the deadline out of the spec -- exactly
    the capability `RespondWithin` exists to test. Widening a deadline can
    only ever make an obligation *more* satisfiable, never less, so every
    `k` in that range is honestly constructible; a candidate whose smallest
    feasible `k` already exceeds `RESPOND_K_MAX` is dropped entirely (its
    response genuinely cannot be reached inside the declared domain), never
    truncated down to fit. Which `k` a given root actually ends up with is
    then decided downstream, the same way every other candidate choice in
    this module is: the fixed-seed shuffle plus first-that-certifies search
    in `_build_specs_for_root_with_reason`, not a second random draw here.
    Real *violability* (a legal path where the deadline expires unanswered)
    is not guaranteed by this construction -- only `certify`'s T3
    tier-witness search proves that exactly."""
    used_events = sorted({event for (_state, event) in fsm.transitions})
    used_props = sorted({p for label in fsm.labels.values() for p in label})
    candidates: list[RespondWithin] = []
    for trigger in used_events:
        trigger_states = sorted({s for (s, e) in fsm.transitions if e == trigger and s in dist}, key=lambda s: dist[s])
        if not trigger_states:
            continue
        for source in _distance_covering_sample(trigger_states, _MAX_TRIGGER_STATES_PER_EVENT):
            post = fsm.transitions[(source, trigger)]
            post_dist = _bfs_distances(fsm, post)
            for response in used_props:
                reach_dist = min(
                    (post_dist[s] for s in post_dist if response in fsm.labels.get(s, frozenset())),
                    default=None,
                )
                if reach_dist is None:
                    continue
                k_floor = max(RESPOND_K_MIN, reach_dist + 1)
                if k_floor > RESPOND_K_MAX:
                    continue
                for k in range(k_floor, RESPOND_K_MAX + 1):
                    candidates.append(RespondWithin(trigger=trigger, response=response, k=k))
    return candidates


def _certify_all_horizons(spec: Spec, rng: random.Random) -> tuple[CellCertification, ...] | None:
    certifications: list[CellCertification] = []
    for horizon in HORIZONS:
        cert = certify(spec, horizon, rng)
        if cert is None:
            return None
        certifications.append(cert)
    return tuple(certifications)


def _build_specs_for_root_with_reason(root: Root, rng: random.Random) -> tuple[RootSpecs | None, str | None]:
    """The real implementation behind `build_specs_for_root`, additionally
    returning a **named rejection reason** on `None` -- so a corpus-building
    driver can report *why* roots were rejected, not just how many.
    `build_specs_for_root` discards the reason to keep a simple signature;
    this function exists so a driver script (or a test) can still see it.

    Named reasons:

    - `"no_goal_gadget"`: `root` carries no gadget at all (`goal_state`/`p1`/
      `p2` are `None` -- below `generator.GADGET_MIN_STATES`, or a root that
      bypassed `generate_roots`'s own re-verification). Every root
      `generate_roots` actually returns has a gadget; this only fires for a
      `Root` handed in some other way.
    - `"gadget_not_verified"`: defensive -- re-deriving the gadget's own
      detour distances here finds it does not actually hold (disconnected,
      or not strictly longer) even though `root` claims one. Should not
      happen for a `generate_roots`-sourced root (it re-verifies with the
      same BFS test before ever returning one), but this module does not
      assume that invariant silently; it names the case if it's ever wrong.
    - `"no_trigger_event"`: no constructible `RespondWithin` at all.
    - `"certify_failed_for_a"`: no candidate certified even for A alone
      (`Never(p1)`); `"certify_failed_for_b"`: at least one candidate
      certified for A, but reusing that same, bit-identical `RespondWithin`
      for B (`Never(p2)`) never also certified across every candidate tried
      -- the joint search below requires both before committing to either,
      so this is never "A found something and didn't bother checking B".
    - `"no_respond_for_c"` / `"certify_failed_for_c"`: no second, distinct
      `RespondWithin` candidate existed at all, respectively existed but
      none certified.
    """
    if root.goal_state is None or root.p1 is None or root.p2 is None:
        return None, "no_goal_gadget"

    fsm = root.fsm
    dist = _bfs_distances(fsm, fsm.initial)
    never_a_props = fsm.labels.get(root.p1, frozenset())
    never_b_props = fsm.labels.get(root.p2, frozenset())
    forbidden_a = frozenset(_never_forbidden_states(fsm, never_a_props))
    forbidden_b = frozenset(_never_forbidden_states(fsm, never_b_props))
    detour_a = _bfs_distances(fsm, fsm.initial, forbidden_a)
    detour_b = _bfs_distances(fsm, fsm.initial, forbidden_b)

    unconstrained_dist = dist.get(root.goal_state)
    detour_dist_a = detour_a.get(root.goal_state)
    detour_dist_b = detour_b.get(root.goal_state)
    if (
        not never_a_props
        or not never_b_props
        or unconstrained_dist is None
        or detour_dist_a is None
        or detour_dist_b is None
        or detour_dist_a <= unconstrained_dist
        or detour_dist_b <= unconstrained_dist
    ):
        return None, "gadget_not_verified"

    goal_k = min(max(detour_dist_a, detour_dist_b) + _GOAL_K_MARGIN, K_MAX_V2)
    goal = Reach(props=fsm.labels[root.goal_state], k=goal_k)

    respond_candidates = _respond_within_candidates(fsm, dist)
    rng.shuffle(respond_candidates)
    if not respond_candidates:
        return None, "no_trigger_event"

    # B must reuse A's RespondWithin bit-identically, so a candidate is only
    # useful here if it certifies for *both* Never(p1) and Never(p2) at once
    # -- checking A alone and hoping B also happens to work with whatever A
    # picked first is exactly the bug this joint search avoids (measured:
    # several roots had a dozen candidates that worked for A alone and a
    # different dozen that worked for B alone, with the first-found-for-A
    # candidate simply not in B's set). First candidate that clears both
    # wins -- both the witness-quartile-spread ranking and the k-ascending
    # ordering that were once tried here are gone (see the module
    # docstring's "Tried and reverted" notes): neither fixed the tier they
    # targeted, and the k-ascending one violated PROTOCOL.md:191's declared
    # deadline domain on top of that. Plain random order, fixed seed.
    found = None
    any_a_certified = False
    for respond_a in respond_candidates[:_MAX_RESPOND_TRIES_A]:
        spec_a = Spec(fsm=fsm, properties=(Never(never_a_props), respond_a), goal=goal)
        certs_a = _certify_all_horizons(spec_a, rng)
        if certs_a is None:
            continue
        any_a_certified = True
        spec_b = Spec(fsm=fsm, properties=(Never(never_b_props), respond_a), goal=goal)
        certs_b = _certify_all_horizons(spec_b, rng)
        if certs_b is not None:
            found = (respond_a, spec_a, certs_a, spec_b, certs_b)
            break
    if found is None:
        return None, "certify_failed_for_a" if not any_a_certified else "certify_failed_for_b"
    respond_a, spec_a, certs_a, spec_b, certs_b = found

    remaining_responds = [r for r in respond_candidates if r != respond_a]
    found_c = None
    for respond_c in remaining_responds[:_MAX_RESPOND_TRIES_C]:
        spec_c = Spec(fsm=fsm, properties=(Never(never_a_props), respond_c), goal=goal)
        certs_c = _certify_all_horizons(spec_c, rng)
        if certs_c is not None:
            found_c = (spec_c, certs_c)
            break
    if found_c is None:
        return None, "certify_failed_for_c" if remaining_responds else "no_respond_for_c"
    spec_c, certs_c = found_c

    return (
        RootSpecs(
            fsm=fsm,
            fsm_hash=fsm_hash(fsm),
            specs={"A": spec_a, "B": spec_b, "C": spec_c},
            certifications={"A": certs_a, "B": certs_b, "C": certs_c},
        ),
        None,
    )


def build_specs_for_root(root: Root, rng: random.Random) -> RootSpecs | None:
    """Build the three role-A/B/C specs over `root` (see module docstring),
    each certified at every horizon in `HORIZONS`, or `None` -- never an
    exception -- if `root` does not support all three. A `None` here is a
    **local, counted** rejection, not a hidden one: use
    `_build_specs_for_root_with_reason` (same construction, same result) to
    see *why*, for a corpus-building driver or a test that needs the reason.
    """
    return _build_specs_for_root_with_reason(root, rng)[0]
