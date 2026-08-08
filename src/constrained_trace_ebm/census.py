"""Semantic trace census: redundancy caps over a `(fsm_hash, spec_id, tier)`
cohort, and the deterministic 32/16-pair, three-horizon extraction that fills
one (PLAN.md Rock 2, PROTOCOL.md §1.1/§1.7).

**The problem this solves.** A corpus can satisfy every quota it declares and
still teach almost nothing: 32 positive/negative pairs that are 32 near-copies
of the same behaviour (same trigger position, same detour, same monitor
trajectory) are one lesson repeated 32 times, not 32 lessons. `identity.fsm_hash`
and an exact event-sequence hash both prove *equality* -- neither says whether
two literally-different traces are *behaviourally* redundant. This module adds
that missing layer: `semantic_signature` gives every trace a deterministic,
hashable fingerprint of its behaviour, and `audit_cohort`/`build_cohort` turn
that fingerprint into enforced redundancy caps over one cohort.

**Why this needs to be renaming-invariant, and how.** Two FSMs related by a
consistent state relabelling (rename every state, permute `transitions` and
`labels` accordingly) are the *same* automaton wearing different integer
labels. A signature built from raw `derive_states` output, or from
`monitors.compile_monitor`'s raw internal monitor-state integers, would *not*
be invariant under such a relabelling in general: `compile_monitor`'s `intern`
assigns integer ids in first-discovery order during a closure that iterates
`range(fsm.n_states)`, and that discovery order depends on the specific
numbering in force, not only on the automaton's structure. Two provably
identical behaviours could therefore be reported as "different" purely because
of which arbitrary integers happened to name the states -- silently defeating
every cap below.

The fix used throughout this module is **first-occurrence canonicalisation**:
replace every raw id in a sequence with the rank (0, 1, 2, ...) at which that
id *first appears in this specific sequence*. This is a standard technique for
comparing sequences over an unlabelled alphabet up to any bijective renaming
of the alphabet, and the invariance is exact, not approximate: if sequence `B`
equals sequence `A` with every value replaced by `pi(value)` for some fixed
bijection `pi` (exactly what a state renaming does to `derive_states`'s output,
and -- because `monitors.compile_monitor`'s *transition function* depends only
on `(event, next_labels)`, never on the raw state id, so the *semantic*
trajectory of monitor states is itself renaming-invariant even though its raw
integer encoding is not -- also to the monitor-state sequence), then
canonicalising `A` and canonicalising `B` produce the identical tuple: a
bijection can never change which positions of a sequence hold equal values,
only what those values are called. This needs no graph-isomorphism search
(unlike `identity.fsm_canonical_form`'s BLISS pass) and no minimisation
(unlike `descriptors.wl_histogram`, which needs `identity.minimal_fsm` for a
different reason -- comparing graphs of possibly-different size): a trace
visits a bounded number of distinct states/monitor-states regardless of how
big the FSM is, and this module only ever needs *one trace's own* canonical
form, never a cross-FSM identity.

**The role/spec-index distinction (provenance discipline, see `specs.py`).**
`build_cohort` takes `spec_index` (an int, `0`/`1`/`2`), not `role`
(`"A"`/`"B"`/`"C"`) -- it derives `Pair.role` from it via `_ROLE_ORDER`
(`specs.RootSpecs.specs`/`.certifications` are keyed exactly this way). Folding
the mapping in here, rather than asking every caller to also pass `role`,
keeps the one place that must never leak `role` past provenance (this module
and the manifest that logs it, per `specs.py`'s own module docstring) also the
one place that produces it -- there is no second code path a leak could sneak
through.

**A deliberate, documented deviation from the informal API sketch this module
was commissioned against.** `Pair` intentionally carries no `Spec` (it is a
provenance record, replayable through `oracle.check` -- PROTOCOL.md's own
"recomputed, never read from a stored field" discipline, exercised end-to-end
by `tests/test_census.py::test_paired_contract_is_recomputed_not_stored`). But
`semantic_signature` needs a `Spec` to call `oracle.check`/`monitors.compile_monitor`,
so a version of `audit_cohort` taking only `pairs` could not recompute the two
signature-dependent caps at all. Rather than silently skip those caps or smuggle
a `Spec` into `Pair` (which would also mean smuggling it inside a value that,
per the docstring above, is supposed to be spec-free), `audit_cohort` here takes
`(pairs, spec)`: the caller (`build_cohort`, or a test) always has `spec` in
scope anyway, since building the cohort required it.

**Three corrections made after measuring real cohorts (all directed by
review, none a relaxed cap -- PROTOCOL.md's declared caps are unchanged).**

*Correction 1: the trigger-quartile cap applies to T3 only.* PROTOCOL.md's own
text (`PROTOCOL.md:238-239`) reads: "no horizon-position quartile may contain
more than 50% of triggers or first witnesses **when that field is
applicable**." The `RespondWithin` trigger is the *witnessed* field only for
T3 -- it is what the trace is shown failing to answer in time. For T1 (an
undefined transition) and T2 (entering a `Never`-forbidden state), a
`RespondWithin` is still part of the spec (every census spec carries one,
`specs.py`'s module docstring), so `trigger_index` is still computable, but it
is *incidental* to what that trace demonstrates -- not the applicable field.
Measured directly on 8 real certified roots (24 role-specs, 3 tiers, 2 splits
= 144 cohorts): applying the trigger-quartile cap to every tier rejected T1/T2
cohorts almost uniformly (`trigger_quartile_mass_exceeded` was the single
largest failure reason, 44/121), because many of this project's FSM families
route every legal trace through the `RespondWithin` trigger immediately after
the initial state (it is often the *only* way to leave `idle`) -- a
structural property of the FSM, not evidence that these T1/T2 cohorts are
redundant. `audit_cohort` now only feeds `trigger_bin` into that cap's
denominator for `pair.tier == "t3"`; `semantic_signature` still always
computes `trigger_index`/`trigger_bin` when a `RespondWithin` exists (it
remains part of the signature's identity, so it still contributes to the
distinct-signature and combined-signature caps at every tier) -- only the
*quartile-mass cap's* applicability is tier-gated. `first_witness_bin` is
unchanged: it is `None` (self-excluding, `_quartile_bin`) for a valid
`"pos"`-tier trace and populated for every negative tier, which already *is*
"when applicable" without needing a tier check.

**Honest caveat, found by decomposing the two corrections' effect
separately** (same 144 cohorts, four runs -- neither / gate-only / invert-only
/ both -- reproduced identically across two independent processes): gating
the trigger cap *alone*, without inverting T1, moved the pass rate **not at
all** (18/144 both times). The fail-reason histogram shows why: on the same
cohorts where `trigger_quartile_mass_exceeded` stopped firing,
`first_witness_quartile_mass_exceeded` rose by almost the same count (20 ->
54) -- the underlying witness-position skew this cohort's FSM has is a single
root cause with two correlated symptoms, and silencing one cap's view of it
does not fix the cohort. Inverting T1 alone raised the pass rate to 32/144
(22.2%); combined with the trigger-gate fix, 69/144 (47.9%) -- so nearly all
of the *measured* improvement traces back to Correction 2, and Correction 1's
justification is about matching PROTOCOL.md's literal text (a correctness
argument), not a pass-rate win on its own.

*Correction 2: T1 pairs are built positive-first.* The original T1 pairing
(negative-first: `tier_witnesses_full`'s `"t1"` witness, then `traces.repair_twin`
to find its twin) measured a ~2-3% success rate and dominated
`insufficient_distinct_witnesses_horizon_*` rejections. The cause is upstream
of `repair_twin`: a T1 witness's construction (`witness._t1_witness_and_feasible`)
appends an *arbitrary* random suffix after the illegal event -- correct for
*that* witness's own verdict (the trace is already in the absorbing sink, so
no suffix content changes it, `witness.py`'s own comment: "irrelevant: sink is
absorbing") but that same suffix is essentially never *also* a legal
continuation from the state a one-edit repair would land in, so `d_opt` for a
typical T1 witness is well above 1 and `repair_twin`'s exact-distance-1
pre-filter correctly, and usually, fails.

The fix inverts construction order: start from a legal (`"pos"`) trace and
call `traces.corrupt_t1` on it directly (public, no leading underscore --
already exactly "replace one event with one undefined at that state, keep
every other event untouched", per its own docstring). This makes distance
exactly 1 *by construction* (only position `t` differs) and the positive twin
*is* the trace corruption started from -- `repair_twin` is not called for T1
at all, so it has nothing left to fail at. `corrupt_t1` picks its corrupted
position `t` by shuffling this trace's own step indices and returning the
first one whose state has an undefined event -- mathematically a uniform draw
over *this trace's own* corruptible positions, which is always a subset of
(hence `t` is always a member of) the true horizon-wide exact feasible set
`witness._t1_witness_and_feasible` computes (`layers[t]` there ranges over
every state reachable by *any* legal walk at step `t`, and this trace's own
`states[t]` is necessarily one of them) -- `tests/test_census.py` asserts
that membership directly, recomputing the horizon-wide feasible set independently.
What this does *not* claim: a proven-uniform draw over that full horizon-wide
set *independent of which positive got drawn first* -- achieving that would
need reconstructing a guaranteed-non-stuck legal suffix from an arbitrary
interior state (`witness._can_walk_table`/`_legal_walk_via_can_walk`'s job),
which stays inside `witness.py`, untouched, per this change's own scope.
`# ponytail: trace-conditional uniform position, not horizon-wide-uniform --
upgrade to a state-first reconstruction (reusing witness.py's non-stuck-walk
tables) if a future audit needs the stronger guarantee.`

A first attempt at T2 (one-edit corruption of an otherwise-arbitrary positive,
mirroring T1) was tried and measured, not shipped: candidate positions where
*some* single-event substitution enters a `Never`-forbidden state, versus how
many of those also kept the trace's *original, untouched* suffix fully legal
-- **24.8% overall** (2,339 of 9,431 candidate positions on 8 real roots), but
not uniformly (per (root, role) from *0%* to *89.6%*, correlating strongly
with `generator.structural_features`: `cyclomatic_rank` **r=0.895**,
`transition_density` **r=0.865**). The reason is structural, not incidental: a
one-edit T2 corruption necessarily lands in a state the trace "wasn't going
to visit", and requires the *original* suffix -- built for a different
continuation entirely -- to happen to still be legal from there. Measured
directly with `audit_cohort` on 15 real 32-pair T2 cohorts built this way: a
median **aggregated quartile mass of 0.781** against the 0.50 cap (12/15
cohorts over it), **31 of 32 witnesses landing in the trace's last quartile**
against an exact feasible set independently confirmed flat (max quartile
share 0.267-0.286 across the three horizons) -- so the skew is entirely an
artifact of *pairing*, not of where T2 violations can occur. Later, easier
positions leave a shorter suffix to keep accidentally legal, so a random
draw's Hamming-1 twin survives far more often there: the mirror image of the
*old*, pre-`witness.py`-rewrite T2 generator's opposite bug (85% mass at
positions 0-1, `witness.py`'s own module docstring).

*Correction 3: T2 and T3 are built position-first, over a synchronized
product.* Rather than picking a corruption and hoping a legal twin exists,
`_t2_synced_context`/`_t3_synced_context` draw the violation position `i`
*first*, uniformly from the unchanged exact feasible set
(`witness._t2_witness_and_feasible`/`_t3_witness_and_feasible`), then search
for a positive/negative pair *compatible with exactly that position*: a
shared prefix (`witness._safe_layers_with_monitor`/`_reconstruct_backward_with_monitor`,
reused unchanged) reaching a state with both a `Never`-violating event and a
safe one, then a **synchronized suffix** -- one shared event sequence that
simultaneously keeps the positive fully valid *and* keeps the negative's
transitions defined (T2) or its target/others monitors correctly split (T3)
-- found via `_synced_can_walk_table`/`_legal_walk_via_synced_can_walk`, a
DP table over the `(positive_state, negative_state, positive_monitor_state)`
product this codebase did not previously need (bounded: `n_states <= 10`,
`monitor states` far below `M_MAX=128` for a two-property spec, so a few
thousand triples per horizon -- cheap, confirmed under 10ms per `(spec,
horizon)` table in practice). T3 needed one refinement T2's simpler
forbidden-state check did not: a combined monitor's `REJECT` collapses every
dead property into one integer (`monitors.py`'s own docstring), so telling
"the `RespondWithin` deadline fired" apart from "`Never` also fired here"
needs `witness._t3_witness_and_feasible`'s own `target_monitor`/`others`
split, replayed over the reconstructed prefix -- and T2 turned out to need
exactly the same refinement (caught by a failing assertion during
development: `fsm.handshake`'s properties are ordered `RespondWithin` before
`Never`, unlike `specs.py`'s census specs, so a coincident deadline-miss at
the same step could win `oracle.check`'s tie-break and report `"respond:"`
where a clean `"never:"` was intended -- both `_t2_pair_at_position` and
`_t3_pair_at_position` now require the *other* properties' monitor to also
stay alive at the corrupted step). A position that admits no synchronized
pair is permanently dropped from the pool (`ctx["amputated"]`), never
retried -- infeasibility at a fixed position does not depend on `rng`.

**T3 was verified to share the bias before being changed, not assumed to.**
Built 6 real roots' worth of T3 cohorts with the (then-)unmodified
negative-first construction and compared the *exact* feasible set's quartile
spread (17.6/25.6/30.9/25.8%, flat) against the quartile spread of witnesses
that actually survived `repair_twin` pairing: 6.5/14.9/24.6/**53.9%** -- over
the 0.50 cap, the same mechanism as T2 though milder. T3 was then given the
same synchronized fix.

**Measured effect, 8 real roots (train pass rates unless noted):** T2
12.5% -> **58.3%** (train), 4.2% -> **58.3%** (eval); T3's aggregate quartile
mass dropped from 0.539 to a max of **0.329-0.336** across splits (the skew
this correction targets is gone), though T3's own train/eval pass rate held
at 45.8%/41.7% -- a different cap (not quartile mass) is now T3's binding
constraint, not investigated further here. Exact feasible positions amputated
by the synchronized-suffix requirement: **17.1%** (T2 train), **16.3%** (T2
eval), **10.1%** (T3 train), **9.7%** (T3 eval) -- real but a minority, not
the dominant effect. Whole-root constructibility (all 9 = 3 specs x 3 tiers
train cohorts passing): **1/8 roots**, up from **0/8** before this
correction -- the corpus is not yet reliably constructible at PROTOCOL.md
§1.1's exact 120/60-root scale, but for the first time not *structurally*
zero either. Overhead: cohort-build time dropped, not rose (T2/T3 no longer
retry a `repair_twin` search that mostly failed) -- roughly 0.09-0.16s/cohort
measured here, versus ~1.1-1.2s/cohort for the pre-correction "both" state
measured earlier on this same class of root.

**D6: T3 excludes horizon 14 entirely -- a declared, temporary divergence
from PROTOCOL.md §1.1, not yet reconciled with it.** After the corrections
above shipped, `specs.py` was independently fixed to keep `RespondWithin`
deadlines inside PROTOCOL.md's own declared bound: `PROTOCOL.md:191` reads
"`RespondWithin` deadlines 4..10 ... are balanced subject to feasibility. The
lower bounds prevent the long-dependency cohort from collapsing into purely
immediate obligations" -- the generator had been producing `k` of 1-3,
immediate obligations exactly outside that bound. With `k >= 4` a trigger
cannot fall in horizon 14's last quarter (steps 11-13): there would be no
room left in the trace for the deadline -- `trigger_index + k > 13` for every
`trigger_index` in that range whenever `k >= 4` (the tightest case,
`trigger_index = 10`, needs `10 + 4 = 14`, already past the last in-trace
step, 13). That quarter is therefore **structurally empty** for T3 at horizon
14, not merely under-represented: `trigger_bin`/`first_witness_bin` can only
ever land in 3 of 4 quartiles there, which is exactly what turns
`MAX_QUARTILE_MASS` from "a real diversity requirement" into "unclearable by
construction" for that one horizon.

**The decision (user, not this module): horizon 14 is dropped from T3's
cohorts, and only T3's.** The two alternatives were considered and rejected
by the user, not by this module: lowering `RespondWithin`'s minimum deadline
would directly contradict PROTOCOL.md:191's own written justification, and
accepting T3 at its degraded rate would leave the long-dependency tier
durably under-represented. `HORIZONS_T3 = (22, 30)` and
`HORIZON_ALLOCATION_T3_{TRAIN,EVAL} = (16, 16)` / `(8, 8)` (module constants
above) implement exactly that: same 32/16 totals as T1/T2, spread over 2
horizons instead of 3, evenly -- so there is no minority cell left to rotate
(`horizon_allocation`'s own docstring says so explicitly, rather than leaving
a reader to wonder where T1/T2's rotation went for T3). **This is a
declared, visible divergence from the frozen protocol, not a silent one**:
PROTOCOL.md §1.1 still says `120 x 3 x 3 x 32` over 3 horizons for every
tier, and reconciling that text with T3's 2-horizon reality is unfinished
work this module surfaces rather than resolves -- due before the
`pre-registration` tag, per this repository's own gating discipline
(`CLAUDE.md`'s "porte gardée").

**D6's own measured effect, and a second problem it does not fix (12 real
roots, seed `31415`, 7/12 producing a full `RootSpecs`; train pass rates
unless noted).** T1 85.7% / T2 71.4% / T3 9.5%; eval T1 90.5% / T2 66.7% / T3
9.5%. T3 with D6 (9.5%) roughly doubles T3 without it on the same roots and
the same (already-fixed) `specs.py` (4.8%) -- D6 helps, measurably, in the
direction intended. It does not fix T3 on its own: **T3's synchronized-suffix
amputation rate is now 54.1%** (666 of 1,230 exact feasible positions),
against 9.7-10.1% measured before `specs.py`'s deadline fix -- a
five-times increase, and now T3's dominant failure mode
(`trigger_quartile_mass_exceeded` and `synced_positions_exhausted_horizon_22`
together account for 36 of 38 T3 failures in this sample). The mechanism is
the same shape as T2's regression below, at larger scale: a wider `k`
(4-10, was ad hoc 1-3) means more of a trace sits inside a *pending*
`RespondWithin` obligation, and this module's own suffix search
(`_synced_can_walk_table`) requires the *entire* shared suffix to keep that
obligation resolvable -- a longer pending window leaves fewer synchronized
continuations, independent of which horizons are offered. **Whole-root
constructibility, `>=7/9` train cohorts (the operational bar, per this
review's own D5): 0/7** on this sample -- T3's collapse, not D6, is now the
binding constraint on whether a root counts at all. Time per cohort dropped
further, not regressed: ~0.045-0.067s/cohort across all three tiers (`k`
does not make the *construction itself* slower, only less often successful).

**T2's own regression, measured, mechanism identified, not fixed here (out
of this correction's scope -- reported for whoever assembles next).** T2
train dropped from ~80% (an earlier, smaller sample, pre-`specs.py`-fix) to
71.4% here; its dominant failure reason is
`synced_positions_exhausted_horizon_14` (10 of 13 T2 failures, both splits
pooled), concentrated at horizon 14 specifically -- never at 22 or 30, the
same horizon-14-specific signature D6 was built around, just below the
severity that forced a horizon exclusion for T2 too. T2's own amputation
rate stayed modest in aggregate (7.5%, 157/2,090), consistent with the
failures clustering at one horizon rather than spreading evenly: a wider `k`
tightens the *same* pending-obligation-vs-suffix-length tradeoff T3 hits, but
T2's own corruption (entering a `Never`-forbidden state) does not itself
depend on `RespondWithin` state the way T3's does -- only the *other-properties-alive*
check (`others_monitor`, "Correction 3" above) does, so T2 feels a smaller
share of the same mechanism. Not fixed here: excluding horizon 14 for T2 too
would be a second protocol divergence on top of D6, and that decision
belongs to the user, not this module.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

from constrained_trace_ebm.fsm import EVENTS, SINK, FSM, Spec, Trace, derive_states
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.monitors import REJECT, ProductMonitor, compile_monitor
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, RespondWithin
from constrained_trace_ebm.specs import HORIZONS
from constrained_trace_ebm.traces import corrupt_t1
from constrained_trace_ebm.witness import (
    _reconstruct_backward_with_monitor,
    _safe_layers_with_monitor,
    _t1_witness_and_feasible,
    _t2_witness_and_feasible,
    _t3_witness_and_feasible,
    tier_witnesses_full,
)

# PROTOCOL.md §1.1: the 32 training / 16 evaluation pairs of one cohort, spread
# across HORIZONS = (14, 22, 30) in this order, summing to 32/16 exactly. The
# location of the minority cell (train) / majority cell (eval) rotates per
# cohort -- see `horizon_allocation` -- so "horizon 30" never correlates with
# "fewer examples" across the corpus. T1/T2 only -- see D6 below for T3.
HORIZON_ALLOCATION_TRAIN: tuple[int, ...] = (11, 11, 10)
HORIZON_ALLOCATION_EVAL: tuple[int, ...] = (6, 5, 5)

# D6 (module docstring): T3 excludes horizon 14 entirely -- its own horizon
# set and allocation, both even (no minority cell, so nothing to rotate).
HORIZONS_T3: tuple[int, ...] = (22, 30)
HORIZON_ALLOCATION_T3_TRAIN: tuple[int, ...] = (16, 16)
HORIZON_ALLOCATION_T3_EVAL: tuple[int, ...] = (8, 8)

# PROTOCOL.md §1.7: the redundancy caps, aggregated over one cohort's three
# horizons.
MIN_DISTINCT_SIGNATURE_RATIO = 0.75
MAX_PAIRS_PER_SIGNATURE = 2
MAX_QUARTILE_MASS = 0.50

# `specs.RootSpecs.specs`/`.certifications` key order -- see module docstring's
# note on the role/spec_index distinction.
_ROLE_ORDER: tuple[str, ...] = ("A", "B", "C")

# ponytail: a bounded redraw budget per (horizon, tier) cell, not an unbounded
# retry loop. `specs.certify` already proves *a* witness exists for this
# (spec, horizon, tier); it does not prove enough *distinct* ones exist to
# fill an 11- or 6-pair cell, especially on a small FSM where the exact
# feasible position set (`witness._t1/_t2/_t3_witness_and_feasible`'s own
# `feasible` list) can be short. Exhausting this budget is therefore a real,
# nameable rejection ("insufficient_distinct_witnesses_horizon_<h>"), not a
# bug -- raise it if a real corpus run measures it biting too often, rather
# than looping unboundedly.
#
# 1000: a historical figure from before T1/T2/T3 all moved to position-first,
# synchronized-suffix construction (module docstring, "Corrections 2/3") --
# none of the three tiers calls `traces.repair_twin` any more, so this budget
# now mostly bounds `tier_witnesses_full`'s own occasional "pos" sampling
# misses (T1) plus outright collisions with an already-used trace (all
# tiers). Left at 1000 rather than lowered: still cheap to exhaust when a
# cell is genuinely short on distinct witnesses, and lowering it has not been
# measured to matter now that the dominant historical cost (an exact-distance-1
# repair search failing most of the time) is gone.
_MAX_DRAW_ATTEMPTS_PER_HORIZON = 1000


# ---------------------------------------------------------------------------
# Renaming-invariant canonicalisation (module docstring: first-occurrence
# rank, not raw ids).
# ---------------------------------------------------------------------------


def _canonicalize_sequence(raw: tuple[int, ...]) -> tuple[int, ...]:
    """Replace every value in `raw` by the rank (0, 1, 2, ...) at which it
    first appears in `raw` itself. Provably invariant under any bijective
    relabelling of the value space applied consistently to the whole
    sequence -- see the module docstring for the argument. Used for both the
    canonical state path and the canonical monitor path."""
    rank_of: dict[int, int] = {}
    out = []
    for value in raw:
        if value not in rank_of:
            rank_of[value] = len(rank_of)
        out.append(rank_of[value])
    return tuple(out)


def _monitor_path_raw(spec: Spec, states: tuple[int, ...], events: tuple[str, ...]) -> tuple[int, ...]:
    """Raw (not yet canonicalised) product-monitor state at every step
    `0..len(events)`, walked by hand over `monitors.compile_monitor(spec)`'s
    `delta[m][s][a]` table (the same indexing `witness.py`'s exact
    constructions use). Once `states[t]` is the absorbing sink (an illegal
    transition already happened -- `fsm.SINK`, never a real index into
    `delta[m]`), the monitor is reported frozen at its last value for every
    remaining step: `oracle.check` never evaluates properties past a
    transition violation either (`oracle.py` module docstring, point 1), so
    there is nothing left for the monitor to consume.
    """
    monitor = compile_monitor(spec)
    m = monitor.initial
    path = [m]
    for t, event in enumerate(events):
        state = states[t]
        if state == SINK:
            path.append(m)
            continue
        event_index = EVENTS.index(event)
        m = monitor.delta[m][state][event_index]
        path.append(m)
    return tuple(path)


def _to_step_index(state_index: int) -> int:
    """`oracle.py`'s `_to_step_index` convention, restated rather than
    imported (private helper, same one-line rule: a violation witnessed at
    *state* index `i` is imputed to the *step* that entered it,
    `max(0, i - 1)`) -- see `oracle.py`'s module docstring for the full
    argument. Needed here because `RespondWithin.response` is checked against
    a *state* label, like `Never`, but this module's index fields all live in
    the same step-indexed space `oracle.check` reports `violation_index` in.
    """
    return max(0, state_index - 1)


def _quartile_bin(index: int | None, horizon: int) -> int | None:
    """`index`'s quartile of the trace, normalised by `horizon` -- `None`
    propagates `None`. PROTOCOL.md §1.7's quartile-mass cap is stated
    relative to the trace's own length ("no horizon-position quartile"), so
    this is a *relative* position (`index / horizon`), not a raw step count:
    two traces at horizon 14 and horizon 30 whose trigger fires at the same
    relative point in the trace land in the same bin, which is exactly what
    lets the cap bite *across* a cohort's three horizons instead of only
    within one (see the module docstring's renaming-invariance argument for
    the parallel reason the state/monitor paths need their own
    normalisation)."""
    if index is None:
        return None
    return min(3, (max(index, 0) * 4) // horizon)


class SemanticSignature(NamedTuple):
    """One trace's deterministic, hashable behavioural fingerprint (PROTOCOL.md
    §1.7). A `NamedTuple` is still exactly a `tuple` for hashing/equality
    purposes (two signatures with equal field values are `==` and hash equal,
    precisely the property the redundancy caps need) -- the field names are
    purely for readability at the call sites below, not a different contract
    than "a hashable, deterministic tuple".

    - `canonical_state_path` / `monitor_path`: first-occurrence-canonicalised
      (module docstring), length `horizon + 1` each (`derive_states` always
      returns `len(events) + 1` states).
    - `transition_bitset` / `transition_histogram`: coverage of the *canonical*
      `(source, event, target)` transitions the trace actually took -- bitset
      is the deduplicated `frozenset`, histogram is the sorted `(transition,
      count)` tuple, matching the task brief's "bitset ET histogramme" (both,
      not either).
    - `tier`: `"pos"` / `"t1"` / `"t2"` / `"t3"`, classified from `oracle.check`
      exactly like `witness._matches_tier`, but unconditionally rather than
      matching against a caller-supplied tier -- this module recomputes it
      from `events` alone, never trusts a caller's label.
    - `trigger_index` / `response_index` / `deadline_index`: the spec's
      `RespondWithin` trigger's first occurrence, its response's first
      occurrence (state-indexed like `Never`, converted to step space via
      `_to_step_index`), and `trigger_index + k` -- `None` throughout if the
      spec carries no `RespondWithin` or the trigger never occurs.
      `deadline_index` is a *derived* position (always computable once a
      trigger exists), not `oracle.check`'s own violation index -- that is
      `first_witness_index` below.
    - `first_witness_index`: `verdict.violation_index` -- `None` for a valid
      (`"pos"`) trace, the oracle's own step index otherwise. Same quantity
      `witness.TierWitness.index` records, recomputed independently here.
    - `response_latency`: `response_index - trigger_index` when both exist,
      else `None` -- a coarse diversity signal, not a claim that this
      particular response resolved that particular trigger's obligation.
    - `prefix_verdicts`: `oracle.check(...).valid` for every prefix length
      `1..horizon`, exact and recomputed (never read from a cached tier
      classification).
    - `trigger_bin` / `first_witness_bin`: `_quartile_bin` of `trigger_index`
      and `first_witness_index` -- the two positions PROTOCOL.md §1.7 names
      for the quartile-mass cap ("triggers or first witnesses ... when that
      field is applicable", `PROTOCOL.md:238-239`). Both fields are always
      computed here, at every tier, when their underlying index exists (they
      still contribute to signature *identity*, hence to the distinct-ratio
      and combined-signature caps regardless of tier) -- it is only
      `audit_cohort`'s quartile-*mass* cap that restricts `trigger_bin` to
      `tier == "t3"` (module docstring, "Correction 1": the trigger is the
      *applicable*/witnessed field only for T3). `first_witness_bin` needs no
      such gating: it is already `None` for a valid trace and populated for
      every negative tier, which already *is* "when applicable".
    """

    canonical_state_path: tuple[int, ...]
    transition_bitset: frozenset[tuple[int, str, int]]
    transition_histogram: tuple[tuple[tuple[int, str, int], int], ...]
    monitor_path: tuple[int, ...]
    tier: str
    trigger_index: int | None
    response_index: int | None
    deadline_index: int | None
    first_witness_index: int | None
    response_latency: int | None
    prefix_verdicts: tuple[bool, ...]
    trigger_bin: int | None
    first_witness_bin: int | None


def semantic_signature(spec: Spec, events: tuple[str, ...], horizon: int) -> SemanticSignature:
    """`events`' deterministic, renaming-invariant behavioural fingerprint
    over `spec`. See `SemanticSignature` for the field-by-field contract and
    the module docstring for why (and how) this stays invariant under a
    consistent renaming of `spec.fsm`'s states. Every field is recomputed
    from `spec`/`events` alone via `oracle.check`/`monitors.compile_monitor` --
    nothing here reads a witness's stored index or a cached tier label.
    """
    states = derive_states(spec.fsm, events)
    canonical_states = _canonicalize_sequence(states)

    transitions = [
        (canonical_states[t], events[t], canonical_states[t + 1]) for t in range(len(events))
    ]
    transition_bitset = frozenset(transitions)
    transition_histogram = tuple(sorted(Counter(transitions).items()))

    monitor_path = _canonicalize_sequence(_monitor_path_raw(spec, states, events))

    verdict = check(spec, Trace(events=events))
    if verdict.valid:
        tier = "pos"
    elif verdict.violated == "transition":
        tier = "t1"
    elif (verdict.violated or "").startswith("never:"):
        tier = "t2"
    elif (verdict.violated or "").startswith("respond:"):
        tier = "t3"
    else:
        tier = "other"  # defensive: e.g. a "reach:" violation, not produced by census cohorts (properties-only specs)

    respond = next((p for p in spec.properties if isinstance(p, RespondWithin)), None)
    trigger_index: int | None = None
    response_index: int | None = None
    deadline_index: int | None = None
    if respond is not None:
        trigger_index = next((t for t, e in enumerate(events) if e == respond.trigger), None)
        response_state_index = next(
            (i for i, s in enumerate(states) if respond.response in spec.fsm.labels.get(s, frozenset())),
            None,
        )
        if response_state_index is not None:
            response_index = _to_step_index(response_state_index)
        if trigger_index is not None:
            deadline_index = trigger_index + respond.k

    first_witness_index = verdict.violation_index
    response_latency = (
        response_index - trigger_index if trigger_index is not None and response_index is not None else None
    )

    prefix_verdicts = tuple(check(spec, Trace(events=events[:t])).valid for t in range(1, horizon + 1))

    return SemanticSignature(
        canonical_state_path=canonical_states,
        transition_bitset=transition_bitset,
        transition_histogram=transition_histogram,
        monitor_path=monitor_path,
        tier=tier,
        trigger_index=trigger_index,
        response_index=response_index,
        deadline_index=deadline_index,
        first_witness_index=first_witness_index,
        response_latency=response_latency,
        prefix_verdicts=prefix_verdicts,
        trigger_bin=_quartile_bin(trigger_index, horizon),
        first_witness_bin=_quartile_bin(first_witness_index, horizon),
    )


# ---------------------------------------------------------------------------
# Pair / horizon allocation / cohort construction / audit.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """One paired positive/negative example, Hamming distance exactly 1 by
    construction (`traces.corrupt_t1` for T1, the synchronized product
    construction for T2/T3 -- module docstring, "Corrections 2/3"). `role`
    is provenance only -- an audit
    label for *which* of the three same-FSM specs produced this pair, exactly
    like `specs.py`'s `"A"`/`"B"`/`"C"` role keys -- and must never be encoded
    or exposed to L3 (module docstring of `specs.py`, restated here because
    `Pair` is the object a corpus-building driver actually serialises).
    """

    positive: tuple[str, ...]
    negative: tuple[str, ...]
    tier: str
    horizon: int
    role: str
    fsm_hash: str
    spec_id: str
    witness_index: int


def horizon_allocation(fsm_hash: str, spec_index: int, tier: str, split: str) -> tuple[int, ...]:
    """The per-horizon pair counts for cohort `(fsm_hash, spec_index, tier)` in
    `split`. Tier-dependent since D6 (module docstring): T1/T2 match
    `HORIZONS` order (14, 22, 30) -- `(11, 11, 10)` for `"train"`,
    `(6, 5, 5)` for `"eval"`, summing to 32/16 exactly, with the odd-one-out
    cell (the minority `10` for train, the majority `6` for eval) rotated to
    a different horizon by a deterministic hash of the cohort's own key. T3
    matches `HORIZONS_T3` order (22, 30) -- `(16, 16)` / `(8, 8)`, still
    summing to 32/16, but with **no rotation**: both cells are already equal,
    so there is no minority cell for a "horizon 30 means fewer examples"
    correlation to hide in -- rotating an even split would be motion with
    nothing to distribute differently, not a missing feature.

    `sha256`, not Python's builtin `hash()`, for the T1/T2 rotation: builtin
    string hashing is salted per-process (`PYTHONHASHSEED`) specifically to
    resist being relied on as a stable value, which is exactly the property
    this rotation needs -- `identity.split_ordering_key` and
    `descriptors.allocate_splits` make the same choice for the same reason.
    Rotating `base` cyclically by a `0/1/2` draw visits all three placements
    of the odd-one-out cell as the cohort key varies -- see
    `tests/test_census.py::test_horizon_allocation_deficit_rotates`.
    """
    if tier == "t3":
        if split == "train":
            return HORIZON_ALLOCATION_T3_TRAIN
        if split == "eval":
            return HORIZON_ALLOCATION_T3_EVAL
        raise ValueError(f"horizon_allocation: split must be 'train' or 'eval', got {split!r}")

    if split == "train":
        base = HORIZON_ALLOCATION_TRAIN
    elif split == "eval":
        base = HORIZON_ALLOCATION_EVAL
    else:
        raise ValueError(f"horizon_allocation: split must be 'train' or 'eval', got {split!r}")

    key = f"{fsm_hash}|{spec_index}|{tier}|{split}"
    rotation = int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(HORIZONS)
    return tuple(base[(i + rotation) % len(base)] for i in range(len(base)))


def audit_cohort(pairs: tuple[Pair, ...], spec: Spec) -> dict[str, object]:
    """Recompute every PROTOCOL.md §1.7 redundancy cap over `pairs`, aggregated
    across whatever horizons they span (a full cohort spans all of `HORIZONS`,
    but this function does not assume that -- it audits whatever it is given,
    which is also what lets the "one cap violated" tests in
    `tests/test_census.py` hand it a small hand-built `pairs` tuple directly).
    `spec` is required to recompute `semantic_signature` -- see the module
    docstring's note on why `Pair` itself carries no `Spec`.

    Two caps share one check: "an exact event sequence may occur once" and "an
    exact paired edit may occur once" both follow from *every* `positive` and
    *every* `negative` across `pairs` being individually unique -- if no raw
    event sequence repeats in either role, no `(positive, negative)` pair can
    repeat either (one of its two components would have to). Counting both
    roles in one `Counter` (`exact_sequence_counts`) therefore covers both
    named caps, not just the first one -- see the module docstring's
    discussion for why they are not, in fact, two independent conditions here.

    Returns a plain `dict` (not raising) so a caller can inspect every measured
    quantity regardless of which cap(s) failed -- `build_cohort` reads only
    `"ok"`/`"reason"`, but the CLI/measurement script this module was built
    for reads the rest to report *how close* a rejected cohort came.

    The trigger-quartile-mass cap only counts pairs whose `pair.tier == "t3"`
    (module docstring, "Correction 1", citing `PROTOCOL.md:238-239`'s "when
    that field is applicable"): the `RespondWithin` trigger is the witnessed
    field only for T3, so a T1/T2 pair's `trigger_bin` -- still computed by
    `semantic_signature`, since it is part of that trace's identity -- does
    not enter this *specific* cap's denominator. The first-witness-quartile
    cap is not tier-gated: `first_witness_bin` is already `None` for a valid
    trace and populated for every negative tier, so it is already restricted
    to "when applicable" without a tier check.
    """
    n = len(pairs)
    exact_sequence_counts: Counter[tuple[str, ...]] = Counter()
    combined_signature_counts: Counter[tuple[SemanticSignature, SemanticSignature]] = Counter()
    trigger_bin_counts: Counter[int] = Counter()
    witness_bin_counts: Counter[int] = Counter()

    for pair in pairs:
        exact_sequence_counts[pair.positive] += 1
        exact_sequence_counts[pair.negative] += 1
        pos_sig = semantic_signature(spec, pair.positive, pair.horizon)
        neg_sig = semantic_signature(spec, pair.negative, pair.horizon)
        combined_signature_counts[(pos_sig, neg_sig)] += 1
        if pair.tier == "t3" and neg_sig.trigger_bin is not None:
            trigger_bin_counts[neg_sig.trigger_bin] += 1
        if neg_sig.first_witness_bin is not None:
            witness_bin_counts[neg_sig.first_witness_bin] += 1

    max_sequence_repeat = max(exact_sequence_counts.values(), default=0)
    max_combined_repeat = max(combined_signature_counts.values(), default=0)
    distinct_ratio = (len(combined_signature_counts) / n) if n else 0.0
    trigger_total = sum(trigger_bin_counts.values())
    max_trigger_share = (max(trigger_bin_counts.values()) / trigger_total) if trigger_total else 0.0
    witness_total = sum(witness_bin_counts.values())
    max_witness_share = (max(witness_bin_counts.values()) / witness_total) if witness_total else 0.0

    reasons: list[str] = []
    if max_sequence_repeat > 1:
        reasons.append("exact_sequence_repeated")
    if max_combined_repeat > MAX_PAIRS_PER_SIGNATURE:
        reasons.append("combined_signature_over_cap")
    if distinct_ratio < MIN_DISTINCT_SIGNATURE_RATIO:
        reasons.append("distinct_signature_ratio_below_minimum")
    if max_trigger_share > MAX_QUARTILE_MASS:
        reasons.append("trigger_quartile_mass_exceeded")
    if max_witness_share > MAX_QUARTILE_MASS:
        reasons.append("first_witness_quartile_mass_exceeded")

    return {
        "ok": not reasons,
        "reason": reasons[0] if reasons else None,
        "reasons": tuple(reasons),
        "n_pairs": n,
        "max_sequence_repeat": max_sequence_repeat,
        "max_combined_signature_repeat": max_combined_repeat,
        "distinct_signature_ratio": distinct_ratio,
        "max_trigger_quartile_mass": max_trigger_share,
        "max_first_witness_quartile_mass": max_witness_share,
    }


def _synced_can_walk_table(fsm: FSM, monitor: ProductMonitor, max_len: int) -> list[set[tuple[int, int, int]]]:
    """`table[r]` = `(positive_state, negative_state, positive_monitor_state)`
    triples from which a **shared** length-`r` event suffix exists that keeps
    *both* tracks going: the positive side must stay FSM-legal and keep
    `monitor` non-`REJECT` (it must remain a fully valid trace out to the
    horizon); the negative side only has to stay FSM-legal (T2's own
    contract, PROTOCOL.md's tier definitions: "every transition is defined" --
    `oracle.check`'s smallest-violation-index rule means nothing past the
    corruption's own step can ever change *which* violation gets reported, so
    the negative side never needs to avoid re-entering a forbidden state or
    track any monitor at all).

    Same three-step DP shape as `witness._can_walk_table`/`_can_walk_safe_table`
    (`table[0]` is every triple -- 0 more steps is always possible -- and
    `table[r]` adds a triple iff some *single, shared* event keeps both
    tracks alive into `table[r-1]`), generalised from one state component to
    the product of two FSM states and one monitor state. This product does
    not already exist in `witness.py` (its own constructions only ever track
    one FSM trace at a time): built fresh here, reusing `witness`'s
    *pattern*, not its code, per the review that asked for exactly this
    (module docstring, "Correction 3").

    Bounded and cheap: `fsm.n_states <= MAX_STATES` (10) and
    `monitor.n_states <= M_MAX` (128, in practice far smaller for a
    two-property census spec), so the full triple space is at most a few
    thousand entries -- computed as a plain triple loop over the whole state
    space rather than tracked incrementally from reachable nodes only, since
    at this size the difference is not worth the extra bookkeeping.
    """
    n = fsm.n_states
    n_m = monitor.n_states
    all_triples = {(p, q, m) for p in range(n) for q in range(n) for m in range(n_m)}
    table: list[set[tuple[int, int, int]]] = [all_triples]
    for _ in range(1, max_len + 1):
        prev = table[-1]
        level: set[tuple[int, int, int]] = set()
        for p in range(n):
            for q in range(n):
                for m in range(n_m):
                    for event_index, event in enumerate(EVENTS):
                        p2 = fsm.transitions.get((p, event))
                        if p2 is None:
                            continue
                        m2 = monitor.delta[m][p][event_index]
                        if m2 == REJECT:
                            continue
                        q2 = fsm.transitions.get((q, event))
                        if q2 is None:
                            continue
                        if (p2, q2, m2) in prev:
                            level.add((p, q, m))
                            break
        table.append(level)
    return table


def _legal_walk_via_synced_can_walk(
    fsm: FSM,
    monitor: ProductMonitor,
    p: int,
    q: int,
    m: int,
    length: int,
    can_walk: list[set[tuple[int, int, int]]],
    rng: random.Random,
) -> tuple[str, ...]:
    """`witness._legal_walk_via_can_walk_safe`'s pattern, restated over the
    `(positive_state, negative_state, monitor_state)` triple: at each step,
    choose uniformly among events whose *shared* continuation still has
    enough remaining steps left in `can_walk` -- guarantees the walk never
    gets stuck on *either* track for the rest of `length`."""
    events: list[str] = []
    for i in range(length):
        remaining_after = length - i - 1
        options = []
        for event_index, event in enumerate(EVENTS):
            p2 = fsm.transitions.get((p, event))
            if p2 is None:
                continue
            m2 = monitor.delta[m][p][event_index]
            if m2 == REJECT:
                continue
            q2 = fsm.transitions.get((q, event))
            if q2 is None:
                continue
            if (p2, q2, m2) in can_walk[remaining_after]:
                options.append((event, p2, q2, m2))
        event, p, q, m = rng.choice(options)
        events.append(event)
    return tuple(events)


def _t2_synced_context(spec: Spec, horizon: int) -> dict[str, object]:
    """Everything one `(spec, horizon)` T2 cell's synchronized draws share,
    built once and reused across every attempt at that cell (module
    docstring, "Correction 3"): the full-spec monitor (forward layers, suffix
    table -- "the positive stays valid"), the `others_monitor` for every
    property *except* the `Never` being witnessed (needed at the decision
    step, see `_t2_pair_at_position`), the *exact* feasible position set
    (unchanged -- reused straight from `witness._t2_witness_and_feasible`,
    which the review measured as "parfaitement étalé" and which this change
    does not touch), and the synchronous can-walk table. `remaining` starts
    as the full feasible set and only ever shrinks: `_draw_from_synced_context`
    discards a position the first time no synchronized construction exists
    there -- that fact does not depend on `rng`, so a position is never
    retried once ruled out. `amputated` counts exactly how many positions
    that happened to, which is the measurement the review asked for (how
    much the synchronized-suffix requirement amputates the exact feasible
    set).
    """
    monitor = compile_monitor(spec)
    never_prop = next(p for p in spec.properties if isinstance(p, Never))
    forbidden = {s for s, label in spec.fsm.labels.items() if never_prop.props <= label}
    other_props = tuple(p for p in spec.properties if p is not never_prop)
    others_monitor = compile_monitor(Spec(fsm=spec.fsm, properties=other_props)) if other_props else None
    probe = _t2_witness_and_feasible(spec, horizon, random.Random(0))  # the feasible *set* itself never depends on rng
    feasible = list(probe[2]) if probe is not None else []
    can_walk = _synced_can_walk_table(spec.fsm, monitor, horizon)
    return {
        "monitor": monitor,
        "others_monitor": others_monitor,
        "forbidden": forbidden,
        "can_walk": can_walk,
        "feasible": feasible,
        "remaining": set(feasible),
        "amputated": 0,
    }


def _t2_pair_at_position(
    spec: Spec, horizon: int, i: int, ctx: dict[str, object], rng: random.Random
) -> tuple[Trace, Trace] | None:
    """One attempt to build a T2 pair whose negative violates `Never` at
    *exactly* step `i`, via the synchronized product construction (module
    docstring, "Correction 3"): forward safe layers of `(state, monitor)`
    pairs reachable at step `i` while satisfying the *whole* spec
    (`witness._safe_layers_with_monitor`, reused unchanged, `forbidden=frozenset()`
    since the full monitor already rejects on entering a `Never`-forbidden
    state through its own component -- a second, separate exclusion would be
    redundant); at `i`, a legal event into a forbidden state (`e_bad`) paired
    with a *different* legal, monitor-safe event (`e_good`) whose target
    admits a synchronized suffix of the remaining length (`ctx["can_walk"]`);
    the prefix is reconstructed by `witness._reconstruct_backward_with_monitor`
    (reused unchanged), the suffix by `_legal_walk_via_synced_can_walk`.

    `e_bad` entering a forbidden state is *not* sufficient by itself -- the
    same bug `witness._t2_witness_and_feasible` already had to guard against
    (its own module docstring: avoiding the forbidden states "is not enough",
    since `oracle.check` reports the *smallest*-index violation across every
    property, and a spec whose `RespondWithin` sits *before* `Never` in
    `spec.properties` -- `fsm.handshake`'s own order, unlike `specs.py`'s
    census specs -- would let a coincident deadline-miss at the same step
    win the tie and report `"respond:"` instead). Caught here the same way
    `_t2_witness_and_feasible` does it: `others_monitor` (every property
    except the `Never` being witnessed) must also stay alive for `e_bad`,
    checked by replaying the reconstructed prefix through it once per
    candidate `(s, m)` (a single-track monitor has no joint-node forward
    layers of its own to reuse here, so a concrete prefix is the cheapest way
    to recover its state at `i`).

    Returns `None` -- meaning "no synchronized construction exists at this
    exact position", not a transient miss -- if no `(state, e_bad, e_good)`
    combination at `i` admits one; the caller then permanently drops `i` from
    the feasible pool rather than retrying it.
    """
    fsm = spec.fsm
    monitor: ProductMonitor = ctx["monitor"]  # type: ignore[assignment]
    others_monitor: ProductMonitor | None = ctx["others_monitor"]  # type: ignore[assignment]
    forbidden: set[int] = ctx["forbidden"]  # type: ignore[assignment]
    can_walk: list[set[tuple[int, int, int]]] = ctx["can_walk"]  # type: ignore[assignment]
    suffix_len = horizon - i - 1

    layers = _safe_layers_with_monitor(fsm, frozenset(), i + 1, monitor)
    if layers is None:
        return None

    candidates = []
    for s, m in layers[i]:
        prefix = _reconstruct_backward_with_monitor(fsm, layers, i, (s, m), monitor, rng)
        o_state = others_monitor.initial if others_monitor is not None else None
        if others_monitor is not None:
            walk_state = fsm.initial
            for event in prefix:
                event_index = EVENTS.index(event)
                o_state = others_monitor.delta[o_state][walk_state][event_index]
                walk_state = fsm.transitions[(walk_state, event)]
            assert o_state != REJECT, (
                f"_t2_pair_at_position: prefix reconstructed as safe by the combined monitor "
                f"disagrees with others_monitor at i={i}"
            )
        for e_bad in EVENTS:
            target_bad = fsm.transitions.get((s, e_bad))
            if target_bad not in forbidden:
                continue
            if others_monitor is not None:
                event_index_bad = EVENTS.index(e_bad)
                if others_monitor.delta[o_state][s][event_index_bad] == REJECT:
                    continue  # another property also fires here -- ambiguous, not a clean T2
            for event_index_good, e_good in enumerate(EVENTS):
                if e_good == e_bad:
                    continue
                target_good = fsm.transitions.get((s, e_good))
                if target_good is None:
                    continue
                m_good = monitor.delta[m][s][event_index_good]
                if m_good == REJECT:
                    continue
                if (target_good, target_bad, m_good) in can_walk[suffix_len]:
                    candidates.append((prefix, e_bad, e_good, target_good, target_bad, m_good))
    if not candidates:
        return None

    prefix, e_bad, e_good, target_good, target_bad, m_good = rng.choice(candidates)
    suffix = _legal_walk_via_synced_can_walk(fsm, monitor, target_good, target_bad, m_good, suffix_len, can_walk, rng)
    positive_events = prefix + (e_good,) + suffix
    negative_events = prefix + (e_bad,) + suffix
    return Trace(events=positive_events), Trace(events=negative_events)


def _t3_synced_context(spec: Spec, horizon: int) -> dict[str, object]:
    """T3's analogue of `_t2_synced_context`. The full-spec `monitor` is still
    what the forward layers and the (tier-agnostic) synchronized suffix table
    use -- "the positive must stay fully valid" means the same thing for
    every tier. What differs from T2 is *how a candidate `e_bad` at position
    `i` is classified*: T2 could tell "enters forbidden" straight from the
    FSM's labels, but a combined `ProductMonitor`'s `REJECT` state collapses
    *every* dead component into one integer (`monitors.py`'s own docstring:
    "one dead component makes the whole conjunction dead") -- there is no way
    to ask a combined monitor state "did *only* the RespondWithin component
    die here?" `_t3_pair_at_position` therefore also carries `target_monitor`
    (the RespondWithin alone, exactly `witness._t3_witness_and_feasible`'s own
    `target_monitor`) and `others_monitor` (every other property, exactly its
    own `others`), so `e_bad` can be required to reject *only* on the target."""
    monitor = compile_monitor(spec)
    respond_prop = next(p for p in spec.properties if isinstance(p, RespondWithin))
    target_monitor = compile_monitor(Spec(fsm=spec.fsm, properties=(respond_prop,)))
    other_props = tuple(p for p in spec.properties if p is not respond_prop)
    others_monitor = compile_monitor(Spec(fsm=spec.fsm, properties=other_props)) if other_props else None
    probe = _t3_witness_and_feasible(spec, horizon, random.Random(0))  # the feasible *set* itself never depends on rng
    feasible = list(probe[2]) if probe is not None else []
    can_walk = _synced_can_walk_table(spec.fsm, monitor, horizon)
    return {
        "monitor": monitor,
        "target_monitor": target_monitor,
        "others_monitor": others_monitor,
        "can_walk": can_walk,
        "feasible": feasible,
        "remaining": set(feasible),
        "amputated": 0,
    }


def _t3_pair_at_position(
    spec: Spec, horizon: int, i: int, ctx: dict[str, object], rng: random.Random
) -> tuple[Trace, Trace] | None:
    """T3's analogue of `_t2_pair_at_position`: same forward layers
    (`witness._safe_layers_with_monitor`, reused unchanged, over the full
    `monitor`) and the same synchronized suffix table, but `e_bad` at
    position `i` must reject `target_monitor` (the `RespondWithin` deadline
    fires) while `others_monitor` stays alive (no other property fires at the
    same step -- otherwise `oracle.check`'s smallest-index rule could report
    a different violation, or an ambiguous one). `target_monitor`/`others_monitor`
    are single-track (state-only) monitors, so a *concrete* prefix is needed
    to know their state at `i` -- `witness._reconstruct_backward_with_monitor`
    already produces exactly that (reused unchanged) for the combined-monitor
    node search; here it is additionally replayed once through
    `target_monitor`/`others_monitor` to recover their own states at `i`."""
    fsm = spec.fsm
    monitor: ProductMonitor = ctx["monitor"]  # type: ignore[assignment]
    target_monitor: ProductMonitor = ctx["target_monitor"]  # type: ignore[assignment]
    others_monitor: ProductMonitor | None = ctx["others_monitor"]  # type: ignore[assignment]
    can_walk: list[set[tuple[int, int, int]]] = ctx["can_walk"]  # type: ignore[assignment]
    suffix_len = horizon - i - 1

    layers = _safe_layers_with_monitor(fsm, frozenset(), i + 1, monitor)
    if layers is None:
        return None

    candidates = []
    for s, m in layers[i]:
        prefix = _reconstruct_backward_with_monitor(fsm, layers, i, (s, m), monitor, rng)
        t_state, o_state, walk_state = target_monitor.initial, (others_monitor.initial if others_monitor else None), fsm.initial
        for event in prefix:
            event_index = EVENTS.index(event)
            t_state = target_monitor.delta[t_state][walk_state][event_index]
            if others_monitor is not None:
                o_state = others_monitor.delta[o_state][walk_state][event_index]
            walk_state = fsm.transitions[(walk_state, event)]
        # defensive: (s, m) came from the combined-monitor-safe forward layer,
        # so replaying the same prefix through target/others must agree it is
        # still alive -- a disagreement would mean the two monitor views of
        # "has anything failed yet" have drifted apart.
        assert t_state != REJECT and (others_monitor is None or o_state != REJECT), (
            f"_t3_pair_at_position: prefix reconstructed as safe by the combined monitor "
            f"disagrees with target/others at i={i}"
        )
        for e_bad in EVENTS:
            target_state_bad = fsm.transitions.get((s, e_bad))
            if target_state_bad is None:
                continue
            event_index_bad = EVENTS.index(e_bad)
            if target_monitor.delta[t_state][s][event_index_bad] != REJECT:
                continue
            if others_monitor is not None and others_monitor.delta[o_state][s][event_index_bad] == REJECT:
                continue  # another property also fires here -- ambiguous, not a clean T3
            for event_index_good, e_good in enumerate(EVENTS):
                if e_good == e_bad:
                    continue
                target_state_good = fsm.transitions.get((s, e_good))
                if target_state_good is None:
                    continue
                m_good = monitor.delta[m][s][event_index_good]
                if m_good == REJECT:
                    continue
                if (target_state_good, target_state_bad, m_good) in can_walk[suffix_len]:
                    candidates.append((prefix, e_bad, e_good, target_state_good, target_state_bad, m_good))
    if not candidates:
        return None

    prefix, e_bad, e_good, target_state_good, target_state_bad, m_good = rng.choice(candidates)
    suffix = _legal_walk_via_synced_can_walk(
        fsm, monitor, target_state_good, target_state_bad, m_good, suffix_len, can_walk, rng
    )
    positive_events = prefix + (e_good,) + suffix
    negative_events = prefix + (e_bad,) + suffix
    return Trace(events=positive_events), Trace(events=negative_events)


def _draw_from_synced_context(
    spec: Spec,
    horizon: int,
    rng: random.Random,
    ctx: dict[str, object],
    pair_at_position: Callable[[Spec, int, int, dict[str, object], random.Random], tuple[Trace, Trace] | None],
    verdict_prefix: str,
) -> tuple[Trace, Trace, int] | None:
    """Shared shrinking-feasible-pool draw loop for T2/T3's synchronized
    position-first construction (module docstring, "Correction 3"): draw a
    position uniformly from `ctx["remaining"]`, attempt `pair_at_position`,
    and -- since infeasibility at a given position never depends on `rng` --
    permanently drop it from the pool on failure rather than retrying.
    `sorted(...)` before `rng.choice` is deliberate, not decorative:
    `remaining` is a `set[int]`, and while Python's own `int` hashing is not
    `PYTHONHASHSEED`-salted (only `str`/`bytes` are), sorting removes any
    doubt and matches this project's standing paranoia about reproducibility
    (`identity.split_ordering_key`'s own docstring makes the same argument
    for `sha256` over `hash()`).
    """
    remaining: set[int] = ctx["remaining"]  # type: ignore[assignment]
    while remaining:
        i = rng.choice(sorted(remaining))
        result = pair_at_position(spec, horizon, i, ctx, rng)
        if result is not None:
            positive, negative = result
            verdict = check(spec, negative)
            assert (
                not verdict.valid
                and (verdict.violated or "").startswith(verdict_prefix)
                and verdict.violation_index == i
            ), f"_draw_from_synced_context: constructed witness disagrees with oracle.check at i={i}: {verdict}"
            return positive, negative, i
        remaining.discard(i)
        ctx["amputated"] = ctx["amputated"] + 1  # type: ignore[operator]
    return None


def synced_context(spec: Spec, tier: str, horizon: int) -> dict[str, object]:
    """`_t2_synced_context`/`_t3_synced_context`, dispatched by `tier` --
    build once per `(spec, tier, horizon)` cell and pass into every
    `_draw_pair` attempt at that cell (module docstring, "Correction 3").
    `tier` must be `"t2"` or `"t3"` (T1 needs no such context)."""
    if tier == "t2":
        return _t2_synced_context(spec, horizon)
    if tier == "t3":
        return _t3_synced_context(spec, horizon)
    raise ValueError(f"synced_context: tier must be 't2' or 't3', got {tier!r}")


def _draw_pair(
    spec: Spec, tier: str, horizon: int, rng: random.Random, synced_ctx: dict[str, object] | None = None
) -> tuple[Trace, Trace, int] | None:
    """One candidate `(positive, negative, witness_index)` draw for `tier` at
    `horizon`, or `None` on a transient miss -- the caller (`_build_cohort_with_reason`)
    retries, bounded by `_MAX_DRAW_ATTEMPTS_PER_HORIZON`.

    T1 is built **positive-first** (module docstring, "Correction 2"):
    `traces.corrupt_t1` replaces exactly one event of an already-legal trace
    with one undefined at that state, so Hamming distance is exactly 1 *by
    construction* and the positive twin is simply the trace corruption
    started from -- `traces.repair_twin` is not called for T1 at all, so it
    has nothing left to fail at.

    T2 *and* T3 are built **position-first** (module docstring, "Correction
    3", the second one verified -- not assumed -- to share T2's late-quartile
    bias): `synced_ctx` (built once per `(spec, tier, horizon)` cell by
    `synced_context`) carries the exact feasible position set and the
    synchronized can-walk table; `_draw_from_synced_context` draws a position
    from it and builds a *compatible* positive around that exact position,
    never the other way around.
    """
    if tier == "t1":
        full = tier_witnesses_full(spec, horizon, rng)
        if full is None:
            return None
        positive = Trace(events=full["pos"][0])
        try:
            negative, t = corrupt_t1(spec, positive, rng)
        except RuntimeError:
            return None  # this specific positive trace has no corruptible position -- draw another
        return positive, negative, t

    if tier == "t2":
        assert synced_ctx is not None, "_draw_pair: tier='t2' requires a synced_ctx built by synced_context"
        return _draw_from_synced_context(spec, horizon, rng, synced_ctx, _t2_pair_at_position, "never:")

    assert synced_ctx is not None, "_draw_pair: tier='t3' requires a synced_ctx built by synced_context"
    return _draw_from_synced_context(spec, horizon, rng, synced_ctx, _t3_pair_at_position, "respond:")


def _build_cohort_with_reason(
    spec: Spec, fsm_hash: str, spec_index: int, tier: str, split: str, rng: random.Random
) -> tuple[tuple[Pair, ...] | None, str | None]:
    """The real implementation behind `build_cohort`, additionally returning a
    **named rejection reason** on `None` -- same convention as
    `specs._build_specs_for_root_with_reason`. A cohort that cannot fill its
    quota with distinct-enough witnesses is replaced upstream, never silently
    accepted with a relaxed cap (module/task brief: "aucun plafond n'est
    relâché pour faire passer un run").
    """
    if tier not in ("t1", "t2", "t3"):
        raise ValueError(f"build_cohort: tier must be one of t1/t2/t3, got {tier!r}")
    if not (0 <= spec_index < len(_ROLE_ORDER)):
        raise ValueError(f"build_cohort: spec_index must be in 0..{len(_ROLE_ORDER) - 1}, got {spec_index!r}")

    counts = horizon_allocation(fsm_hash, spec_index, tier, split)
    horizons = HORIZONS_T3 if tier == "t3" else HORIZONS  # D6: T3 excludes horizon 14
    spec_id = planning_hash(spec)
    role = _ROLE_ORDER[spec_index]

    used_events: set[tuple[str, ...]] = set()
    pairs: list[Pair] = []
    for horizon, count in zip(horizons, counts):
        collected = 0
        attempts = 0
        # built once per (spec, tier, horizon) cell, reused across every
        # attempt below -- module docstring, "Correction 3".
        synced_ctx = synced_context(spec, tier, horizon) if tier in ("t2", "t3") else None
        while collected < count:
            if synced_ctx is not None and not synced_ctx["remaining"]:
                # every position the exact feasible set offered has been tried
                # and found to admit no synchronized construction -- distinct
                # from "ran out of attempts", which this is not.
                return None, f"synced_positions_exhausted_horizon_{horizon}"
            attempts += 1
            if attempts > _MAX_DRAW_ATTEMPTS_PER_HORIZON:
                return None, f"insufficient_distinct_witnesses_horizon_{horizon}"

            drawn = _draw_pair(spec, tier, horizon, rng, synced_ctx)
            if drawn is None:
                continue
            positive_trace, negative_trace, witness_index = drawn
            if negative_trace.events in used_events or positive_trace.events in used_events:
                continue  # this draw collides with one already in the cohort -- try another

            used_events.add(negative_trace.events)
            used_events.add(positive_trace.events)
            pairs.append(
                Pair(
                    positive=positive_trace.events,
                    negative=negative_trace.events,
                    tier=tier,
                    horizon=horizon,
                    role=role,
                    fsm_hash=fsm_hash,
                    spec_id=spec_id,
                    witness_index=witness_index,
                )
            )
            collected += 1

    pairs_tuple = tuple(pairs)
    audit = audit_cohort(pairs_tuple, spec)
    if not audit["ok"]:
        return None, str(audit["reason"])
    return pairs_tuple, None


def build_cohort(
    spec: Spec, fsm_hash: str, spec_index: int, tier: str, split: str, rng: random.Random
) -> tuple[Pair, ...] | None:
    """Build the `horizon_allocation`-sized set of paired positive/negative
    examples for cohort `(fsm_hash, spec_index, tier)` in `split`, or `None`
    -- never an exception -- if the cohort cannot fill its quota with
    distinct-enough witnesses under every PROTOCOL.md §1.7 cap
    (`audit_cohort`). Use `_build_cohort_with_reason` (same construction, same
    result) to see *why*, for a corpus-building driver or a test.
    """
    return _build_cohort_with_reason(spec, fsm_hash, spec_index, tier, split, rng)[0]
