"""Corpus assembly driver (PLAN.md Rock 2, étape 8/9; PROTOCOL.md §1.9).

**What this module is, and what it deliberately is not.** Every exact computation the
frozen corpus needs already exists in one of six modules: `generator` (constructive,
stratified FSM roots), `specs` (three certified A/B/C specs per root), `census`
(redundancy-capped positive/negative trace pairs), `descriptors` (near-duplicate
clustering and the frozen 120/60 split), `intervention` (the C1-int registry), and
`identity` (the three canonical identities and BLISS/dfa provenance). This module
invents no new search, no new statistic, no new notion of similarity -- it only
decides *in which order* to call those six modules, wires their outputs together,
resolves the one real ordering problem between them (below), and materializes the
result to disk byte-reproducibly. Anywhere this module appears to "decide" something
non-trivial, it is deciding *orchestration* (what order, what to do with a `None`),
never *computation*.

**The two real ordering problems this module has to resolve.** First: `census.Pair`
cohorts are the single most expensive thing this module builds (each cell is a
redundancy-capped, exact-search-backed draw of up to 32 witnessed traces), so testing
every one of `n_candidate_roots` *certified* candidates against D5 before selecting
anything -- this module's first working version -- does not scale: measured directly,
`n_candidate_roots=1400` needs roughly `1400 x 3 specs x 3 tiers x 2 shapes ~= 25200`
cohort constructions to find the ~180 roots a real build keeps, at ~0.5s each -- multiple
hours for a corpus that only ever uses 180 of them. Specs certification, by contrast, is
cheap (~0.1s/root) and descriptor/clustering computation touches no exact search at all,
so this module now **selects first, on certified-but-cohort-untested roots, and builds
cohorts only for the roots actually selected** -- the second real ordering problem below
is what makes "selected" well-defined before any cohort exists to check.

Selection happens as three sequential pools -- registry, then free held-out, then train
-- each computed the same way: rank every still-available candidate by
`descriptors.farthest_first` (a full deterministic diversity ordering, ties broken by
`fsm_hash`, computed once per pool over whatever remains), then **walk that ranking in
order, building cohorts one candidate at a time**, keeping every one that clears
`MIN_COHORTS_PER_ROOT` (D5) until the pool's target is reached (`_fill_pool`). A
candidate that fails D5 is discarded and the walk simply continues to the next-ranked
candidate -- never a random draw, never a re-ranking mid-walk (the coordinator's own
requirement: replacement must stay exactly as reproducible as the ranking it draws
from). This bounds cohort construction to roughly `target / pass_rate` per pool, self-
adjusting to whatever the real D5 pass rate turns out to be, rather than guessing a
fixed buffer size upfront or -- the original bug -- paying for every candidate
regardless of whether it was ever going to be used. Every candidate a pool's walk
*touches* (kept or not) has its entire `near_cluster_id` removed from the pool the next
selection step draws from (`_remove_clusters`) -- **R6 (cluster atomicity) enforced by
construction**, not as a post-hoc check: a near-duplicate of an already-claimed root
(whether it was kept or merely tried and rejected) can never be handed to a different
split, and a root a later pool never gets to see is never "moved" to fix a conflict --
it is simply unavailable, and a shortfall is reported by name, never patched silently.
Registry and free held-out both build the real 16-pair `"eval"` shape (`census.
horizon_allocation`); train builds the real 32-pair `"train"` shape -- each split's
cohorts are built exactly once, at exactly the shape that split actually needs, never
re-tested at the other shape (this module's *first* working version tested every
candidate at the harder 32-pair shape *before* knowing its split, precisely the cost
this redesign removes).

Second: `intervention.build_registry` needs `registry_target` held-out roots whose A/B
specs admit a nonempty language-difference witness (`intervention.build_quadruple`) --
a property independent of D5 cohort-feasibility, and, measured independently
(coordinator audit: 1365 candidate roots -> 254 certified -> 30 eligible), satisfied by
only roughly **12%** of certified roots. Selecting the held-out population by diversity
alone and only *afterward* checking how many happen to admit a registry row would draw
far too few eligible rows by chance. C1-int eligibility must therefore be a **selection
criterion**, not a post-hoc discovery: `intervention.build_quadruple` is called once per
*certified* root (cheap relative to cohort construction, and run immediately after
certification -- before any cohort exists), over every entry of `specs.HORIZONS` -- the
identical search `build_registry` itself performs per root, so this module's
eligibility test and `build_registry`'s own final verification can never disagree.
`registry_target` roots are then ranked and walked (as above) from the C1-int-*eligible*
subset of certified roots specifically; free held-out and train draw from whatever
certified roots remain, with no C1-int criterion. Because C1-int eligibility is
independent of split, the held-out population is no longer a split-blind diversity draw
the way train is -- a declared divergence from PROTOCOL.md, recorded in the manifest
(`declared_divergences_from_protocol`, id `"c1int_conditioned_heldout"`) precisely
because it is a real, measured departure, not a detail. It has no bearing on C1-C5,
which never read the registry.

This select-then-build, three-pool design is the only piece of control flow in this
module that is not a straight call-and-forward; everything else below is exactly that.

**Materialized files (`write_corpus`).** `roots.json` (canonical FSM + split, keyed by
`fsm_hash`), `specs.json` (the three certified specs per kept root, keyed by their own
`spec_id` -- never by `"A"`/`"B"`/`"C"`), `pairs.json` (every kept `census.Pair`, `role`
field dropped), `registry.json` (the C1-int quadruples), and `manifest.json`. Role is
provenance-only (`specs.py`/`census.py`'s own module docstrings) and is recorded
*only* in `manifest.json`'s `spec_provenance_by_role` -- nowhere else on disk.

**Byte reproducibility.** Every RNG stream this module owns is derived from the single
caller-supplied `seed` through `_derive_seed` -- a documented, order-independent (keyed
by `fsm_hash`/role/tier/split strings, never by list position or dict-iteration order)
sha256 derivation -- so two `build()` calls with the same `seed` consume every
downstream RNG identically regardless of process, timing, or accidental dict-ordering
differences. Every JSON file is written with `sort_keys=True` and fixed separators, and
every list this module itself builds (pairs, roots, registry) is explicitly sorted
before being written -- never left in whatever order a dict or generator produced it in
(module docstring convention shared with `corpus.py`, `census.py`, `descriptors.py`).
No absolute path, wall-clock date, or Python `id()` is ever written to a file: the one
absolute-path-shaped value this module handles (`out_dir`) is used only to *place*
files on disk, never embedded inside one -- `write_corpus`'s returned `dict[str, str]`
(a caller-facing Python return value, not a file) is the only place an absolute path
appears, and `manifest.json`'s own `materialized_file_hashes` field uses bare filenames.

**The manifest cannot hash itself.** `write_corpus` writes `roots.json`, `specs.json`,
`pairs.json`, and `registry.json` first, hashes each one, and only then writes
`manifest.json` with those four hashes embedded -- `manifest.json`'s own hash (returned
to the caller alongside the other four) is computed *after* the file exists on disk and
is never written into its own content, which is the only self-consistent way to publish
"hashes of every materialized file" at all.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from constrained_trace_ebm import census, descriptors, generator, identity, intervention
from constrained_trace_ebm import specs as specs_module
from constrained_trace_ebm.fsm import (
    ATOMIC_PROPS,
    EVENTS,
    FSM,
    K_MAX_V2,
    M_MAX,
    MAX_STATES,
    P_MAX,
    P_MIN,
    T_MAX,
    Spec,
)
from constrained_trace_ebm.properties import RespondWithin
from constrained_trace_ebm.specs import RootSpecs

# Schema/generator identity for the manifest (PROTOCOL.md §1.9). Literal strings, not
# introspected from anywhere -- there is nothing to introspect them from, exactly the
# situation `identity.canonicalisation_provenance`'s BLISS-version field documents.
_SCHEMA_VERSION = "ctebm-corpus/1"
_GENERATOR_VERSION = "constrained_trace_ebm.build/1"

# D5 (module docstring, decision log): a root with at least this many of its 9
# (3 roles x 3 tiers) cohorts built is accepted -- the corpus does not need every
# cell filled, it needs to not be silently biased about which cells are missing
# (see MIN_TIER_SHARE below for the guard against that).
MIN_COHORTS_PER_ROOT = 7

# Anti-bias floor (decision log D5): measured per-tier cohort pass rates are highly
# unequal (T1 ~= 94%, T2 ~= 69%, T3 ~= 21%, per this module's own docstring and the
# task brief) -- without a floor, a corpus built only to the raw 7/9 rule would
# quietly under-represent T3 by roughly 4x, always the same tier. Any realized
# per-tier share below this constant fails the build loudly rather than publish a
# corpus with an unstated, structural tier imbalance.
MIN_TIER_SHARE = 0.15

# PROTOCOL.md §1.1's frozen corpus totals -- read off `descriptors` (the module that
# owns them) rather than restated as separate literals, so the two can never drift.
TRAIN_ROOTS: int = descriptors.TRAIN_FSM_COUNT
HELDOUT_ROOTS: int = descriptors.TEST_STRUCTURAL_FSM_COUNT

_DEFAULT_REGISTRY_TARGET = 30  # PROTOCOL.md: the C1-int registry's row count.

_ROLES: tuple[str, ...] = ("A", "B", "C")
_TIERS: tuple[str, ...] = ("t1", "t2", "t3")

_DATA_FILENAMES: tuple[str, ...] = ("roots.json", "specs.json", "pairs.json", "registry.json")


@dataclasses.dataclass(frozen=True)
class Corpus:
    """The in-memory result of `build`, before materialization.

    `roots` holds the *kept* roots' full `specs.RootSpecs` (certified specs and
    certifications included) -- the richer object, not just their FSMs, because
    `write_corpus` and a caller auditing the build both need the specs, not only the
    dynamics. `cohorts` is every kept `census.Pair` across every kept root and split,
    already sorted (`build`'s own contract, not re-sorted here). `registry` is
    `intervention.build_registry`'s output verbatim. `splits` maps every kept root's
    `fsm_hash` to `"train"` or `"test_structural"` (`descriptors.allocate_splits`'s own
    split-name vocabulary, kept even though this module's own selection replaces that
    function -- see module docstring -- so a caller never has to learn a second pair
    of split names). `manifest` is everything
    `write_corpus` needs to publish except the four data files' own hashes, which do
    not exist yet at the point `Corpus` is constructed (see module docstring).
    """

    roots: tuple[RootSpecs, ...]
    cohorts: tuple[census.Pair, ...]
    registry: tuple[intervention.InterventionQuadruple, ...]
    splits: dict[str, str]
    manifest: dict[str, object]


def _derive_seed(seed: int, *parts: str) -> int:
    """One documented derivation path for every RNG stream this module owns:
    `int(sha256(f"{seed}|{'|'.join(parts)}").hexdigest(), 16) % 2**63`. `parts` names
    the stream (`"pilot"`, `"roots"`, `("specs", fsm_hash)`, `("cohort", fsm_hash,
    spec_index, tier, split)`) so two independent streams -- e.g. the pilot pool and
    the real candidate-root generation -- never share a raw `random.Random(seed)`
    state, which R9 (generator.py) exists specifically to prevent: two processes
    drawing from one shared stream are not independent just because they are both
    "derived from the seed". Truncated to 63 bits so the result fits `random.Random`'s
    int-seeding path identically on every platform this runs on.
    """
    digest = hashlib.sha256(f"{seed}|{'|'.join(parts)}".encode()).hexdigest()
    return int(digest, 16) % (2**63)


def _c1int_eligible(root_specs: RootSpecs) -> bool:
    """Whether `root_specs` can ever contribute a C1-int registry row: `True` iff
    `intervention.build_quadruple` succeeds at some horizon in `specs.HORIZONS`,
    trying them in the same (ascending) order `intervention.build_registry` itself
    uses per root -- so this eligibility test and `build_registry`'s own final,
    authoritative search can never disagree about which roots qualify. Deliberately
    just a bool, not the quadruple itself: `build_quadruple` is a pure, deterministic
    function of `root_specs`/`horizon` alone (no rng), so `build_registry`'s later,
    real call reproduces the identical result -- this only decides *which* roots to
    offer it, never substitutes for its own verification.
    """
    return any(intervention.build_quadruple(root_specs, horizon) is not None for horizon in specs_module.HORIZONS)


def _remove_clusters(hashes: list[str], claimed: list[str], cluster_id_by_hash: dict[str, int]) -> list[str]:
    """`hashes` with every root sharing a `near_cluster_id` touched by `claimed`
    removed -- not just `claimed` itself. This is R6 (cluster atomicity) enforced *by
    construction*: called after each of `build`'s three sequential selection steps
    (registry, then free held-out, then train), it guarantees no later step can ever
    hand a near-duplicate of an already-claimed root to a different split, because
    that near-duplicate is no longer in the pool by the time the later step runs --
    there is nothing to "recover" from, and nothing to move.
    """
    claimed_clusters = {cluster_id_by_hash[h] for h in claimed}
    return [h for h in hashes if cluster_id_by_hash[h] not in claimed_clusters]


def _rank_all(descriptor_by_hash: dict[str, np.ndarray], hashes: list[str]) -> list[str]:
    """The full deterministic `descriptors.farthest_first` diversity ordering over
    every entry of `hashes` (most-diverse-first, ties broken by `fsm_hash`) --
    `k = len(hashes)`, so nothing is pre-culled here: this only orders the candidates,
    it does not decide how many of them `build`'s walk (`_fill_pool`) will actually
    need to touch before reaching its target. Sizing the ranking to the *whole*
    remaining pool, rather than guessing a fixed buffer multiple upfront, is what lets
    that walk self-adjust to whatever the real per-pool D5 pass rate turns out to be
    (module docstring) instead of risking a buffer that is too small (a real corpus
    build then fails for a reason that was never about data, only about a guessed
    constant) or too large (wasted cohort construction on unneeded spares). Returns
    `[]` for an empty `hashes` -- `descriptors.farthest_first` itself requires `k >= 1`.
    """
    if not hashes:
        return []
    sorted_hashes = sorted(hashes)
    descriptor_array = np.array([descriptor_by_hash[h] for h in sorted_hashes], dtype=object)
    positions = descriptors.farthest_first(descriptor_array, len(sorted_hashes), sorted_hashes)
    return [sorted_hashes[i] for i in positions]


def _git_commit() -> str:
    """The repository's current commit hash, or a clearly-named placeholder if `git`
    is unavailable -- the manifest must never carry an empty value (task contract), so
    a failure here is a string that says so, not `""`.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False, cwd=Path(__file__).resolve().parent
        )
        commit = result.stdout.strip()
        return commit if result.returncode == 0 and commit else "unavailable: git rev-parse failed"
    except OSError:
        return "unavailable: git not found"


def _build_cohorts_for_split(
    seed: int, root_specs: RootSpecs, split: str
) -> dict[tuple[int, str], tuple[census.Pair, ...] | None]:
    """Attempt every one of a root's 9 (`spec_index` 0/1/2 x `tier` t1/t2/t3) cohorts
    at `split`'s shape (`census.horizon_allocation`: 32 pairs for `"train"`, 16 for
    `"eval"`), returning `None` per cell that `census.build_cohort` could not fill.
    Each cell's rng is `random.Random(_derive_seed(seed, "cohort", fsm_hash,
    spec_index, tier, split))` -- a pure function of those five values, so calling
    this twice with the same arguments (e.g. once to test D5 eligibility, once to
    materialize) reproduces the identical result; `build` exploits that to avoid
    rebuilding a train-assigned root's cohorts a second time (see module docstring).
    """
    result: dict[tuple[int, str], tuple[census.Pair, ...] | None] = {}
    for spec_index, role in enumerate(_ROLES):
        spec = root_specs.specs[role]
        for tier in _TIERS:
            rng = random.Random(_derive_seed(seed, "cohort", root_specs.fsm_hash, str(spec_index), tier, split))
            result[(spec_index, tier)] = census.build_cohort(spec, root_specs.fsm_hash, spec_index, tier, split, rng)
    return result


def _count_ok(cohort_map: dict[tuple[int, str], tuple[census.Pair, ...] | None]) -> int:
    return sum(1 for pairs in cohort_map.values() if pairs is not None)


def build(
    seed: int,
    out_dir: Path,
    *,
    n_candidate_roots: int = 600,
    train_roots: int = TRAIN_ROOTS,
    heldout_roots: int = HELDOUT_ROOTS,
    registry_target: int = _DEFAULT_REGISTRY_TARGET,
) -> Corpus:
    """Assemble and materialize one frozen corpus under `out_dir`, or fail loudly.

    Pipeline (see module docstring for why this exact order): calibrate a pilot pool
    (`generator.build_pilot_pool` -> `pilot_bin_edges`/`pilot_bin_shares`,
    `descriptors.fit_scalers`, `descriptors.nn_percentiles` for `D_NEAR`) -> generate
    `n_candidate_roots` structurally-valid, gadget-verified roots
    (`generator.generate_roots`) -> certify three specs per root
    (`specs.build_specs_for_root`) -> compute descriptors/`near_cluster_id` and C1-int
    eligibility (`intervention.build_quadruple`) for every *certified* root, still
    without building a single cohort -> select three pools in a fixed order, each
    ranked by diversity over whatever remains (`_rank_all`) and walked in that order
    building real cohorts one candidate at a time until its target is met, discarding
    (never re-ranking, never randomly substituting) any candidate that fails D5
    (`_fill_pool`), and removing every touched candidate's *entire* `near_cluster_id`
    from the pool the next step draws from (R6, `_remove_clusters`): `registry_target`
    roots at `"eval"` shape from the C1-int-eligible subset of certified (registry),
    `heldout_roots - registry_target` more at `"eval"` shape from whatever remains
    (free held-out), `train_roots` at `"train"` shape from whatever remains after that
    (train) -> build the C1-int registry from the held-out roots, registry-designated
    ones first so `build_registry` can never substitute a free root for one of them
    (`intervention.build_registry`) -> write everything (`write_corpus`).

    **Loud failure, never a partial corpus.** None of the following are caught: (1)
    `registry_target > heldout_roots` -- a request that can never be satisfiable, checked
    before any generation happens; (2) any of the three `_fill_pool` walks (registry,
    free held-out, train) exhausts its entire ranked candidate pool before reaching its
    target -- reported by name, with exactly how many candidates were tried and how many
    passed; (3) any tier's realized share of its 9-cohort ceiling falls under
    `MIN_TIER_SHARE`. `intervention.build_registry` can also raise `RegistryTooSmallError`
    on its own -- deliberately left unhandled, it is exactly as loud as this function's
    own checks (and, given this function's own registry-eligibility selection above,
    should only ever fire from a genuine bug, not from ordinary bad luck). None of these
    conditions get a retry or a silently-reduced target (task contract) -- the caller
    sees the real counts and decides whether to grow `n_candidate_roots` and try again.
    """
    if registry_target > heldout_roots:
        raise ValueError(f"build: registry_target={registry_target} cannot exceed heldout_roots={heldout_roots}")
    # A pilot pool sized to n_candidate_roots alone is unreliable at small scale: two
    # of generate_roots's marginal features (n_scc, max_scc_size) are floored
    # integers with heavy ties at their minimum (pilot_bin_shares's own docstring),
    # so a too-small pilot pool can report a spuriously-zero bin share purely from
    # sampling noise, and generate_roots's bin cap (ceil(n_target * share * (1 +
    # BIN_TOLERANCE))) then locks that bin at capacity 0 forever -- measured directly
    # by this module's own test suite hitting generate_roots's HARD_ABANDON path at
    # n_candidate_roots as high as 200 with a matching-size pilot pool.
    # `tests/test_generator.py` decouples the two for exactly this reason (its shared
    # pilot pool is a fixed 100 regardless of the generate_roots target under test);
    # this module follows the same convention with a larger floor (300, not 100 --
    # still measurably tighter on `bin_full` deadlocks at n_candidate_roots in the low
    # hundreds) rather than tying pilot-pool size to the caller's candidate count.
    pilot_pool_size = max(300, n_candidate_roots)
    pilot_pool = generator.build_pilot_pool(_derive_seed(seed, "pilot"), pilot_pool_size)
    bin_edges = generator.pilot_bin_edges(pilot_pool)
    bin_shares = generator.pilot_bin_shares(pilot_pool, bin_edges)
    pilot_pool_hash = generator.pilot_pool_hash(pilot_pool)

    scalers = descriptors.fit_scalers(pilot_pool)
    pilot_descriptors = np.array([descriptors.descriptor(fsm, scalers) for fsm in pilot_pool], dtype=object)
    # `compute_d_near` and `nn_percentiles` both scan the same pilot descriptors --
    # `compute_d_near` literally returns `nn_percentiles(...)["p5"]` internally, so
    # this pays for that scan twice. Called as two named, separately-documented
    # functions anyway (rather than reusing one's numeric result under the other's
    # name) because both are named explicitly in this module's brief and both values
    # (D_NEAR itself, and the full p5/p50/p95 the manifest also publishes) matter --
    # the pilot pool is small enough (see pilot_pool_size above) that the repeated
    # O(n^2) scan costs milliseconds, not a real budget concern.
    d_near = descriptors.compute_d_near(pilot_descriptors)
    pilot_percentiles = descriptors.nn_percentiles(pilot_descriptors)

    gen_result = generator.generate_roots(
        _derive_seed(seed, "roots"), n_candidate_roots, bin_edges, bin_shares, pilot_pool_hash=pilot_pool_hash
    )

    # Dedup defensively by fsm_hash (generate_roots does not guarantee distinctness
    # across strata a priori, though collisions are not expected in practice), then
    # fix a canonical, content-derived processing order -- never generation order,
    # which is an implementation detail of generate_roots's internal RNG walk.
    roots_by_hash: dict[str, generator.Root] = {}
    for root in gen_result.roots:
        roots_by_hash.setdefault(identity.fsm_hash(root.fsm), root)

    rejection_counts: Counter[str] = Counter()
    certified: dict[str, RootSpecs] = {}
    for fsm_hash in sorted(roots_by_hash):
        rng = random.Random(_derive_seed(seed, "specs", fsm_hash))
        root_specs, reason = specs_module._build_specs_for_root_with_reason(roots_by_hash[fsm_hash], rng)
        if root_specs is None:
            rejection_counts[f"specs:{reason}"] += 1
            continue
        certified[fsm_hash] = root_specs

    # Descriptors, clustering, and C1-int eligibility over *certified* roots -- no
    # cohort exists yet, and none of this touches census.build_cohort (module
    # docstring: this is what makes selecting before cohort-building cheap).
    certified_hashes = sorted(certified)
    descriptor_by_hash = {h: descriptors.descriptor(certified[h].fsm, scalers) for h in certified_hashes}
    certified_descriptors = np.array([descriptor_by_hash[h] for h in certified_hashes], dtype=object)
    cluster_ids = descriptors.near_cluster_ids(certified_descriptors, certified_hashes, d_near)
    cluster_id_by_hash = dict(zip(certified_hashes, cluster_ids, strict=True))
    c1int_eligible_hashes = [h for h in certified_hashes if _c1int_eligible(certified[h])]

    free_heldout_target = heldout_roots - registry_target

    kept_root_specs: dict[str, RootSpecs] = {}
    kept_cohorts: dict[str, dict[tuple[int, str], tuple[census.Pair, ...] | None]] = {}
    splits: dict[str, str] = {}

    def _fill_pool(candidate_hashes: list[str], target: int, split_label: str, shape: str, reason: str) -> tuple[list[str], list[str]]:
        """Rank `candidate_hashes` by diversity (`_rank_all`) and walk that ranking in
        order, building `shape`-shaped cohorts one candidate at a time, keeping every
        one that clears `MIN_COHORTS_PER_ROOT` until `target` are kept or the ranking
        is exhausted. Returns `(kept, tried)` -- `tried` is every candidate actually
        cohort-tested (kept or not), which the caller removes (whole clusters) from
        the pool the next selection step draws from, regardless of pass/fail (module
        docstring: a candidate this module has already spent a cohort-build on is
        never revisited at a different shape for a different split -- simpler, and
        avoids double-charging the one expensive operation this redesign exists to
        bound).
        """
        ranking = _rank_all(descriptor_by_hash, candidate_hashes)
        kept: list[str] = []
        tried: list[str] = []
        for fsm_hash in ranking:
            if len(kept) >= target:
                break
            tried.append(fsm_hash)
            root_specs = certified[fsm_hash]
            cohort_map = _build_cohorts_for_split(seed, root_specs, shape)
            if _count_ok(cohort_map) >= MIN_COHORTS_PER_ROOT:
                kept.append(fsm_hash)
                kept_root_specs[fsm_hash] = root_specs
                kept_cohorts[fsm_hash] = cohort_map
                splits[fsm_hash] = split_label
            else:
                rejection_counts[f"cohorts:below_min_{reason}"] += 1
        return kept, tried

    def _sizing_context(pool_name: str, tried: int, kept: int, target: int) -> str:
        return (
            f"build: {pool_name} pool exhausted its ranked candidates after trying {tried} (kept {kept}/{target}); "
            f"n_candidate_roots={n_candidate_roots}, generated={len(gen_result.roots)}, certified={len(certified)}, "
            f"c1int_eligible={len(c1int_eligible_hashes)}. Raise n_candidate_roots and retry -- the target is "
            "never silently reduced."
        )

    registry_kept, registry_tried = _fill_pool(c1int_eligible_hashes, registry_target, "test_structural", "eval", "registry")
    if len(registry_kept) < registry_target:
        raise RuntimeError(_sizing_context("registry", len(registry_tried), len(registry_kept), registry_target))
    remaining_hashes = _remove_clusters(certified_hashes, registry_tried, cluster_id_by_hash)

    if free_heldout_target:
        free_kept, free_tried = _fill_pool(remaining_hashes, free_heldout_target, "test_structural", "eval", "free_heldout")
        if len(free_kept) < free_heldout_target:
            raise RuntimeError(_sizing_context("free held-out", len(free_tried), len(free_kept), free_heldout_target))
        remaining_hashes = _remove_clusters(remaining_hashes, free_tried, cluster_id_by_hash)
    else:
        free_kept, free_tried = [], []

    train_kept, train_tried = _fill_pool(remaining_hashes, train_roots, "train", "train", "train")
    if len(train_kept) < train_roots:
        raise RuntimeError(_sizing_context("train", len(train_tried), len(train_kept), train_roots))

    # R6 sanity check: by construction (_remove_clusters ran after every selection
    # step above, over *every* tried candidate, kept or not), no near_cluster_id can
    # appear on both sides -- this is a defensive assertion of that invariant, not a
    # recovery path. Per the coordinator's own instruction, a violation is reported,
    # never silently patched by moving a root between splits.
    heldout_clusters = {cluster_id_by_hash[h] for h in registry_kept + free_kept}
    train_clusters = {cluster_id_by_hash[h] for h in train_kept}
    if heldout_clusters & train_clusters:
        raise RuntimeError(
            f"build: R6 violated -- near_cluster_id(s) {heldout_clusters & train_clusters} appear on both the "
            "held-out and train side; refusing to move a root between splits to fix it."
        )

    n_train = len(train_kept)
    n_registry = len(registry_kept)
    n_free_heldout = len(free_kept)
    n_heldout = n_registry + n_free_heldout

    tier_realized: Counter[str] = Counter()
    tier_possible: Counter[str] = Counter()
    for cohort_map in kept_cohorts.values():
        for (_spec_index, tier), pairs in cohort_map.items():
            tier_possible[tier] += 1
            if pairs is not None:
                tier_realized[tier] += 1
    tier_shares = {tier: (tier_realized[tier] / tier_possible[tier] if tier_possible[tier] else 0.0) for tier in _TIERS}
    low_tiers = {tier: share for tier, share in tier_shares.items() if share < MIN_TIER_SHARE}
    if low_tiers:
        raise RuntimeError(
            f"build: MIN_TIER_SHARE={MIN_TIER_SHARE} violated: {low_tiers} "
            f"(realized={dict(tier_realized)}, possible={dict(tier_possible)}) -- refusing to publish a corpus "
            "with an unstated, structural tier imbalance."
        )

    all_pairs: list[census.Pair] = []
    for fsm_hash in sorted(kept_cohorts):
        for spec_index, tier in sorted(kept_cohorts[fsm_hash]):
            pairs = kept_cohorts[fsm_hash][(spec_index, tier)]
            if pairs is not None:
                all_pairs.extend(pairs)
    all_pairs.sort(key=lambda p: (p.fsm_hash, p.spec_id, p.tier, p.horizon, p.positive, p.negative))

    # Registry-designated roots first, free roots after: every one of the former is
    # already confirmed C1-int-eligible (`_c1int_eligible`, a pure function of
    # root_specs alone -- `build_registry`'s own `build_quadruple` call reproduces the
    # identical result), so `build_registry` -- which stops as soon as it reaches
    # `target`, in list order -- exhausts them before ever looking at a free root,
    # guaranteeing the registry is made of exactly this module's own diversity-selected
    # registry pool, never an incidental free-pool substitute.
    heldout_root_specs = [kept_root_specs[h] for h in sorted(registry_kept)] + [
        kept_root_specs[h] for h in sorted(free_kept)
    ]
    registry = intervention.build_registry(heldout_root_specs, target=registry_target)

    respond_k_histogram: Counter[int] = Counter()
    for root_specs in kept_root_specs.values():
        for role in _ROLES:
            for prop in root_specs.specs[role].properties:
                if isinstance(prop, RespondWithin):
                    respond_k_histogram[prop.k] += 1

    manifest: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "generator_version": _GENERATOR_VERSION,
        "git_commit": _git_commit(),
        "seed": seed,
        "seed_derivation": {
            "pilot_pool_seed": _derive_seed(seed, "pilot"),
            "candidate_roots_seed": _derive_seed(seed, "roots"),
            "formula": (
                "int(sha256(f'{seed}|' + '|'.join(parts)).hexdigest(), 16) % 2**63; parts = ('pilot',) for the "
                "pilot pool, ('roots',) for generate_roots, ('specs', fsm_hash) per root's spec-certification "
                "rng, ('cohort', fsm_hash, str(spec_index), tier, split) per cohort's pair-draw rng"
            ),
        },
        "vocabulary": {"events": list(EVENTS), "atomic_props": list(ATOMIC_PROPS)},
        "bounds": {
            "max_states": MAX_STATES,
            "t_max": T_MAX,
            "k_max": K_MAX_V2,
            "m_max": M_MAX,
            "p_min": P_MIN,
            "p_max": P_MAX,
            "respond_k_min": specs_module.RESPOND_K_MIN,
            "respond_k_max": specs_module.RESPOND_K_MAX,
            "gadget_min_states": generator.GADGET_MIN_STATES,
            "strata": list(range(generator.GADGET_MIN_STATES, MAX_STATES + 1)),
            "horizons": list(specs_module.HORIZONS),
            "horizons_t3": list(census.HORIZONS_T3),
        },
        "canonicalisation": identity.canonicalisation_provenance(),
        "descriptor_provenance": descriptors.descriptor_provenance(scalers),
        "d_near": d_near,
        "pilot_nn_percentiles": pilot_percentiles,
        "pilot_pool_hash": pilot_pool_hash,
        "pilot_pool_size": len(pilot_pool),
        "quotas": {
            "n_candidate_roots_requested": n_candidate_roots,
            "roots_generated": len(gen_result.roots),
            "generate_roots_attempts": gen_result.attempts,
            "generate_roots_acceptance_rate": gen_result.acceptance_rate,
            "generate_roots_rejection_counts": dict(sorted(gen_result.rejection_counts.items())),
            "generate_roots_bin_counts": {name: list(counts) for name, counts in sorted(gen_result.bin_counts.items())},
            "specs_certified": len(certified),
            "c1int_eligible": len(c1int_eligible_hashes),
            "rejection_counts": dict(sorted(rejection_counts.items())),
            "train_roots_target": train_roots,
            "heldout_roots_target": heldout_roots,
            "registry_target": registry_target,
            "free_heldout_target": free_heldout_target,
            "registry_pool_tried": len(registry_tried),
            "registry_pool_kept": len(registry_kept),
            "free_heldout_pool_tried": len(free_tried),
            "free_heldout_pool_kept": len(free_kept),
            "train_pool_tried": len(train_tried),
            "train_pool_kept": len(train_kept),
            "train_roots_realized": n_train,
            "heldout_roots_realized": n_heldout,
            "registry_roots_realized": n_registry,
            "free_heldout_roots_realized": n_free_heldout,
        },
        "tier_floor": {
            "min_tier_share": MIN_TIER_SHARE,
            "min_cohorts_per_root": MIN_COHORTS_PER_ROOT,
            "realized_counts": dict(tier_realized),
            "possible_counts": dict(tier_possible),
            "shares": tier_shares,
        },
        "near_cluster_assignment": {
            h: {"near_cluster_id": cluster_id_by_hash[h], "split": splits[h]} for h in sorted(splits)
        },
        "spec_provenance_by_role": {
            h: {role: identity.planning_hash(kept_root_specs[h].specs[role]) for role in _ROLES}
            for h in sorted(kept_root_specs)
        },
        "respond_within_deadline_histogram": dict(sorted(respond_k_histogram.items())),
        "registry": {"target": registry_target, "realized": len(registry)},
        "exact_search_provenance": {
            "algorithm": (
                "layered product-automaton search over (step, fsm_state, monitor_state): Dijkstra with 0/1 edge "
                "costs for search.min_hamming_repair (C4 d_opt), binary search on the earliest feasible Reach "
                "deadline for search.shortest_goal_plan (C6 len_opt) -- no separate runtime-queryable version, "
                "unchanged since Rock 1"
            ),
        },
        "declared_divergences_from_protocol": [
            {
                "id": "D4",
                "divergence": "corpus strata restricted to 7..10 states, not PROTOCOL.md's 4..10",
                "reason": (
                    "the certified-goal gadget (generator.GADGET_MIN_STATES=7) cannot be built below 7 states -- "
                    "measured gadget rate is 0.0% for strata 4..6 and 43.6-49.6% for 7..10 "
                    "(generator.generate_roots's own docstring)"
                ),
            },
            {
                "id": "D5",
                "divergence": f"roots accepted with >= {MIN_COHORTS_PER_ROOT}/9 cohorts, not 9/9",
                "reason": (
                    "measured per-tier cohort pass rates are highly unequal (T1~94%, T2~69%, T3~21%) -- requiring "
                    f"all 9 would reject nearly every root on T3 alone; MIN_TIER_SHARE={MIN_TIER_SHARE} keeps that "
                    f"unevenness from silently starving one tier corpus-wide -- this build's realized shares: {tier_shares}"
                ),
            },
            {
                "id": "D6",
                "divergence": "T3 cohorts drawn only at horizons {22, 30}, excluding 14",
                "reason": "census.HORIZONS_T3 -- horizon 14 leaves T3 too structurally thin to fill a 16/8-pair cohort",
            },
            {
                "id": "respond_within_deadline_distribution",
                "divergence": "realized RespondWithin deadline (k) distribution is not asserted uniform over PROTOCOL.md:191's declared 4..10 domain",
                "reason": f"realized histogram over this build's kept roots: {dict(sorted(respond_k_histogram.items()))}",
            },
            {
                "id": "c1int_conditioned_heldout",
                "divergence": (
                    "the held-out population is not a single split-blind diversity draw: "
                    f"{registry_target} of its {heldout_roots} roots (the registry sub-pool) are additionally "
                    "required to be C1-int eligible (intervention.build_quadruple succeeds at some horizon) -- "
                    "the other roots (train, and the free held-out sub-pool) carry no such requirement"
                ),
                "reason": (
                    "measured independently (coordinator audit: 1365 candidate roots -> 254 certified -> 30 "
                    "C1-int-eligible, ~12%) and confirmed by this build "
                    f"({len(c1int_eligible_hashes)}/{len(certified)} certified roots, "
                    f"{(len(c1int_eligible_hashes) / len(certified)) if certified else 0.0:.3f}): a split-blind "
                    "diversity draw of the held-out population would supply nowhere near "
                    f"{registry_target} C1-int-eligible rows by chance. Has no bearing on C1-C5, which never "
                    "read the registry."
                ),
            },
        ],
    }

    roots = tuple(kept_root_specs[h] for h in sorted(kept_root_specs))
    corpus = Corpus(roots=roots, cohorts=tuple(all_pairs), registry=registry, splits=dict(splits), manifest=manifest)
    write_corpus(corpus, out_dir)
    return corpus


def _serialize_fsm(fsm: FSM) -> dict[str, object]:
    """Canonical, sorted, JSON-safe encoding of one FSM: no absolute path, date, or
    `id()` -- only the dynamics and labelling `identity.fsm_hash` itself is a function
    of. `json.dumps(..., sort_keys=True)` re-sorts these dicts' string keys again on
    write; the explicit `sorted(...)` here documents that the *content* (not just the
    JSON encoding) is order-independent.
    """
    return {
        "n_states": fsm.n_states,
        "initial": fsm.initial,
        "transitions": {f"{state}|{event}": target for (state, event), target in sorted(fsm.transitions.items())},
        "labels": {str(state): sorted(props) for state, props in sorted(fsm.labels.items())},
    }


def _serialize_spec(spec: Spec) -> dict[str, object]:
    """A spec's content, identified by its own `spec_id`/`safety_hash` -- never by
    `"A"`/`"B"`/`"C"` (module docstring: role is provenance-only, recorded solely in
    `manifest.json`'s `spec_provenance_by_role`).
    """
    return {
        "spec_id": identity.planning_hash(spec),
        "safety_hash": identity.safety_hash(spec),
        "fsm_hash": identity.fsm_hash(spec.fsm),
        "property_ids": sorted(prop.id() for prop in spec.properties),
        "goal_id": spec.goal.id() if spec.goal is not None else None,
    }


def _pair_hash(pair: census.Pair) -> str:
    key = f"{pair.fsm_hash}|{pair.spec_id}|{pair.tier}|{pair.horizon}|{','.join(pair.positive)}|{','.join(pair.negative)}"
    return hashlib.sha256(key.encode()).hexdigest()


def _serialize_pair(pair: census.Pair, split: str) -> dict[str, object]:
    """A pair's content for L3, `role` field dropped (module docstring: never exposed
    past provenance). `split` is looked up by the caller (`write_corpus`, via
    `corpus.splits[pair.fsm_hash]`) and stamped on every pair explicitly -- L3 needs
    to know which arm a pair belongs to, that is the entire point of materializing a
    split at all, unlike `role`, which is provenance about *how the spec was produced*.
    """
    return {
        "pair_hash": _pair_hash(pair),
        "fsm_hash": pair.fsm_hash,
        "spec_id": pair.spec_id,
        "tier": pair.tier,
        "horizon": pair.horizon,
        "witness_index": pair.witness_index,
        "positive": list(pair.positive),
        "negative": list(pair.negative),
        "split": split,
    }


def _serialize_quadruple(quadruple: intervention.InterventionQuadruple) -> dict[str, object]:
    return {
        "fsm_hash": quadruple.fsm_hash,
        "horizon": quadruple.horizon,
        "spec_a": _serialize_spec(quadruple.spec_a),
        "spec_b": _serialize_spec(quadruple.spec_b),
        "x": list(quadruple.x),
        "y": list(quadruple.y),
    }


def _dump(payload: object) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, separators=(",", ": ")) + "\n"


def write_corpus(corpus: Corpus, out_dir: Path) -> dict[str, str]:
    """Materialize `corpus` under `out_dir`: `roots.json`, `specs.json`, `pairs.json`,
    `registry.json`, then `manifest.json` last (see module docstring for why last).
    Returns `{str(path): sha256_hexdigest}` for all five files -- a Python return
    value, so the absolute paths in it are fine; nothing inside any *file* is an
    absolute path (`manifest.json`'s own `materialized_file_hashes` field uses bare
    filenames, the only thing that stays valid if `out_dir` is ever moved).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    roots_payload = [
        {"fsm_hash": root_specs.fsm_hash, "split": corpus.splits[root_specs.fsm_hash], **_serialize_fsm(root_specs.fsm)}
        for root_specs in corpus.roots
    ]
    specs_payload = [
        _serialize_spec(root_specs.specs[role]) for root_specs in corpus.roots for role in _ROLES
    ]
    pairs_payload = [_serialize_pair(pair, corpus.splits[pair.fsm_hash]) for pair in corpus.cohorts]
    registry_payload = [_serialize_quadruple(quadruple) for quadruple in corpus.registry]

    file_hashes: dict[str, str] = {}
    file_hashes_by_name: dict[str, str] = {}
    for filename, payload in zip(
        _DATA_FILENAMES, (roots_payload, specs_payload, pairs_payload, registry_payload), strict=True
    ):
        text = _dump(payload)
        path = out_dir / filename
        path.write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        file_hashes[str(path)] = digest
        file_hashes_by_name[filename] = digest

    manifest_payload = dict(corpus.manifest)
    manifest_payload["materialized_file_hashes"] = dict(sorted(file_hashes_by_name.items()))
    manifest_text = _dump(manifest_payload)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest_text)
    file_hashes[str(manifest_path)] = hashlib.sha256(manifest_text.encode()).hexdigest()

    return file_hashes
