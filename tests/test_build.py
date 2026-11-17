"""Tests for `constrained_trace_ebm.build` (PLAN.md Rock 2, étape 8/9).

Exercises `build`/`write_corpus` at deliberately reduced scale -- `n_candidate_roots`
in the hundreds and `train_roots`/`heldout_roots`/`registry_target` well below the real
120/60/30 -- so the suite runs in a few minutes rather than the hours a naive
build-cohorts-for-every-candidate approach would take at real scale (see `build.py`'s
own module docstring: this module *selects* a diverse, cluster-atomic, C1-int-eligible-
where-needed working pool first, over cheap certified-but-cohort-untested roots, and
only ever builds `census.Pair` cohorts -- the expensive step -- for roots the selection
actually needs). `train_roots`/`heldout_roots`/`registry_target` are passed explicitly
to every `build()` call below rather than left at their 120/60/30 defaults, exactly so
these tests can hit their own targets without needing thousands of candidate roots.

The one shared, expensive fixture (`two_builds`) runs the full pipeline exactly twice
for this whole file (the minimum the reproducibility test needs, and the coordinator's
own central test for this step); every other content-checking test reads its output
rather than building again. The three loud-failure tests each need their own dedicated
`build()` call, since each depends on a specific way of *not* reaching a normal corpus.

All seeds are fixed literals -- no unseeded randomness anywhere in this repo (see
`tests/test_identity.py`/`tests/test_generator.py`'s same convention).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from constrained_trace_ebm import build

# PROTOCOL/gate note: every test in this file depends on a module-scoped fixture
# that rebuilds a corpus, so the `slow` marker has to sit at module level -- marking
# individual tests would leave the fixture firing anyway. `pytest` still runs this
# file by default; `pytest -m "not slow"` is the opt-out for the edit/test loop.
pytestmark = pytest.mark.slow

_SEED = 20260808

# The coordinator's own reduced-scale parameters for this step's central
# reproducibility test: comfortably below the real 120/60/30 so the pipeline's
# select-then-build-cohorts design (module docstring) keeps this file's wall-clock
# bounded, while still large enough that the C1-int-eligible subset of certified
# roots (~12% measured independently) can supply registry_target=5 registry rows.
_N_CANDIDATES = 800  # 200 before 1.a: non-private labels certify about 1 root in 3 (jalon 1 journal)
_TRAIN_ROOTS = 20
_HELDOUT_ROOTS = 10
_REGISTRY_TARGET = 5

_DATA_FILENAMES = ("roots.json", "specs.json", "pairs.json", "registry.json", "manifest.json")


@pytest.fixture(scope="module")
def two_builds(tmp_path_factory: pytest.TempPathFactory):
    """Two independent `build()` calls, identical seed and parameters, into two
    separate clean directories -- shared by the reproducibility test and every
    content test below, so the (expensive) pipeline runs exactly twice for this whole
    file rather than once per test.
    """
    dir_a = tmp_path_factory.mktemp("corpus_a")
    dir_b = tmp_path_factory.mktemp("corpus_b")
    corpus_a = build.build(
        _SEED,
        dir_a,
        n_candidate_roots=_N_CANDIDATES,
        train_roots=_TRAIN_ROOTS,
        heldout_roots=_HELDOUT_ROOTS,
        registry_target=_REGISTRY_TARGET,
    )
    corpus_b = build.build(
        _SEED,
        dir_b,
        n_candidate_roots=_N_CANDIDATES,
        train_roots=_TRAIN_ROOTS,
        heldout_roots=_HELDOUT_ROOTS,
        registry_target=_REGISTRY_TARGET,
    )
    return dir_a, corpus_a, dir_b, corpus_b


def test_two_builds_from_a_clean_directory_produce_identical_file_hashes(two_builds) -> None:
    """THE test of this module (task brief): two `build()` calls from the same seed,
    into two separate clean directories, must produce byte-identical files. Anything
    that leaked a hidden state, a dict-iteration order, an `id()`, a wall-clock date,
    or an out-of-order RNG draw would show up here as a hash mismatch.
    """
    dir_a, _, dir_b, _ = two_builds
    for name in _DATA_FILENAMES:
        hash_a = hashlib.sha256((dir_a / name).read_bytes()).hexdigest()
        hash_b = hashlib.sha256((dir_b / name).read_bytes()).hexdigest()
        assert hash_a == hash_b, f"{name} differs between two builds of the same seed"


def test_role_never_appears_in_a_data_file(two_builds) -> None:
    """`specs.py`/`census.py`'s own module docstrings: the A/B/C role is provenance
    only and must never be encoded in a file destined for L3 -- only
    `manifest.json`'s `spec_provenance_by_role` is allowed to carry it.
    """
    dir_a, _, _, _ = two_builds
    for name in ("roots.json", "specs.json", "pairs.json", "registry.json"):
        text = (dir_a / name).read_text()
        assert '"role"' not in text, f"{name} must never carry a role field"

    manifest = json.loads((dir_a / "manifest.json").read_text())
    provenance = manifest["spec_provenance_by_role"]
    assert provenance
    for roles in provenance.values():
        assert set(roles) == {"A", "B", "C"}


def test_no_pair_crosses_train_and_heldout_from_the_same_root(two_builds) -> None:
    """R6: the split unit is the FSM root, atomic -- every pair sharing an `fsm_hash`
    must land in exactly one split, checked both on the in-memory `Corpus` and on the
    actual materialized `pairs.json` (a serialization bug could reintroduce a leak
    that the in-memory object never had).
    """
    dir_a, corpus_a, _, _ = two_builds

    splits_by_hash: dict[str, set[str]] = {}
    for pair in corpus_a.cohorts:
        splits_by_hash.setdefault(pair.fsm_hash, set()).add(corpus_a.splits[pair.fsm_hash])
    assert splits_by_hash
    assert all(len(s) == 1 for s in splits_by_hash.values())

    pairs = json.loads((dir_a / "pairs.json").read_text())
    file_splits_by_hash: dict[str, set[str]] = {}
    for pair in pairs:
        file_splits_by_hash.setdefault(pair["fsm_hash"], set()).add(pair["split"])
    assert all(len(s) == 1 for s in file_splits_by_hash.values())


def test_manifest_has_every_required_key_and_no_empty_values(two_builds) -> None:
    """PROTOCOL.md §1.9's manifest checklist, plus the task's "no empty value"
    contract. Checked against the structural/config keys that are always populated
    regardless of how a particular reduced-scale build happened to land --
    diagnostic sub-counters that can legitimately be zero on a lucky run (e.g. a
    rejection reason nobody actually hit) are not asserted individually non-empty.
    """
    dir_a, _, _, _ = two_builds
    manifest = json.loads((dir_a / "manifest.json").read_text())

    required_keys = {
        "schema_version",
        "generator_version",
        "git_commit",
        "seed",
        "seed_derivation",
        "vocabulary",
        "bounds",
        "canonicalisation",
        "descriptor_provenance",
        "d_near",
        "pilot_nn_percentiles",
        "pilot_pool_hash",
        "pilot_pool_size",
        "quotas",
        "tier_floor",
        "near_cluster_assignment",
        "spec_provenance_by_role",
        "respond_within_deadline_histogram",
        "registry",
        "exact_search_provenance",
        "declared_divergences_from_protocol",
        "materialized_file_hashes",
    }
    assert required_keys <= manifest.keys()

    for key in required_keys:
        value = manifest[key]
        assert value not in (None, "", [], {}), f"manifest[{key!r}] is empty"

    assert len(manifest["declared_divergences_from_protocol"]) == 5
    for divergence in manifest["declared_divergences_from_protocol"]:
        assert divergence["id"] and divergence["divergence"] and divergence["reason"]
    assert any(d["id"] == "c1int_conditioned_heldout" for d in manifest["declared_divergences_from_protocol"])

    assert set(manifest["materialized_file_hashes"]) == {"roots.json", "specs.json", "pairs.json", "registry.json"}
    for digest in manifest["materialized_file_hashes"].values():
        assert len(digest) == 64  # sha256 hex digest


def test_registry_rows_share_fsm_and_differ_only_in_spec_id(two_builds) -> None:
    """A cheap echo of `intervention.audit_quadruple`'s points 1/2 against the
    *materialized* `registry.json`, not just the in-memory `InterventionQuadruple`s --
    this is what would catch a serialization bug `write_corpus` alone could introduce.
    """
    dir_a, _, _, _ = two_builds
    registry = json.loads((dir_a / "registry.json").read_text())
    assert len(registry) == _REGISTRY_TARGET
    for row in registry:
        assert row["spec_a"]["fsm_hash"] == row["spec_b"]["fsm_hash"] == row["fsm_hash"]
        assert row["spec_a"]["spec_id"] != row["spec_b"]["spec_id"]
        assert row["x"] and row["y"]


def test_fewer_candidate_roots_than_requested_fails_loudly(tmp_path: Path) -> None:
    """`n_candidate_roots` far too small for even the registry pool's C1-int-eligible
    subset to ever reach `registry_target` -- mathematically near-certain to exhaust
    the ranking (a handful of candidates can supply at most a handful of certified,
    C1-int-eligible roots), so this is a fast, deterministic trigger of the module's
    first loud-failure check, never a matter of luck.
    """
    with pytest.raises(RuntimeError, match="exhausted its ranked candidates"):
        build.build(
            _SEED,
            tmp_path,
            n_candidate_roots=5,
            train_roots=_TRAIN_ROOTS,
            heldout_roots=_HELDOUT_ROOTS,
            registry_target=_REGISTRY_TARGET,
        )


def test_registry_target_unreachable_fails_loudly(tmp_path: Path) -> None:
    """`registry_target=30` requested from only `n_candidate_roots=20` -- fewer
    candidates than the target itself, so `certified <= 20 < 30` makes 30 C1-int-
    eligible roots mathematically impossible regardless of the measured eligibility
    rate (which varies by seed/scale -- deliberately not relied on here, unlike an
    earlier version of this test). This exhausts the registry pool's own
    ranked-candidate walk (`_fill_pool`) well before `intervention.build_registry` is
    ever called: this module's own selection already guarantees every root it
    eventually hands to `build_registry` is eligible, which is exactly why
    `build_registry`'s own `RegistryTooSmallError` is no longer the right exception to
    expect here (module docstring: that error "should only ever fire from a genuine
    bug, not from ordinary bad luck" once this module's own registry selection is in
    place).
    """
    with pytest.raises(RuntimeError, match="registry pool exhausted"):
        build.build(
            _SEED,
            tmp_path,
            n_candidate_roots=20,
            train_roots=4,
            heldout_roots=30,
            registry_target=30,
        )


def test_tier_share_floor_fails_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`MIN_TIER_SHARE` raised to a level no real corpus tier realistically clears
    (99%, against a measured real T3 rate of ~21%) -- a deterministic trigger of the
    anti-bias floor that does not depend on which tier a small, luck-sensitive run
    happens to under-fill. Small `train_roots`/`heldout_roots` (4/4) are enough: the
    tier check fires regardless of scale once `MIN_TIER_SHARE` is unreachable.
    """
    monkeypatch.setattr(build, "MIN_TIER_SHARE", 0.99)
    with pytest.raises(RuntimeError, match="MIN_TIER_SHARE"):
        build.build(
            _SEED,
            tmp_path,
            n_candidate_roots=400,  # 60 before 1.a (jalon 1 journal)
            train_roots=4,
            heldout_roots=4,
            registry_target=2,
        )


def test_write_corpus_returns_one_hash_per_materialized_file(two_builds) -> None:
    """`write_corpus`'s own return contract: one sha256 hex digest per file it wrote,
    keyed by that file's path. Re-invoking it on an already-built `Corpus`/`out_dir`
    is idempotent (same content in, same content out), so this is cheap: no new
    corpus generation, only re-serialization.
    """
    dir_a, corpus_a, _, _ = two_builds
    file_hashes = build.write_corpus(corpus_a, dir_a)
    assert len(file_hashes) == 5
    for path_str, digest in file_hashes.items():
        assert Path(path_str).read_bytes()
        assert len(digest) == 64
