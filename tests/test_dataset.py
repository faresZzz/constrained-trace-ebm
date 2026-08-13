"""Tests for `constrained_trace_ebm.dataset` -- the read side of the frozen
`data/corpus_v2/` corpus, `build.write_corpus`'s exact inverse (see
`dataset.py`'s own module docstring for the safety net every record goes
through).

Tests 1-4 load the real, frozen corpus and check it against the counts
`build.py`'s manifest itself committed to when the corpus was built; they
share one `real_corpus` fixture (`scope="module"`) so `load_corpus` -- a
couple of seconds, dominated by 540 BLISS canonicalisations inside the
per-spec hash re-verification -- pays for itself exactly once for this whole
file, the same convention `tests/test_build.py`'s `two_builds` fixture uses.
Tests 5-6 exercise the safety net itself against deliberately malformed
input: a byte-tampered copy of the real corpus, and a table of malformed
property id strings fed straight to the parser (the same "call the module's
own private helper directly" convention `tests/test_census.py`/
`tests/test_generator.py` already use for their internal functions).
"""

from __future__ import annotations

import shutil
import time
from collections import Counter
from pathlib import Path

import pytest

from constrained_trace_ebm import dataset, identity, oracle
from constrained_trace_ebm.fsm import ATOMIC_PROPS, EVENTS, Trace
from constrained_trace_ebm.validate import ValidationError

_REAL_CORPUS_DIR = Path("data/corpus_v2")
_DATA_FILENAMES = ("manifest.json", "roots.json", "specs.json", "pairs.json", "registry.json")


@pytest.fixture(scope="module")
def real_corpus() -> dataset.FrozenCorpus:
    """The real frozen corpus, loaded (and fully hash-verified) once."""
    return dataset.load_corpus(_REAL_CORPUS_DIR)


# ---------------------------------------------------------------------------
# 1-2: the frozen corpus's own committed counts (PROTOCOL.md, manifest.json).
# ---------------------------------------------------------------------------


def test_full_load_counts(real_corpus: dataset.FrozenCorpus) -> None:
    assert len(real_corpus.roots) == 180
    assert len(real_corpus.specs) == 540
    assert len(real_corpus.pairs) == 36112
    assert len(real_corpus.registry) == 30


def test_split_counts(real_corpus: dataset.FrozenCorpus) -> None:
    root_splits = Counter(root.split for root in real_corpus.roots.values())
    assert dict(root_splits) == {"train": 120, "test_structural": 60}

    pair_splits = Counter(pair.split for pair in real_corpus.pairs)
    assert dict(pair_splits) == {"train": 28832, "test_structural": 7280}


def test_pairs_for_split_matches_manual_filter(real_corpus: dataset.FrozenCorpus) -> None:
    train_pairs = real_corpus.pairs_for_split("train")
    assert len(train_pairs) == 28832
    assert train_pairs == tuple(pair for pair in real_corpus.pairs if pair.split == "train")


# ---------------------------------------------------------------------------
# 3: identity round-trip for every one of the 540 specs -- independently
# re-derived here, not merely trusted from load_corpus not having raised.
# ---------------------------------------------------------------------------


def test_every_spec_identity_round_trips(real_corpus: dataset.FrozenCorpus) -> None:
    t0 = time.time()
    for spec_id, record in real_corpus.specs.items():
        assert identity.fsm_hash(record.spec.fsm) == record.fsm_hash
        assert identity.safety_hash(record.spec) == record.safety_hash
        assert identity.planning_hash(record.spec) == spec_id
        assert identity.planning_hash(record.spec) == record.spec_id
    elapsed = time.time() - t0
    assert elapsed < 60, f"540-spec identity round-trip took {elapsed:.1f}s -- investigate before loosening this"


# ---------------------------------------------------------------------------
# 4: every pair is a genuine, oracle-checked Hamming-1 witness under its own
# reconstructed Spec -- the real proof the loader reconstructed the right
# specs, not just well-formed ones. Full 36112 pairs (measured ~5s locally).
# ---------------------------------------------------------------------------


def test_every_pair_is_a_genuine_hamming1_witness(real_corpus: dataset.FrozenCorpus) -> None:
    t0 = time.time()
    for pair in real_corpus.pairs:
        assert oracle.check(pair.spec, Trace(events=pair.positive)).valid is True, pair.pair_hash
        assert oracle.check(pair.spec, Trace(events=pair.negative)).valid is False, pair.pair_hash
        assert len(pair.positive) == len(pair.negative)
        hamming = sum(1 for a, b in zip(pair.positive, pair.negative) if a != b)
        assert hamming == 1, pair.pair_hash
    elapsed = time.time() - t0
    assert elapsed < 120, f"36112-pair oracle check took {elapsed:.1f}s -- investigate before loosening this"


# ---------------------------------------------------------------------------
# 5: a corrupted materialized file is caught by the sha256 safety net.
# ---------------------------------------------------------------------------


def test_corrupted_file_hash_raises(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for filename in _DATA_FILENAMES:
        shutil.copy(_REAL_CORPUS_DIR / filename, corpus_dir / filename)

    tampered = bytearray((corpus_dir / "roots.json").read_bytes())
    tampered[100] ^= 0xFF  # single-byte flip -- a sha256 mismatch for all practical purposes
    (corpus_dir / "roots.json").write_bytes(bytes(tampered))

    with pytest.raises(ValidationError, match="sha256 mismatch"):
        dataset.load_corpus(corpus_dir)


# ---------------------------------------------------------------------------
# 6: malformed property ids are rejected loudly, one case per raise site in
# dataset._parse_property/_check_atom/_parse_deadline.
# ---------------------------------------------------------------------------

_ATOMIC_PROPS = frozenset(ATOMIC_PROPS)
_EVENTS = frozenset(EVENTS)

_MALFORMED_PROPERTY_IDS = {
    "unknown_prefix": "bogus:foo",
    "next_is_rejected_not_skipped": "next:req0->grant0",
    "never_unknown_atom": "never:not_a_real_prop",
    "reach_missing_deadline_marker": "reach:full",
    "reach_non_numeric_deadline": "reach:full@k=six",
    "respond_missing_arrow": "respond:req0grant0@k=4",
    "respond_unknown_trigger": "respond:bogus_event->grant0@k=4",
    "respond_unknown_response": "respond:req0->bogus_prop@k=4",
    "reserved_separator_inside_atom": "never:grant0->x",
    # Both atoms are individually valid, but out of Never.id()'s own sorted
    # order -- catches exactly the mis-parse this module's safety net exists
    # for: a parser that only checked "same set of atoms" would accept this.
    "non_canonical_atom_order": "never:grant1+grant0",
}


@pytest.mark.parametrize("prop_id", _MALFORMED_PROPERTY_IDS.values(), ids=_MALFORMED_PROPERTY_IDS.keys())
def test_malformed_property_id_raises(prop_id: str) -> None:
    with pytest.raises(ValidationError):
        dataset._parse_property(prop_id, _ATOMIC_PROPS, _EVENTS)


# ---------------------------------------------------------------------------
# 7: PROTOCOL.md §4.7 -- the dev carve-out and the single declared regime.
# The numbers below are the ones §4.7 itself commits to; if the rule or the
# corpus ever changes, this file is where that shows up first.
# ---------------------------------------------------------------------------


def test_tuning_split_counts_match_protocol_4_7(real_corpus: dataset.FrozenCorpus) -> None:
    root_counts = Counter(root.tuning_split for root in real_corpus.roots.values())
    assert dict(root_counts) == {"fit": 88, "dev": 32, "test_structural": 60}

    pair_counts = Counter(pair.tuning_split for pair in real_corpus.pairs)
    assert dict(pair_counts) == {"fit": 21088, "dev": 7744, "test_structural": 7280}

    assert len(real_corpus.roots_for_tuning_split("dev")) == 32
    assert len(real_corpus.pairs_for_tuning_split("dev")) == 7744


def test_dev_is_carved_only_out_of_train(real_corpus: dataset.FrozenCorpus) -> None:
    """The carve-out must be unable to reach the held-out side. Asserted over
    every root rather than by re-deriving the rule, so a future rule that
    happened to touch `test_structural` fails here instead of silently
    shrinking the evaluation split."""
    for root in real_corpus.roots.values():
        if root.split == "test_structural":
            assert root.tuning_split == "test_structural"
        else:
            assert root.split == "train"
            assert root.tuning_split in ("fit", "dev")


def test_dev_is_disjoint_from_test_and_from_the_c1int_cohort(real_corpus: dataset.FrozenCorpus) -> None:
    dev = {root.fsm_hash for root in real_corpus.roots_for_tuning_split("dev")}
    test = {root.fsm_hash for root in real_corpus.roots_for_tuning_split("test_structural")}
    registry = {quadruple.fsm_hash for quadruple in real_corpus.registry}

    assert dev & test == set()
    assert dev & registry == set()
    assert registry <= test, "the C1-int cohort must lie entirely inside the held-out split"


def test_each_dev_root_owns_its_near_cluster(real_corpus: dataset.FrozenCorpus) -> None:
    """PROTOCOL.md §1.8's one-root-per-cluster rule has to survive the carve-out:
    two dev roots sharing a cluster would make the tuning split correlated with
    the fit split through near-duplicate dynamics."""
    assignment = real_corpus.manifest["near_cluster_assignment"]
    dev = real_corpus.roots_for_tuning_split("dev")
    clusters = {assignment[root.fsm_hash]["near_cluster_id"] for root in dev}
    assert len(clusters) == len(dev) == 32


def test_tuning_split_rejects_an_unknown_frozen_label() -> None:
    with pytest.raises(ValidationError, match="unknown frozen split"):
        dataset.tuning_split("0" * 16, "test_family_param")
    with pytest.raises(ValidationError, match="unknown tuning split"):
        dataset.FrozenCorpus({}, {}, {}, (), ()).pairs_for_tuning_split("train")


def test_every_pair_declares_the_matched_regime(real_corpus: dataset.FrozenCorpus) -> None:
    """PROTOCOL.md §4.7: the frozen corpus realises exactly one regime, and it
    does so by construction -- test 4 above is what proves the construction
    (same spec, same horizon, Hamming distance exactly 1, over all 36112)."""
    assert {pair.regime for pair in real_corpus.pairs} == {"matched"}
