"""Rock 2 audit gates (`audit.py`, PLAN.md "Rock 2", PROTOCOL.md §1, §3, §4,
§6.3): the pair coupling contract, split x tier completeness, C1-int/C4/C6
feasibility, the descriptive C3 decoy-balance audit, and the `ctebm data
--audit` exit code.

Kept fast deliberately (PLAN.md ~90s budget): `traces.build_dataset` uses a
small `n_per_tier`; `corpus.build_corpus` uses small `min_train`/
`min_test_structural` everywhere except the one test that needs the real
`MIN_HELDOUT_SPECS=30` floor to actually clear (the CLI "exits 0" test, which
is also the one place the full-scale corpus build cost is paid). At the declared
10-state bound this test is intentionally slow; the full suite measured 42 min.
"""

from __future__ import annotations

import dataclasses
import itertools
import random

import pytest

from constrained_trace_ebm import audit
from constrained_trace_ebm.cli import main
from constrained_trace_ebm.corpus import Corpus, SpecRecord, TierWitness, build_corpus
from constrained_trace_ebm.dataset import DEV, FIT, tuning_split
from constrained_trace_ebm.fsm import EVENTS, FSM, Spec, Trace, handshake
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, Reach
from constrained_trace_ebm.search import min_hamming_repair, shortest_goal_plan
from constrained_trace_ebm.traces import Record, build_dataset

# PROTOCOL/gate note: every test in this file depends on a module-scoped fixture
# that rebuilds a corpus, so the `slow` marker has to sit at module level -- marking
# individual tests would leave the fixture firing anyway. `pytest` still runs this
# file by default; `pytest -m "not slow"` is the opt-out for the edit/test loop.
pytestmark = pytest.mark.slow

_LENGTH = 14


@pytest.fixture(scope="module")
def small_corpus() -> Corpus:
    """Small enough to build in a few seconds; too small to clear
    `MIN_HELDOUT_SPECS=30` on its own, which is exactly what the
    completeness-shortfall behaviour needs to exercise."""
    return build_corpus(seed=0, min_train=6, min_test_structural=6)


# ---------------------------------------------------------------------------
# Gate 1 -- pair coupling contract.
# ---------------------------------------------------------------------------


def test_audit_pair_coupling_holds_for_generated_pairs() -> None:
    records, stats = build_dataset(seed=0, n_per_tier=9, length=_LENGTH)
    result = audit.audit_pair_coupling(records, stats)
    assert result.passed, result.failures
    assert result.report["n_pairs"] > 0
    assert result.report["pass_rate"] == 1.0


def test_audit_pair_coupling_catches_a_corrupted_pair() -> None:
    """A deliberately corrupted pair (its twin's `target_property_id`
    tampered with, breaking "same target_property_id") must be caught -- the
    gate re-derives everything with `oracle.check`, so tampering with a
    trace or a stored field is equally detectable."""
    records, stats = build_dataset(seed=0, n_per_tier=9, length=_LENGTH)
    paired = [r for r in records if r.pair_id is not None]
    victim = paired[0]
    tampered = dataclasses.replace(victim, target_property_id="not-the-real-target")
    corrupted_records = [tampered if r is victim else r for r in records]

    result = audit.audit_pair_coupling(corrupted_records, stats)
    assert not result.passed
    assert any(f"pair {victim.pair_id}" in f for f in result.failures)


# ---------------------------------------------------------------------------
# Gate 2 -- split x tier completeness.
# ---------------------------------------------------------------------------


def test_audit_split_completeness_reports_the_min_heldout_shortfall(small_corpus: Corpus) -> None:
    result = audit.audit_split_completeness(small_corpus)
    assert not result.passed  # min_train=6/min_test_structural=6 is well below MIN_HELDOUT_SPECS=30
    assert any("MIN_HELDOUT_SPECS" in f for f in result.failures)
    assert result.report["test_family_param"]["exempt_from_min_heldout"] is True
    # test_family_param is exempt and must never itself trigger a shortfall failure.
    assert not any(f.startswith("test_family_param:") and "MIN_HELDOUT_SPECS" in f for f in result.failures)


def test_audit_split_completeness_catches_a_missing_tier_cell(small_corpus: Corpus) -> None:
    victim = small_corpus.records[0]
    corrupted_witnesses = dict(victim.tier_witnesses)
    del corrupted_witnesses["t3"]
    corrupted_record = dataclasses.replace(victim, tier_witnesses=corrupted_witnesses)
    corrupted_records = tuple(corrupted_record if r is victim else r for r in small_corpus.records)
    corrupted_corpus = dataclasses.replace(small_corpus, records=corrupted_records)

    result = audit.audit_split_completeness(corrupted_corpus)
    assert not result.passed
    assert any("missing" in f and victim.split in f for f in result.failures)


def test_audit_split_completeness_catches_a_safety_hash_overlap(small_corpus: Corpus) -> None:
    train_record = next(r for r in small_corpus.records if r.split == "train")
    duplicate_in_other_split = dataclasses.replace(train_record, split="test_structural")
    corrupted_corpus = dataclasses.replace(
        small_corpus, records=small_corpus.records + (duplicate_in_other_split,)
    )

    result = audit.audit_split_completeness(corrupted_corpus)
    assert not result.passed
    assert any("overlap" in f for f in result.failures)


# ---------------------------------------------------------------------------
# Gate 3 -- C1-int quadruple feasibility.
# ---------------------------------------------------------------------------


def test_c1_int_quadruples_really_do_swap_l1_labels(small_corpus: Corpus) -> None:
    """Every quadruple the gate counts must satisfy PROTOCOL.md §4.1's swap
    exactly, re-checked with `oracle.check` independently of the gate's own
    internal re-check."""
    heldout = [r for r in small_corpus.records if r.split == "test_structural"]
    found_any = False
    for r in heldout:
        rng = random.Random(f"test:{r.spec_id}")
        result = audit._shared_fsm_quadruple(r, rng)
        if result is None:
            continue
        found_any = True
        spec_b, x, y = result
        assert spec_b.fsm == r.spec.fsm  # identical FSM and labelling, PROTOCOL.md §4.1
        assert check(r.spec, x).valid is True
        assert check(r.spec, y).valid is False
        assert check(spec_b, x).valid is False
        assert check(spec_b, y).valid is True
    assert found_any  # the construction must succeed on at least one held-out spec at this corpus size

    result = audit.audit_c1_int_feasibility(small_corpus)
    assert result.report["n_quadruples"] == result.report["n_clusters"]  # one quadruple per cluster by construction


# ---------------------------------------------------------------------------
# Gate 4 -- C3 decoy balance, on a hand-built fixture with a known answer.
# ---------------------------------------------------------------------------


def _make_handshake_t3_record(label: int, events: tuple[str, ...], pair_id: int) -> Record:
    spec = handshake(k=4)
    trace = Trace(events=events)
    verdict = check(spec, trace)
    return Record(
        spec=spec,
        trace=trace,
        label=label,
        tier="t3",
        corrupted_index=None,
        verdict=verdict,
        family="handshake",
        pair_id=pair_id,
        regime="matched",
        target_property_id="respond:req0->grant0@k=4",
    )


def test_c3_decoy_statistics_on_a_hand_built_fixture_with_a_known_answer() -> None:
    """Two negatives (deadline missed, response never held) and two twins
    (resolved one step early) on `handshake(k=4)`, chosen so every statistic
    is hand-computable:

    - response-event count: negatives never show "grant0" (count 0 each);
      twins show it once each (count 1 each) -> MAD = |0 - 1| = 1.0.
    - response timing: negatives have no response position at all -> TV = 1.0
      (one side's distribution is empty).
    - event 3-grams: each trace contributes 2 grams; negatives are
      {(req0,tick,tick): 2, (tick,tick,tick): 2} (0.5/0.5), twins are
      {(req0,tick,tick): 2, (tick,tick,rel0): 2} (0.5/0.5) -> TV = 0.5.
    - (state,event,next-state) triples: negatives are
      {(0,req0,1): 2, (1,tick,1): 6} (0.25/0.75), twins are
      {(0,req0,1): 2, (1,tick,1): 4, (1,rel0,2): 2} (0.25/0.5/0.25)
      -> TV = 0.5 * (0 + 0.25 + 0.25) = 0.25.

    All four exceed their PROTOCOL.md §4.5 tolerances (0.50/0.10/0.10/0.10),
    so the gate must report every family failure and remain descriptive-only.
    """
    negative_events = ("req0", "tick", "tick", "tick")  # deadline missed at state index 4
    twin_events = ("req0", "tick", "tick", "rel0")  # resolved at the one-step-margin state

    records = [
        _make_handshake_t3_record(0, negative_events, pair_id=1),
        _make_handshake_t3_record(0, negative_events, pair_id=2),
        _make_handshake_t3_record(1, twin_events, pair_id=1),
        _make_handshake_t3_record(1, twin_events, pair_id=2),
    ]
    # Sanity: the fixture is actually a T3 negative/twin cohort under the oracle.
    assert all((r.verdict.valid is False) == (r.label == 0) for r in records)

    result = audit.audit_c3_decoy_balance(records)
    stats = result.report["handshake"]
    assert stats["response_count_mad"] == pytest.approx(1.0)
    assert stats["response_timing_tv"] == pytest.approx(1.0)
    assert stats["event_3gram_tv"] == pytest.approx(0.5)
    assert stats["state_event_next_tv"] == pytest.approx(0.25)
    assert not result.passed  # every tolerance breached -> C3 would be downgraded to descriptive


# ---------------------------------------------------------------------------
# Gate 4 (frozen) -- audit_c3_decoy_balance_frozen's `split` filter, including
# the DO-7 (2026-09-08) `"fit"`/`"dev"` carve-out. `dataset.FrozenCorpus`
# itself needs a materialized `data/corpus_v2/` on disk (out of scope for a
# fast test); `audit_c3_decoy_balance_frozen` is duck-typed over `.pairs`/
# `.specs`, so a lightweight fake corpus exercises the filter directly.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _FakePairRecord:
    tier: str
    split: str
    fsm_hash: str
    spec_id: str
    horizon: int
    positive: tuple[str, ...]
    negative: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _FakeSpecEntry:
    spec: Spec


@dataclasses.dataclass(frozen=True)
class _FakeFrozenCorpus:
    pairs: list
    specs: dict


def test_audit_c3_decoy_balance_frozen_fit_dev_partitions_train_and_excludes_test_structural() -> None:
    """DO-7 (2026-09-08): `"fit"`/`"dev"` are not `PairRecord.split` values --
    `audit_c3_decoy_balance_frozen`'s `split` parameter must derive them via
    `dataset.tuning_split(fsm_hash, split)` (PROTOCOL.md §4.7's own train
    carve-out, reused rather than re-derived) rather than an exact `p.split`
    match. Checked directly against ten `fsm_hash`es spanning every residue
    `int(fsm_hash[:8], 16) % 5`: `fit` and `dev` select disjoint pair sets
    whose union is exactly the `"train"`-split pairs, and a
    `"test_structural"` pair is never selected by either, however its own
    hash would residue."""
    spec = handshake(k=4)
    events = ("req0", "tick", "rel0", "tick")  # legal handshake trace; content is irrelevant to the split filter

    train_pairs = [
        _FakePairRecord(
            tier="t3",
            split="train",
            fsm_hash=f"{i:08x}" + "0" * 24,
            spec_id=f"strain{i}",
            horizon=22,
            positive=events,
            negative=events,
        )
        for i in range(10)  # residues 0..4 each appear twice: int(f"{i:08x}", 16) % 5 == i % 5
    ]
    heldout_pair = _FakePairRecord(
        tier="t3",
        split="test_structural",
        fsm_hash=f"{0:08x}" + "0" * 24,  # a dev-residue hash -- must still be excluded, split says otherwise
        spec_id="sheld",
        horizon=22,
        positive=events,
        negative=events,
    )
    specs = {p.spec_id: _FakeSpecEntry(spec) for p in (*train_pairs, heldout_pair)}
    corpus = _FakeFrozenCorpus(pairs=[*train_pairs, heldout_pair], specs=specs)

    expected_dev = {p for p in train_pairs if tuning_split(p.fsm_hash, p.split) == DEV}
    expected_fit = {p for p in train_pairs if tuning_split(p.fsm_hash, p.split) == FIT}
    assert expected_dev and expected_fit, "fixture must actually spread across both tuning splits"
    assert expected_dev.isdisjoint(expected_fit)
    assert expected_dev | expected_fit == set(train_pairs)

    dev_result = audit.audit_c3_decoy_balance_frozen(corpus, split=DEV)
    fit_result = audit.audit_c3_decoy_balance_frozen(corpus, split=FIT)

    assert dev_result["pooled"]["n_pairs"] == len(expected_dev)
    assert fit_result["pooled"]["n_pairs"] == len(expected_fit)
    # disjoint + covers train exactly: an off-by-one here would mean the
    # heldout (test_structural) pair, or a wrongly-classified train pair, leaked in.
    assert dev_result["pooled"]["n_pairs"] + fit_result["pooled"]["n_pairs"] == len(train_pairs)


def test_audit_c3_decoy_balance_frozen_plain_splits_are_unchanged() -> None:
    """`split="train"`/`"test_structural"`/`None` must keep the pre-DO-7
    exact-match behaviour -- the `fit`/`dev` branch must not shadow it."""
    spec = handshake(k=4)
    events = ("req0", "tick", "rel0", "tick")
    pairs = [
        _FakePairRecord(tier="t3", split="train", fsm_hash="a" * 32, spec_id="s1", horizon=22, positive=events, negative=events),
        _FakePairRecord(
            tier="t3", split="test_structural", fsm_hash="b" * 32, spec_id="s2", horizon=22, positive=events, negative=events
        ),
    ]
    corpus = _FakeFrozenCorpus(pairs=pairs, specs={p.spec_id: _FakeSpecEntry(spec) for p in pairs})

    assert audit.audit_c3_decoy_balance_frozen(corpus, split="train")["pooled"]["n_pairs"] == 1
    assert audit.audit_c3_decoy_balance_frozen(corpus, split="test_structural")["pooled"]["n_pairs"] == 1
    assert audit.audit_c3_decoy_balance_frozen(corpus, split=None)["pooled"]["n_pairs"] == 2


def test_audit_c3_decoy_balance_frozen_empty_split_reports_zero_not_a_crash() -> None:
    """Found while measuring DO-7's fit/dev split on a real T3 cohort:
    `cohort_stats` divided `sum(neg_counts) / len(neg_counts)` unconditionally,
    so a split with zero matching pairs (plausible for `dev`, which is only
    `1/5` of `train` -- unlike the old `train`/`test_structural` split, which
    was never empty on any corpus that cleared `MIN_HELDOUT_SPECS`) raised
    `ZeroDivisionError` instead of reporting "no evidence". Fixed by treating
    an empty slice as `0.0` for the two raw-count statistics, the same
    convention `_tv_distance` already uses for its own three (`not a and not
    b: return 0.0`) -- `n_pairs` in the same report still says the cohort was
    empty, so this is not silently mistaken for "perfectly balanced"."""
    spec = handshake(k=4)
    events = ("req0", "tick", "rel0", "tick")
    corpus = _FakeFrozenCorpus(
        pairs=[
            _FakePairRecord(
                tier="t3", split="test_structural", fsm_hash="c" * 32, spec_id="s1", horizon=22, positive=events, negative=events
            )
        ],
        specs={"s1": _FakeSpecEntry(spec)},
    )
    result = audit.audit_c3_decoy_balance_frozen(corpus, split=DEV)  # no train pairs at all -> dev is empty
    pooled = result["pooled"]
    assert pooled["n_pairs"] == 0
    assert pooled["response_count_mad"] == 0.0
    assert pooled["response_count_mean_signed_twin_minus_negative"] == 0.0
    assert pooled["response_timing_tv"] == 0.0
    assert pooled["event_3gram_tv"] == 0.0
    assert pooled["state_event_next_tv"] == 0.0
    assert pooled["breaches"] == []


# ---------------------------------------------------------------------------
# Gates 5/6 -- d_opt / len_opt histograms on a tiny hand-built corpus.
# ---------------------------------------------------------------------------

_TINY_FSM = FSM(
    n_states=3,
    transitions={(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2, (2, "tick"): 2},
    initial=0,
    labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
)
_TINY_SPEC = Spec(
    fsm=_TINY_FSM,
    properties=(Never(frozenset({"error"})),),
    goal=Reach(frozenset({"busy"}), 1),
)
_TINY_HORIZON = 3
_TINY_T2_WITNESS = ("req0", "rel0", "tick")  # walks straight into the forbidden "error" state


def _tiny_corpus() -> Corpus:
    witness = TierWitness(
        events=_TINY_T2_WITNESS,
        index=1,
        feasible=(1,),
        target_property_id="never:error",
        violated_property_ids=("never:error",),
        c2_eligible=True,
    )
    record = SpecRecord(
        spec_id="tiny-spec-id",
        safety_hash="tiny-safety-hash",
        split="test_structural",
        spec=_TINY_SPEC,
        label="generated",
        n_states=_TINY_FSM.n_states,
        n_transitions=len(_TINY_FSM.transitions),
        property_ids=tuple(p.id() for p in _TINY_SPEC.properties),
        goal_id=_TINY_SPEC.goal.id(),
        tier_witnesses={"t2": witness},
        cost_goal_only=None,
        cost_goal_and_constraints=None,
    )
    return Corpus(
        seed=0, horizon=_TINY_HORIZON, attempts=1, acceptance_rate=1.0, rejection_counts={}, records=(record,)
    )


def test_c4_d_opt_histogram_matches_brute_force_on_a_tiny_case() -> None:
    """Independent brute force over every length-3 event sequence (6**3 = 216,
    cheap): the minimum Hamming distance from the T2 witness to any
    oracle-valid trace, compared against `audit.py`'s `d_opt_histogram`."""
    corpus = _tiny_corpus()
    brute_d_opt = min(
        sum(1 for a, b in zip(candidate, _TINY_T2_WITNESS) if a != b)
        for candidate in itertools.product(EVENTS, repeat=_TINY_HORIZON)
        if check(_TINY_SPEC, Trace(events=candidate)).valid
    )
    # Cross-check the brute force against the exact search the gate itself calls.
    assert min_hamming_repair(_TINY_SPEC, _TINY_T2_WITNESS)[1] == brute_d_opt

    result = audit.audit_c4_registry_feasibility(corpus)
    assert result.report["d_opt_histogram"] == {str(brute_d_opt): 1}


def test_c6_len_opt_histogram_matches_shortest_goal_plan_on_a_tiny_case() -> None:
    """`search.shortest_goal_plan`'s own correctness against brute force is
    already exhaustively proven in `tests/test_search.py`; re-deriving idle
    detection from scratch here would duplicate that proof rather than add
    one. What this test verifies is `audit.py`'s own wiring: the
    `len_opt_histogram` bucket must equal exactly what `shortest_goal_plan`
    returns for this spec and horizon, not a stale or mis-aggregated value.
    """
    corpus = _tiny_corpus()
    expected = shortest_goal_plan(_TINY_SPEC, _TINY_HORIZON)
    assert expected is not None
    result = audit.audit_c6_goal_feasibility(corpus)
    assert result.report["len_opt_histogram"] == {str(expected[1]): 1}


# ---------------------------------------------------------------------------
# `ctebm data --audit` exit code.
# ---------------------------------------------------------------------------


def test_ctebm_data_audit_exits_nonzero_on_a_small_corpus(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "data",
                "--seed",
                "0",
                "--n-per-tier",
                "9",
                "--length",
                "16",
                "--audit",
                "--corpus-min-train",
                "6",
                "--corpus-min-test-structural",
                "6",
            ]
        )
    assert exc_info.value.code != 0
    out = capsys.readouterr().out
    assert "audit: FAIL" in out
    assert "ctebm data --audit" in out


def test_ctebm_data_audit_exits_zero_at_full_corpus_scale(capsys) -> None:
    """The one place the real `MIN_HELDOUT_SPECS=30` floor (and hence the
    expensive default-scale corpus build) is actually exercised end to end: at
    production scale every hard gate -- pair coupling, split completeness,
    C1-int/C4/C6 feasibility -- must pass, and the process must exit 0."""
    main(["data", "--seed", "0", "--n-per-tier", "9", "--length", "14", "--audit"])
    out = capsys.readouterr().out
    assert "audit: PASS" in out
