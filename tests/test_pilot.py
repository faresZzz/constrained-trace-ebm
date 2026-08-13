"""Tests for `constrained_trace_ebm.pilot` -- R3.0b, the fixed-task L2
optimisation pilot.

These guard the two things that make the pilot's record mean anything: that the
instance draw is deterministic and confined to the `fit` split (R9), and that
the per-arm aggregates are computed from the runs rather than asserted. The
expensive part -- 288 real search runs, ~55s -- is exercised once at
`per_cell=1` (72 runs, ~14s); the full record is produced by `ctebm pilot` and
committed as `results/pilot_l2.json`, which is where the headline numbers live.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from constrained_trace_ebm import dataset, pilot
from constrained_trace_ebm.dataset import FIT
from constrained_trace_ebm.validate import ValidationError

_RECORD = Path("results/pilot_l2.json")


@pytest.fixture(scope="module")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


def test_instance_draw_is_deterministic_and_stratified(corpus: dataset.FrozenCorpus) -> None:
    first = pilot.select_instances(corpus, per_cell=4)
    second = pilot.select_instances(corpus, per_cell=4)
    assert [p.pair_hash for p in first] == [p.pair_hash for p in second]

    cells = {(p.tier, p.horizon) for p in first}
    # t1/t2 run at horizons 14/22/30, t3 at 22/30 only (manifest bounds.horizons_t3).
    assert cells == {("t1", 14), ("t1", 22), ("t1", 30), ("t2", 14), ("t2", 22), ("t2", 30), ("t3", 22), ("t3", 30)}
    assert len(first) == 4 * 8


def test_instance_draw_never_leaves_the_fit_split(corpus: dataset.FrozenCorpus) -> None:
    """R9. The whole value of `test access = 0` is that it is checked, not
    promised, so this asserts over every drawn instance rather than sampling."""
    for pair in pilot.select_instances(corpus, per_cell=4):
        assert pair.tuning_split == FIT
        assert pair.split == "train"


def test_heldout_instance_is_rejected_loudly(corpus: dataset.FrozenCorpus) -> None:
    heldout = corpus.pairs_for_tuning_split("test_structural")[:1]
    with pytest.raises(ValidationError, match="non-fit instance"):
        pilot._assert_no_heldout_access(heldout)


def test_pilot_runs_and_reports_measured_aggregates(corpus: dataset.FrozenCorpus) -> None:
    """One real pass at `per_cell=1`: 8 instances x 3 arms x 3 seeds = 72 runs.
    Asserts the invariants a gate line quotes -- FEU parity, zero non-finite
    evaluations, zero held-out reads -- and never asserts a repair rate, which
    is a measurement, not a requirement."""
    record = pilot.run_pilot(corpus, per_cell=1)
    summary = record["summary"]

    assert summary["total_runs"] == 72
    assert summary["instances"] == 8
    assert summary["heldout_instances_read"] == 0
    assert record["provenance"]["split_used"] == FIT

    # PROTOCOL.md §6.3: this cohort is the paired-corpus negatives, so every
    # start has a known Hamming-1 valid twin. Measured, not assumed.
    assert summary["d_opt_histogram"] == {"1": 72}

    for arm, stats in summary["per_arm"].items():
        assert stats["runs"] == 24, arm
        assert stats["feu_spent_values"] == [300], arm  # PROTOCOL.md §6.1, validated at run time
        assert stats["nonfinite_evals_total"] == 0, arm
        assert 0 <= stats["repair_rate"] <= 1.0, arm


def test_committed_record_is_wellformed_and_matches_its_own_runs() -> None:
    """The committed artefact must be recomputable from its own rows: a summary
    that drifted from the runs it claims to summarise would pass every schema
    check while reporting a different experiment."""
    record = json.loads(_RECORD.read_text())
    runs = [pilot.PilotRun(**row) for row in record["runs"]]
    assert pilot.summarise(runs) == json.loads(json.dumps(record["summary"]))

    provenance = record["provenance"]
    for field in ("git_commit", "corpus_seed", "corpus_identity_sha256", "split_used", "arms"):
        assert provenance[field], field
    assert provenance["split_used"] == FIT
    assert len(provenance["instance_pair_hashes"]) == len({r.pair_hash for r in runs})


def test_committed_record_shows_the_literal_renormalisation_is_degenerate() -> None:
    """PROTOCOL.md §6.2, "Renormalisation, disambiguated". This is the finding
    that made reading (B) binding; if it ever stops holding, the protocol
    revision it justifies has to be revisited, so it is pinned here rather than
    left in prose."""
    summary = json.loads(_RECORD.read_text())["summary"]["per_arm"]
    sharpening = summary["gradient/sharpening"]
    bounded = summary["gradient/bounded"]

    assert sharpening["mean_steps_improved"] < 1.0
    assert bounded["mean_steps_improved"] > 50.0
    assert bounded["repair_rate"] > 0.5 > sharpening["repair_rate"]
