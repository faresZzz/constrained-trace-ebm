"""Tests for `constrained_trace_ebm.relaxation` -- PROTOCOL.md §5's frozen
hard/soft consistency protocol.

The energy-side acceptance criteria (vertex equality to `1e-5`, Spearman `>=
0.95` at `tau = 0.5`) need a model and live in `tests/test_model_relaxation.py`.
What is tested here is everything §5 freezes *around* those two numbers -- the
base logits, the tie-break, the temperatures, and above all the batch id, since
a batch that can be re-drawn after seeing a result makes the thresholds
meaningless.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from constrained_trace_ebm import dataset
from constrained_trace_ebm import relaxation as R
from constrained_trace_ebm.fsm import EVENTS
from constrained_trace_ebm.validate import ValidationError


@pytest.fixture(scope="module")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


def test_frozen_batch_id_has_not_moved(corpus: dataset.FrozenCorpus) -> None:
    """§5's "fixed, committed batch id, frozen before any run", made checkable.
    If this fails, either the corpus changed or the batch was re-drawn -- and
    both invalidate every consistency number measured against it."""
    batch = R.consistency_batch(corpus)
    assert batch.batch_id == R.FROZEN_BATCH_ID
    assert len(batch) == 128


def test_batch_is_stratified_paired_and_dev_only(corpus: dataset.FrozenCorpus) -> None:
    batch = R.consistency_batch(corpus)
    cells = Counter((p.tier, p.horizon) for p in batch.pairs)
    assert dict(cells) == {
        ("t1", 14): 16,
        ("t1", 22): 16,
        ("t1", 30): 16,
        ("t2", 14): 16,
        ("t2", 22): 16,
        ("t2", 30): 16,
        ("t3", 22): 16,
        ("t3", 30): 16,
    }
    # R9: the consistency check must not read the structural test split.
    assert {p.tuning_split for p in batch.pairs} == {"dev"}
    # Both members of every pair, so the batch spans the whole energy range and
    # not just the valid half -- the invalid member is where a wrong soft path
    # diverges first.
    assert len({p.pair_hash for p in batch.pairs}) == len(batch) // 2


def test_batch_draw_is_deterministic(corpus: dataset.FrozenCorpus) -> None:
    first, second = R.consistency_batch(corpus), R.consistency_batch(corpus)
    assert first.batch_id == second.batch_id
    assert first.traces == second.traces


def test_base_logits_are_the_declared_epsilon_mixture() -> None:
    """`z_t = log(one_hot * (1 - eps) + eps/|Sigma|)`, `eps = 0.05`. Checked
    against the arithmetic, not against a second implementation."""
    trace = ("req0", "tick", "reset")
    probs = torch.softmax(R.base_logits(trace), dim=-1)
    expected_max = (1.0 - R.RELAXATION_EPSILON) + R.RELAXATION_EPSILON / len(EVENTS)
    expected_min = R.RELAXATION_EPSILON / len(EVENTS)
    assert probs.max().item() == pytest.approx(expected_max, abs=1e-12)
    assert probs.min().item() == pytest.approx(expected_min, abs=1e-12)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(trace), dtype=torch.float64))
    assert torch.isfinite(R.base_logits(trace)).all()


def test_base_logits_reject_an_unknown_event() -> None:
    with pytest.raises(ValidationError, match="unknown event"):
        R.base_logits(("req0", "not_an_event"))


def test_snap_recovers_the_trace_at_every_declared_temperature() -> None:
    trace = ("req0", "tick", "reset", "rel1")
    logits = R.base_logits(trace)
    assert R.TEMPERATURES == (1.0, 0.5, 0.25, 0.1)
    for tau in R.TEMPERATURES:
        assert R.snap(R.tempered(logits, tau)) == trace, tau


def test_snap_breaks_ties_to_the_lowest_event_index() -> None:
    """§5 declares the tie-break; `torch.argmax`'s tie behaviour is not
    contractual, so the rule is implemented rather than inherited."""
    flat = torch.full((1, len(EVENTS)), 1.0 / len(EVENTS), dtype=torch.float64)
    assert R.snap(flat) == (EVENTS[0],)

    tied = torch.zeros((1, len(EVENTS)), dtype=torch.float64)
    tied[0, 2] = tied[0, 4] = 0.5
    assert R.snap(tied) == (EVENTS[2],)


def test_tempered_rejects_a_non_positive_temperature() -> None:
    logits = R.base_logits(("req0",))
    with pytest.raises(ValidationError, match="tau must be positive"):
        R.tempered(logits, 0.0)


def test_spearman_matches_hand_computed_values() -> None:
    assert R.spearman([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert R.spearman([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    # Average ranks on ties: x ranks are (1, 2.5, 2.5, 4) against (1, 2, 3, 4).
    assert R.spearman([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.9486832980505138)


def test_spearman_reports_zero_rather_than_nan_on_a_collapsed_ranking() -> None:
    """A collapsed energy has no ranking to correlate. Returning `nan` would let
    a downstream `>=` comparison silently drop the case; `0.0` fails §5's floor,
    which is the honest outcome."""
    assert R.spearman([1.0, 2.0, 3.0], [7.0, 7.0, 7.0]) == 0.0


def test_spearman_rejects_degenerate_input() -> None:
    with pytest.raises(ValidationError, match="length mismatch"):
        R.spearman([1.0, 2.0], [1.0])
    with pytest.raises(ValidationError, match="at least two"):
        R.spearman([1.0], [1.0])


def test_acceptance_thresholds_are_the_protocol_numbers() -> None:
    assert R.RELAXATION_EPSILON == 0.05
    assert R.INTERIOR_TEMPERATURE == 0.5
    assert R.VERTEX_TOLERANCE == 1e-5
    assert R.SPEARMAN_FLOOR == 0.95
