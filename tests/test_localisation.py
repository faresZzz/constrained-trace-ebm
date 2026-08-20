"""Tests for `constrained_trace_ebm.localisation` -- Rock 4, C2 (PROTOCOL.md
§4.4). Written before the implementation (PLAN.md Rock 4: "metric code
unit-tested against known oracle fixtures"): every expected number below is
either hand-traced against the FSM/property semantics or produced by calling
the pre-existing, independently-tested `oracle.check`/`violated_property_ids`
directly -- never by calling this module's own functions to invent its own
expectations.
"""

from __future__ import annotations

import pytest
import torch

from constrained_trace_ebm import localisation
from constrained_trace_ebm.fsm import Trace, handshake
from constrained_trace_ebm.oracle import check, violated_property_ids
from constrained_trace_ebm.validate import ValidationError

# `handshake(k=4)`: RespondWithin("req0", "grant0", k=4), Never({"error"}).
# Reused rather than hand-rolled (fsm.py already carries the family's
# permissive/reachable-violation guarantees; see tests/test_fsm.py).
_SPEC = handshake(k=4)


# ---------------------------------------------------------------------------
# predict_witness: the e_{t,p} -> argmax_t readout.
# ---------------------------------------------------------------------------


def test_predict_witness_sums_over_property_slots_then_argmaxes_steps() -> None:
    # e_t = [0.1+0.1, 0.4+0.4, 0.2+0.1] = [0.2, 0.8, 0.3] -- step 1 wins.
    e = torch.tensor([[0.1, 0.1], [0.4, 0.4], [0.2, 0.1]])
    mask = torch.tensor([1.0, 1.0, 1.0])
    assert localisation.predict_witness(e, mask) == 1


def test_predict_witness_1d_input_is_already_e_t() -> None:
    e = torch.tensor([0.5, 0.9, 0.1])
    mask = torch.tensor([1.0, 1.0, 1.0])
    assert localisation.predict_witness(e, mask) == 1


def test_predict_witness_ties_break_to_the_smallest_step() -> None:
    e = torch.tensor([0.5, 0.9, 0.9, 0.1])
    mask = torch.tensor([1.0, 1.0, 1.0, 1.0])
    assert localisation.predict_witness(e, mask) == 1  # not 2


def test_predict_witness_never_selects_a_masked_step_even_at_max_energy() -> None:
    # Step 2 carries the maximum raw energy but is padding (step_mask=0).
    e = torch.tensor([0.1, 0.4, 100.0])
    mask = torch.tensor([1.0, 1.0, 0.0])
    assert localisation.predict_witness(e, mask) == 1


def test_predict_witness_witness_at_step_zero() -> None:
    e = torch.tensor([0.9, 0.1, 0.1])
    mask = torch.tensor([1.0, 1.0, 1.0])
    assert localisation.predict_witness(e, mask) == 0


def test_predict_witness_witness_at_last_unmasked_step() -> None:
    # The true max sits on a padded step (3); among real steps (0-2), step 2 wins.
    e = torch.tensor([0.1, 0.1, 0.9, 100.0])
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0])
    assert localisation.predict_witness(e, mask) == 2


def test_predict_witness_rejects_step_mask_shape_mismatch() -> None:
    e = torch.tensor([0.1, 0.2, 0.3])
    mask = torch.tensor([1.0, 1.0])
    with pytest.raises(ValidationError):
        localisation.predict_witness(e, mask)


def test_predict_witness_rejects_an_entirely_masked_trace() -> None:
    e = torch.tensor([0.1, 0.2])
    mask = torch.tensor([0.0, 0.0])
    with pytest.raises(ValidationError):
        localisation.predict_witness(e, mask)


def test_predict_witness_rejects_a_3d_tensor() -> None:
    e = torch.zeros(2, 3, 1)
    mask = torch.ones(2, 3)
    with pytest.raises(ValidationError):
        localisation.predict_witness(e, mask)


# ---------------------------------------------------------------------------
# score: exact_step / within_pm1, and the truncated-not-circular neighbourhood.
# ---------------------------------------------------------------------------


def test_score_exact_match_is_both_exact_and_within_pm1() -> None:
    s = localisation.score(predicted=4, ground_truth=4)
    assert s.exact_step is True
    assert s.within_pm1 is True


def test_score_off_by_one_is_within_pm1_but_not_exact() -> None:
    s = localisation.score(predicted=5, ground_truth=4)
    assert s.exact_step is False
    assert s.within_pm1 is True


def test_score_off_by_two_is_neither() -> None:
    s = localisation.score(predicted=6, ground_truth=4)
    assert s.exact_step is False
    assert s.within_pm1 is False


def test_score_neighbourhood_is_truncated_not_circular_at_step_zero() -> None:
    # Ground truth at the very first step: the far end of a horizon-30 trace
    # must NOT count as "within 1" via wraparound.
    assert localisation.score(predicted=29, ground_truth=0).within_pm1 is False
    assert localisation.score(predicted=1, ground_truth=0).within_pm1 is True


def test_score_neighbourhood_is_truncated_not_circular_at_the_last_step() -> None:
    assert localisation.score(predicted=0, ground_truth=29).within_pm1 is False
    assert localisation.score(predicted=28, ground_truth=29).within_pm1 is True


# ---------------------------------------------------------------------------
# Population selection: single-violation T2/T3 only (T1 excluded, multi-slot excluded).
# ---------------------------------------------------------------------------


def test_t2_single_violation_is_eligible() -> None:
    trace = Trace(events=("req0", "req0"))  # double-request -> "error" state
    verdict = check(_SPEC, trace)
    assert (verdict.violated, verdict.violation_index) == ("never:error", 1)  # oracle-verified
    assert localisation.is_c2_eligible(_SPEC, trace) is True


def test_t3_single_violation_is_eligible() -> None:
    trace = Trace(events=("req0", "tick", "tick", "tick"))
    verdict = check(_SPEC, trace)
    assert (verdict.violated, verdict.violation_index) == ("respond:req0->grant0@k=4", 3)
    assert localisation.is_c2_eligible(_SPEC, trace) is True


def test_t1_is_excluded_even_though_it_is_a_single_violated_slot() -> None:
    # "req0" is undefined from state 2 (granted) -- a transition violation.
    trace = Trace(events=("req0", "rel0", "req0"))
    verdict = check(_SPEC, trace)
    assert verdict.violated == "transition"
    assert len(violated_property_ids(_SPEC, trace)) == 1  # a single "slot" by a naive count
    assert localisation.is_c2_eligible(_SPEC, trace) is False  # excluded by tier, not slot count


def test_multi_slot_instance_is_excluded() -> None:
    # Both Never and RespondWithin end up violated by the same trace.
    trace = Trace(events=("req0", "req0", "tick", "tick"))
    assert len(violated_property_ids(_SPEC, trace)) == 2  # oracle-verified, not asserted from thin air
    assert localisation.is_c2_eligible(_SPEC, trace) is False


def test_valid_trace_is_excluded() -> None:
    trace = Trace(events=("tick", "tick"))
    assert check(_SPEC, trace).valid is True
    assert localisation.is_c2_eligible(_SPEC, trace) is False


# ---------------------------------------------------------------------------
# THE trap: ground truth is Verdict.violation_index, never a T3 trigger index.
# ---------------------------------------------------------------------------


def test_t3_witness_example_uses_violation_index_not_the_trigger_step() -> None:
    """`handshake(k=4)`: "req0" fires (triggers the RespondWithin obligation)
    at step 0; the deadline is missed at step 3 (oracle-verified above). A
    generator's `Record.corrupted_index` for this T3 case would store the
    *trigger*, 0 -- `traces.corrupt_t3`'s own docstring: "idx is the step
    that fired the trigger -- often different from `Verdict.violation_index`
    ". If `witness_example` read that instead of the oracle's own
    `violation_index`, this test would observe `witness == 0`, not `3`."""
    trace = Trace(events=("req0", "tick", "tick", "tick"))
    trigger_step = trace.events.index("req0")  # what a generator's corrupted_index would store
    ground_truth = check(_SPEC, trace).violation_index

    assert trigger_step == 0
    assert ground_truth == 3
    assert trigger_step != ground_truth  # the fixture is non-degenerate: the trap is real here

    example = localisation.witness_example(_SPEC, trace, horizon=4)
    assert example is not None
    assert example.witness == ground_truth  # 3
    assert example.witness != trigger_step  # never 0
    assert example.tier == "t3"
    assert example.horizon == 4


def test_witness_example_is_none_for_ineligible_instances() -> None:
    t1 = Trace(events=("req0", "rel0", "req0"))
    assert localisation.witness_example(_SPEC, t1, horizon=3) is None

    valid = Trace(events=("tick", "tick"))
    assert localisation.witness_example(_SPEC, valid, horizon=2) is None


# ---------------------------------------------------------------------------
# fit_position_only: the modal (tier, horizon) -> position table, and its hash.
# ---------------------------------------------------------------------------


def test_fit_position_only_picks_the_mode_per_tier_horizon_cell() -> None:
    examples = [
        localisation.WitnessExample(tier="t2", horizon=14, witness=3),
        localisation.WitnessExample(tier="t2", horizon=14, witness=3),
        localisation.WitnessExample(tier="t2", horizon=14, witness=7),
        localisation.WitnessExample(tier="t3", horizon=22, witness=10),
    ]
    table = localisation.fit_position_only(examples)
    assert table.predict("t2", 14) == 3
    assert table.predict("t3", 22) == 10


def test_fit_position_only_tie_break_is_the_smallest_position() -> None:
    examples = [
        localisation.WitnessExample(tier="t2", horizon=14, witness=5),
        localisation.WitnessExample(tier="t2", horizon=14, witness=2),
    ]
    table = localisation.fit_position_only(examples)
    assert table.predict("t2", 14) == 2


def test_fit_position_only_hash_is_stable_and_order_independent() -> None:
    a = [
        localisation.WitnessExample(tier="t2", horizon=14, witness=3),
        localisation.WitnessExample(tier="t3", horizon=22, witness=10),
    ]
    b = list(reversed(a))
    assert localisation.fit_position_only(a).table_hash == localisation.fit_position_only(b).table_hash


def test_fit_position_only_hash_changes_when_the_table_does() -> None:
    a = [localisation.WitnessExample(tier="t2", horizon=14, witness=3)]
    b = [localisation.WitnessExample(tier="t2", horizon=14, witness=4)]
    assert localisation.fit_position_only(a).table_hash != localisation.fit_position_only(b).table_hash


def test_fit_position_only_rejects_empty_input() -> None:
    with pytest.raises(ValidationError):
        localisation.fit_position_only([])


def test_position_only_predict_raises_on_an_unfitted_cell() -> None:
    table = localisation.fit_position_only([localisation.WitnessExample(tier="t2", horizon=14, witness=3)])
    with pytest.raises(ValidationError):
        table.predict("t3", 30)


# ---------------------------------------------------------------------------
# End-to-end sanity: eligible corpus-shaped instances -> table -> a score.
# ---------------------------------------------------------------------------


def test_end_to_end_fit_predict_and_score() -> None:
    """No trace/spec access at predict time (PROTOCOL.md §4.4): once fitted,
    `position_only` answers from `(tier, horizon)` alone."""
    t2_trace = Trace(events=("req0", "req0"))
    t3_trace = Trace(events=("req0", "tick", "tick", "tick"))
    train = [
        localisation.witness_example(_SPEC, t2_trace, horizon=2),
        localisation.witness_example(_SPEC, t2_trace, horizon=2),
        localisation.witness_example(_SPEC, t3_trace, horizon=4),
    ]
    assert all(e is not None for e in train)
    table = localisation.fit_position_only(train)

    predicted = table.predict("t2", 2)
    ground_truth = check(_SPEC, t2_trace).violation_index
    result = localisation.score(predicted, ground_truth)
    assert result.exact_step is True  # only one witness position was ever seen for this cell


def test_a_padded_property_slot_would_move_the_argmax_and_slot_mask_stops_it() -> None:
    """`config.PROPERTY_SLOTS` is 3 while every spec here carries 2 properties,
    and `model.EnergyOutput.step_property_energy` is returned *ungated*. The
    padded slot's `e_{t,p}` is neither zero nor constant in `t`, so summing it
    in silently relocates the witness -- and the resulting `e_t` is not a
    decomposition of the energy the model was trained on, which is
    `(raw * step_mask * slot_mask).sum()`.

    Real slots put the maximum at step 0; the padded slot alone would put it at
    step 2. Only the gate decides which answer comes out, and there is no
    exception to see if it is wrong.
    """
    grid = torch.tensor(
        [
            [5.0, 4.0, 0.0],
            [1.0, 1.0, 3.0],
            [0.0, 0.0, 90.0],
        ]
    )
    step_mask = torch.ones(3)
    slot_mask = torch.tensor([1.0, 1.0, 0.0])

    assert localisation.predict_witness(grid, step_mask, slot_mask) == 0
    # Same grid, gate forgotten: the padded slot carries the argmax away.
    assert localisation.predict_witness(grid, step_mask) == 2


def test_predict_witness_rejects_a_slot_mask_of_the_wrong_width() -> None:
    grid = torch.zeros(3, 3)
    with pytest.raises(ValidationError, match="slot_mask shape"):
        localisation.predict_witness(grid, torch.ones(3), torch.ones(2))
