"""R3.4a -- the event-only control is fair (PROTOCOL.md §4.2, §4.3).

C1's whole meaning rests on one sentence of §4.2: the control is "capacity-matched
(same encoder family, parameter budget within 5%, same data, same loss, same
tuning grid)". If any of that drifts, a C1 gain stops meaning "the model uses more
than event statistics" and starts meaning "the control was given less".

Every property here is asserted structurally rather than measured on a trained
artefact, because they are properties of the *code path*: a checkpoint that
already exists cannot be re-audited into fairness, and a fairness check that only
runs after training would arrive too late to matter.

The one property deliberately checked by *raising* rather than by inspecting a
return value is the input restriction: a cache whose accessors raise makes "the
control never asks for the state marginal or the spec encoding" a fact about
control flow. A test that inspected the returned dict would pass equally well on
an implementation that built those tensors and then dropped them -- which would
leak nothing, but would also mean the assertion was checking the wrong thing.
"""

from __future__ import annotations

import pytest

from constrained_trace_ebm import config, train
from constrained_trace_ebm.model import EnergyModel
from constrained_trace_ebm.pairs import PrefixPair

# The two arms Rock 3 declares. `local_window` is Rock 4's (C3) and is audited
# here only for the one property §4.3 states about it.
GLOBAL, CONTROL, LOCAL = "global", "event_only", "local_window"


@pytest.fixture(scope="module")
def arms() -> dict[str, EnergyModel]:
    return {arm: EnergyModel(arm=arm) for arm in (GLOBAL, CONTROL, LOCAL)}


def _example() -> list[PrefixPair]:
    """One length-3 example whose events are real members of `fsm.EVENTS`.

    Its content is irrelevant -- only that `_stack` can encode it, so that what
    the call does or does not request from the cache is what the test observes.
    """
    events = ("tick", "tick", "tick")
    return [
        PrefixPair(
            parent_pair_hash="parent",
            spec_id="spec",
            fsm_hash="root",
            tier="t1",
            horizon=14,
            regime="matched",
            length=len(events),
            positive=events,
            negative=events,
            positive_violation_index=None,
            negative_violation_index=None,
        )
    ]


class _RaisingCache:
    """A `FeatureCache` stand-in that refuses to serve the two inputs §4.2
    removes. Reaching either one is the leak, so it raises rather than returns."""

    def spec_features(self, spec_id: str):  # pragma: no cover - the raise is the assertion
        raise AssertionError(f"the event-only control requested spec features for {spec_id!r}")

    def marginal(self, *args, **kwargs):  # pragma: no cover - the raise is the assertion
        raise AssertionError("the event-only control requested the state marginal")


def test_control_receives_events_only() -> None:
    """§4.2: "the raw event sequence, no states, no spec"."""
    stacked = train._stack(_RaisingCache(), _example(), "positive", CONTROL)
    assert set(stacked) == {"event_dist", "step_mask"}


def test_global_arm_does_receive_states_and_spec() -> None:
    """The mirror of the test above. Without it, an encoder that fed *nothing* to
    either arm would pass the leak check while making C1 vacuous."""
    with pytest.raises(AssertionError):
        train._stack(_RaisingCache(), _example(), "positive", GLOBAL)


def test_capacity_matched_within_five_percent(arms: dict[str, EnergyModel]) -> None:
    """§4.2's ±5% band, with the measured ratio recorded rather than a bare pass."""
    g = arms[GLOBAL].num_parameters()
    c = arms[CONTROL].num_parameters()
    ratio = config.assert_capacity_matched(g, c)
    assert (g, c) == (658_433, 666_241)
    assert ratio == pytest.approx(1.011858, abs=5e-7)
    config.assert_within_parameter_limit(g)
    config.assert_within_parameter_limit(c)


def test_control_shares_the_encoder_family(arms: dict[str, EnergyModel]) -> None:
    """"Same encoder family" made checkable: the control's parameter tensors are a
    strict subset of the global arm's by name, and the six it drops are exactly the
    spec/state pathway. It introduces no tensor of its own -- the +5% of capacity is
    bought by widening `d_ff` on tensors that already exist (§4.6), which is the only
    axis §4.2 allows to differ."""
    names = {arm: {n for n, _ in model.named_parameters()} for arm, model in arms.items()}
    assert names[CONTROL] - names[GLOBAL] == set()
    assert names[GLOBAL] - names[CONTROL] == {
        "W_state_pre",
        "W_state_post",
        "slot_embed.weight",
        "slot_embed.bias",
        "spec_pool.weight",
        "spec_pool.bias",
    }
    assert (len(names[GLOBAL]), len(names[CONTROL])) == (58, 52)


def test_local_window_differs_from_global_only_by_its_mask(arms: dict[str, EnergyModel]) -> None:
    """§4.3's "the only difference is a receptive-field mask", stated as the
    equality it implies: identical parameter names *and* identical shapes. This is
    the premise C3 rests on, checked here because Rock 4 will inherit it."""
    shapes = {
        arm: {n: tuple(p.shape) for n, p in arms[arm].named_parameters()} for arm in (GLOBAL, LOCAL)
    }
    assert shapes[GLOBAL] == shapes[LOCAL]
    assert arms[GLOBAL].num_parameters() == arms[LOCAL].num_parameters()


def test_both_arms_get_the_identical_grid_and_budget() -> None:
    """§4.2's "same tuning grid" and §4.8's step budget. Checked against the frozen
    config rather than against what a run happened to do, so the guarantee holds for
    the next run too."""
    frozen = config.FrozenConfig()
    assert len(frozen.grid) == 8
    assert frozen.model_seeds == (0, 1, 2)
    assert frozen.training_budget_steps == 1500
    assert frozen.batch_size == 64
    assert frozen.selection_metric == "paired_ranking_accuracy_on_dev"
    assert frozen.selection_tie_break == "earliest_evaluation_step"
