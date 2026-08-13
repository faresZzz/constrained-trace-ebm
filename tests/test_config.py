"""Tests for `constrained_trace_ebm.config` -- the frozen training configuration.

These pin the numbers PROTOCOL.md §4.6 and §4.8 declare, so that a change to
either the protocol or the config that is not mirrored in the other fails here
rather than silently producing a run nobody can reconstruct.
"""

from __future__ import annotations

import pytest

from constrained_trace_ebm import config
from constrained_trace_ebm.fsm import MAX_STATES, P_MAX, T_MAX
from constrained_trace_ebm.validate import ValidationError


def test_grid_is_the_declared_factorial_product() -> None:
    """PROTOCOL.md §4.6: 8 configurations, identical for every arm. Checked as a
    set of tuples rather than by re-running `product`, so that a change to how
    the grid is built still has to reproduce the declared points."""
    points = {(p.learning_rate, p.weight_decay, p.margin) for p in config.GRID}
    assert len(config.GRID) == 8
    assert points == {
        (3e-4, 0.0, 0.5),
        (3e-4, 0.0, 1.0),
        (3e-4, 1e-2, 0.5),
        (3e-4, 1e-2, 1.0),
        (1e-3, 0.0, 0.5),
        (1e-3, 0.0, 1.0),
        (1e-3, 1e-2, 0.5),
        (1e-3, 1e-2, 1.0),
    }


def test_tie_break_is_lowest_lr_then_wd_then_margin() -> None:
    """§4.6's tie-break, declared in advance. The winner of a full tie is the
    first point under this key -- asserted concretely so the ordering cannot
    drift to, say, margin-first without a test failing."""
    winner = min(config.GRID, key=config.tie_break_key)
    assert (winner.learning_rate, winner.weight_decay, winner.margin) == (3e-4, 0.0, 0.5)


def test_architecture_matches_protocol_4_6() -> None:
    arch = config.Architecture()
    assert (arch.layers, arch.d_model, arch.heads, arch.d_ff) == (4, 128, 4, 256)
    assert arch.dropout == 0.1
    assert arch.max_positions == T_MAX == 30
    assert arch.pooling == "sum_over_t"


def test_declared_input_shape_carries_a_dedicated_sink_row() -> None:
    """R3 / PROTOCOL.md §1: ten real state slots plus one sink row. `SINK = -1`
    stays a sentinel; 11 is the shape, not 10."""
    assert config.STATE_SLOTS == MAX_STATES + 1 == 11
    assert config.PROPERTY_SLOTS == P_MAX == 3
    assert config.N_EVENTS == 6


def test_protocol_4_8_constants() -> None:
    assert config.SCALE_REGULARISER_ALPHA == 1e-2
    assert config.BATCH_SIZE == 64
    assert config.DEV_EVAL_EVERY_STEPS == 250
    assert config.SELECTION_METRIC == "paired_ranking_accuracy_on_dev"
    assert config.SELECTION_TIE_BREAK == "earliest_evaluation_step"


def test_seeds_are_separate_and_three_model_seeds_are_declared() -> None:
    """PROTOCOL.md §3: three independently trained checkpoints, with model, data
    and evaluation RNG seeds recorded separately. Sharing one RNG across the
    three would make 'three independent checkpoints' false while every count
    still said 3."""
    assert config.MODEL_SEEDS == (0, 1, 2)
    assert len({config.DATA_SEED, config.EVAL_SEED}) == 2
    assert config.DATA_SEED not in config.MODEL_SEEDS
    assert config.EVAL_SEED not in config.MODEL_SEEDS


def test_config_hash_refuses_an_unset_budget() -> None:
    """An incomplete config must not be usable to train and then be
    reconstructed afterwards (PROTOCOL.md §4.8). The budget is now set, so the
    guard is exercised by asking for a config that explicitly lacks one -- it
    has to keep working for the next quantity that gets declared late."""
    with pytest.raises(ValidationError, match="training_budget_steps is unset"):
        config.FrozenConfig(training_budget_steps=None).config_hash()


def test_declared_budget_and_dtype() -> None:
    """PROTOCOL.md §4.8. These are the numbers a checkpoint's provenance has to
    reproduce, so they are pinned rather than left to whatever the module says
    today."""
    assert config.TRAINING_BUDGET_STEPS == 1500
    assert config.DEV_EVAL_PAIRS == 2048
    assert config.MODEL_DTYPE == "float64"
    assert config.TORCH_THREADS == 8
    # The default config is complete: it can be hashed without extra arguments.
    assert len(config.FrozenConfig().config_hash()) == 64


def test_config_hash_is_stable_and_sensitive() -> None:
    base = config.FrozenConfig(training_budget_steps=4000)
    assert base.config_hash() == config.FrozenConfig(training_budget_steps=4000).config_hash()
    assert base.config_hash() != config.FrozenConfig(training_budget_steps=4001).config_hash()
    assert (
        base.config_hash()
        != config.FrozenConfig(training_budget_steps=4000, scale_regulariser_alpha=1e-3).config_hash()
    )


def test_capacity_band_is_the_protocol_4_2_band() -> None:
    assert config.CAPACITY_BAND == (0.95, 1.05)
    assert config.assert_capacity_matched(1000, 1000) == 1.0
    assert config.assert_capacity_matched(1000, 960) == pytest.approx(0.96)
    with pytest.raises(ValidationError, match=r"outside PROTOCOL.md §4.2's"):
        config.assert_capacity_matched(1000, 940)
    with pytest.raises(ValidationError, match=r"outside PROTOCOL.md §4.2's"):
        config.assert_capacity_matched(1000, 1060)


def test_parameter_limit_is_strict() -> None:
    """§4.6 declares '< 1,000,000', so exactly one million must fail."""
    config.assert_within_parameter_limit(999_999)
    with pytest.raises(ValidationError, match="parameters"):
        config.assert_within_parameter_limit(1_000_000)
