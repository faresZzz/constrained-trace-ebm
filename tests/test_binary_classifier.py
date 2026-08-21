"""Tests for the `binary_classifier` control arm (`PLAN.md` Rock 4, wave
4.1): `model.BinaryClassifier`, `losses.classifier_bce_loss` /
`classifier_energy_equivalent`, and `train.TRAINABLE_ARMS` / `_validate_arms`.

No real training. Every model-level test below is a single forward (and, for
the gradient test, backward) pass on a synthetic two-trace batch; every
grid/arm-vocabulary test reads `config.GRID`/`train.TRAINABLE_ARMS` rather
than running anything. The one `train.train_one` call in this file mirrors
`tests/test_arm_subset.py`'s `_tiny_corpus` / `training_budget_steps=1`
pattern -- a two-root synthetic corpus, one optimiser step, `checkpoint_dir`
redirected to `tmp_path`, `declare_moment=False` -- so `results/` is never
touched. Style otherwise follows `tests/test_localisation.py` and
`tests/test_losses.py` (hand-computed expected values, not a second
implementation of the same formula).

**The exact `label_valid` definition** -- required reading before the
sign/loss tests below make sense, since nothing else in the codebase names
it in one place: `label_valid = 1` for a `pairs.PrefixPair`'s `positive`
side, `0` for its `negative` side. This *is* "the trace satisfies the spec"
and nothing looser, because `pairs.prefixes` computes both sides from
`oracle.check(spec, trace).valid` and raises `ValidationError` the moment the
positive side is ever anything but valid (`pairs.py:94-103`) -- so by the
time a `PrefixPair` exists at all, its `positive`/`negative` split already
*is* the label. `test_label_valid_matches_oracle_check` below checks this
directly against this file's own fixture trace pair rather than only
asserting it in prose.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from constrained_trace_ebm import config, train
from constrained_trace_ebm.config import N_EVENTS, STATE_SLOTS
from constrained_trace_ebm.dataset import (
    FrozenCorpus,
    PairRecord,
    RootRecord,
    SpecRecord,
)
from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
)
from constrained_trace_ebm.fsm import Spec, Trace, handshake
from constrained_trace_ebm.losses import (
    classifier_bce_loss,
    classifier_energy_equivalent,
)
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.validate import ValidationError

# Hand-verified against `oracle.check` for `handshake(k=4)` -- the same pair
# `tests/test_arm_subset.py` already verified: the negative never responds
# within the deadline (violation_index=3); the positive responds at step 2
# and stays valid at every prefix cut.
_SPEC: Spec = handshake(k=4)
_POSITIVE_EVENTS = ("req0", "rel0", "tick", "tick")
_NEGATIVE_EVENTS = ("req0", "tick", "tick", "tick")


def test_label_valid_matches_oracle_check() -> None:
    """The exact `label_valid` definition this whole file assumes (module
    docstring): `oracle.check(spec, trace).valid`, `True` for the positive
    side, `False` for the negative side."""
    assert check(_SPEC, Trace(events=_POSITIVE_EVENTS)).valid is True
    assert check(_SPEC, Trace(events=_NEGATIVE_EVENTS)).valid is False


def _batch() -> dict[str, torch.Tensor]:
    """One (positive, negative) pair, batched -- every input
    `BinaryClassifier.forward` accepts. Mirrors `tests/test_model.py::_batch`
    but built from `hard_state_marginal` (what `train.FeatureCache` actually
    calls) rather than the soft/differentiable path, since this file tests
    `BinaryClassifier`, not gradient flow through the marginal itself."""
    events_list = [_POSITIVE_EVENTS, _NEGATIVE_EVENTS]
    horizon = max(len(e) for e in events_list)
    batch = len(events_list)
    spec_features = encode_spec(_SPEC)

    event_dist = torch.zeros(batch, horizon, N_EVENTS, dtype=torch.float64)
    marginal = torch.zeros(batch, horizon + 1, STATE_SLOTS, dtype=torch.float64)
    step_mask = torch.zeros(batch, horizon, dtype=torch.float64)
    for b, events in enumerate(events_list):
        t = len(events)
        event_dist[b, :t] = encode_events(events)
        marginal[b, : t + 1] = hard_state_marginal(_SPEC.fsm, events)
        step_mask[b, :t] = 1.0

    return {
        "event_dist": event_dist,
        "step_mask": step_mask,
        "state_marginal": marginal,
        "spec_transitions": spec_features.transitions.unsqueeze(0).expand(batch, -1, -1, -1).clone(),
        "spec_labels": spec_features.labels.unsqueeze(0).expand(batch, -1, -1).clone(),
        "spec_properties": spec_features.properties.unsqueeze(0).expand(batch, -1, -1).clone(),
        "slot_mask": spec_features.slot_mask.unsqueeze(0).expand(batch, -1).clone(),
    }


# ---------------------------------------------------------------------------
# 1. Finite forward, finite gradients on every parameter.
# ---------------------------------------------------------------------------


def test_forward_is_finite_and_every_parameter_gets_a_finite_gradient() -> None:
    torch.manual_seed(0)
    classifier = BinaryClassifier()
    out = classifier(**_batch())

    assert out.logit_valid.shape == (2,)
    assert out.logit_valid.dtype == torch.float64
    assert torch.isfinite(out.logit_valid).all()

    out.logit_valid.sum().backward()
    for name, p in classifier.named_parameters():
        assert p.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has a non-finite gradient"


def test_padding_does_not_change_the_pooled_logit() -> None:
    """The one genuinely new piece of code in `BinaryClassifier` -- pooling
    over T -- must respect `step_mask` exactly like `EnergyModel.forward`'s
    own masked-sum does for its arms. Checked by comparing the same trace
    scored at its own length against the same trace zero-padded to a longer
    horizon; attention never crosses batch items, so this isolates the new
    pooling code rather than the (already shared, already tested)
    attention mask.
    """
    spec_features = encode_spec(_SPEC)

    def _single(horizon: int) -> dict[str, torch.Tensor]:
        t = len(_POSITIVE_EVENTS)
        event_dist = torch.zeros(1, horizon, N_EVENTS, dtype=torch.float64)
        marginal = torch.zeros(1, horizon + 1, STATE_SLOTS, dtype=torch.float64)
        step_mask = torch.zeros(1, horizon, dtype=torch.float64)
        event_dist[0, :t] = encode_events(_POSITIVE_EVENTS)
        marginal[0, : t + 1] = hard_state_marginal(_SPEC.fsm, _POSITIVE_EVENTS)
        step_mask[0, :t] = 1.0
        return {
            "event_dist": event_dist,
            "step_mask": step_mask,
            "state_marginal": marginal,
            "spec_transitions": spec_features.transitions.unsqueeze(0),
            "spec_labels": spec_features.labels.unsqueeze(0),
        }

    torch.manual_seed(0)
    classifier = BinaryClassifier()
    classifier.eval()
    with torch.no_grad():
        alone = classifier(**_single(horizon=len(_POSITIVE_EVENTS))).logit_valid
        padded = classifier(**_single(horizon=len(_POSITIVE_EVENTS) + 2)).logit_valid

    assert torch.equal(alone, padded)


# ---------------------------------------------------------------------------
# 2. Sign direction, on known numeric values.
# ---------------------------------------------------------------------------


def test_score_valid_is_the_logit_and_energy_equivalent_is_its_negation() -> None:
    """`score_valid = logit(valid)` (an identity -- `BinaryClassifier`'s raw
    output already IS the logit, by definition, see `model.py`) and the
    energy-equivalent is `-logit(valid)` (`classifier_energy_equivalent`),
    checked on known numeric values, plus the required monotonicity: more
    valid (higher logit) must map to a *lower* energy-equivalent, reversing
    order, not merely each value's sign independently.
    """
    logit_valid = torch.tensor([2.0, -3.5, 0.25], dtype=torch.float64)
    score_valid = logit_valid  # identity; stated because it is a definition, not a computation

    energy_equivalent = classifier_energy_equivalent(logit_valid)

    assert torch.equal(score_valid, logit_valid)
    assert torch.equal(energy_equivalent, torch.tensor([-2.0, 3.5, -0.25], dtype=torch.float64))

    # Reverses order: the most-valid entry (index 0) becomes the
    # least-violating (lowest) energy-equivalent, and vice versa.
    valid_rank = torch.argsort(logit_valid, descending=True)
    violating_rank = torch.argsort(energy_equivalent, descending=True)
    assert torch.equal(valid_rank, violating_rank.flip(0))

    # `-logit(valid)` applied twice is the identity -- classifier_bce_loss
    # relies on exactly this to recover a logit from an energy-equivalent.
    assert torch.equal(classifier_energy_equivalent(energy_equivalent), logit_valid)


# ---------------------------------------------------------------------------
# 3 & 4. Parameter counts of the four arms; explicit non-regression on the
#    global == local_window == 658 433 equality.
# ---------------------------------------------------------------------------


def test_parameter_counts_of_all_four_arms() -> None:
    """Measured, not required to match anything -- `PLAN.md` Rock 4: the
    classifier's capacity "doesn't need to be equal" to the global arm's,
    unlike `local_window`'s exact-equality requirement for C3. Mirrors
    `tests/test_fairness.py:92`'s style of pinning literal numbers as a
    regression anchor rather than a bare `> 0`.
    """
    counts = {
        "global": EnergyModel(arm="global").num_parameters(),
        "event_only": EnergyModel(arm="event_only").num_parameters(),
        "local_window": EnergyModel(arm="local_window").num_parameters(),
        "binary_classifier": BinaryClassifier().num_parameters(),
    }
    assert counts == {
        "global": 658_433,
        "event_only": 666_241,
        "local_window": 658_433,
        "binary_classifier": 638_977,
    }
    config.assert_within_parameter_limit(counts["binary_classifier"])  # PROTOCOL.md §4.6: < 1,000,000


def test_global_and_local_window_equality_is_unperturbed() -> None:
    """Explicit non-regression: adding `BinaryClassifier` as a new class
    alongside `EnergyModel` (never editing `EnergyModel` itself) must not
    move the C3 premise `preflight` enforces. If this ever fails, the
    fourth arm's code is the bug, not this line."""
    g = EnergyModel(arm="global").num_parameters()
    l = EnergyModel(arm="local_window").num_parameters()
    assert (g, l) == (658_433, 658_433)


# ---------------------------------------------------------------------------
# 5. BCE loss on trivial, hand-computed cases.
# ---------------------------------------------------------------------------


def test_bce_loss_at_zero_energies_is_ln2() -> None:
    """Hand-computed: `energy_pos = energy_neg = 0` -> both logits are `0`
    (`classifier_energy_equivalent(0) = -0 = 0`) -> `sigmoid(0) = 0.5` for
    both the label-1 and the label-0 example -> BCE = `-log(0.5) = ln(2)`
    for each -> the mean over both is still `ln(2)`."""
    loss = classifier_bce_loss(torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64))
    assert loss.item() == pytest.approx(math.log(2.0), abs=1e-9)


def test_bce_loss_matches_hand_computation_on_a_two_pair_batch() -> None:
    """`energy_pos=[-2,0]`, `energy_neg=[2,0]` -> logits `[2,0,-2,0]`,
    labels `[1,1,0,0]`. `BCE(x,y) = log(1+exp(x)) - x*y` per term (the
    stable form `binary_cross_entropy_with_logits` itself implements):
    `log(1+e^2)-2 ~= 0.126928`, `log(2)-0 ~= 0.693147`,
    `log(1+e^-2)-0 ~= 0.126928`, `log(2)-0 ~= 0.693147`; mean = `0.410037`.
    """
    energy_pos = torch.tensor([-2.0, 0.0], dtype=torch.float64)
    energy_neg = torch.tensor([2.0, 0.0], dtype=torch.float64)
    expected = (
        math.log(1 + math.exp(2.0)) - 2.0
        + math.log(2.0)
        + math.log(1 + math.exp(-2.0))
        + math.log(2.0)
    ) / 4
    loss = classifier_bce_loss(energy_pos, energy_neg)
    assert loss.item() == pytest.approx(expected, abs=1e-9)


def test_bce_loss_is_small_when_energies_already_separate_the_pair() -> None:
    """`energy_pos` very negative (very valid) and `energy_neg` very
    positive (very violating) -- the direction `margin_loss` also
    rewards -- must drive BCE near its floor, not near the `ln(2)`
    ceiling a degenerate model pays."""
    loss = classifier_bce_loss(torch.tensor([-10.0], dtype=torch.float64), torch.tensor([10.0], dtype=torch.float64))
    assert loss.item() < 1e-3


def test_bce_loss_shape_and_emptiness_are_rejected_loudly() -> None:
    with pytest.raises(ValidationError, match="align pairwise"):
        classifier_bce_loss(torch.zeros(2, dtype=torch.float64), torch.zeros(1, dtype=torch.float64))
    with pytest.raises(ValidationError, match="1-D"):
        classifier_bce_loss(torch.zeros((2, 2), dtype=torch.float64), torch.zeros((2, 2), dtype=torch.float64))
    with pytest.raises(ValidationError, match="empty batch"):
        classifier_bce_loss(torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64))


# ---------------------------------------------------------------------------
# 6. `_validate_arms` / `TRAINABLE_ARMS`.
# ---------------------------------------------------------------------------


def test_validate_arms_accepts_binary_classifier_and_rejects_junk() -> None:
    train._validate_arms(("binary_classifier",))  # must not raise
    train._validate_arms(train.TRAINABLE_ARMS)  # must not raise
    with pytest.raises(ValidationError, match="nonsense_arm"):
        train._validate_arms(("nonsense_arm",))


def test_trainable_arms_extends_arms_without_moving_its_default() -> None:
    """Decision #2 from the task brief: `binary_classifier` widens
    `_validate_arms`'s vocabulary but never `ARMS` itself, so a plain
    `ctebm train` (no `--arms`) still trains exactly the three energy
    arms."""
    assert train.TRAINABLE_ARMS == train.ARMS + ("binary_classifier",)
    assert train.ARMS == ("global", "event_only", "local_window")  # non-regression: default unmoved


def test_binary_classifier_is_absent_from_arms_and_declared_arms() -> None:
    """`ARMS` (this file) and `evaluation.DECLARED_ARMS` (untouched by this
    task) both exclude the classifier, for different reasons documented at
    `TRAINABLE_ARMS`: `ARMS` is the three-arm §4.6 grid family;
    `DECLARED_ARMS` is `detection.csv`'s arm vocabulary, which requires
    `mean_energy_pos`/`mean_energy_neg` a logit head cannot honestly fill.
    Checked without importing `evaluation` (out of scope for this task) --
    the module-level constraint that matters here is that `binary_classifier`
    was added to `TRAINABLE_ARMS`, never to `ARMS`.
    """
    assert "binary_classifier" not in train.ARMS
    assert "binary_classifier" in train.TRAINABLE_ARMS


# ---------------------------------------------------------------------------
# Grid: margin is inert for this arm -- two grid points differing only in
# margin must be literal duplicates for the classifier (not tested by
# running all 8 -- too heavy for a unit test -- but the pairing itself,
# which the docstring at TRAINABLE_ARMS depends on, is checked here).
# ---------------------------------------------------------------------------


def test_grid_has_two_margins_per_lr_wd_pair_so_the_classifier_gets_duplicates() -> None:
    grid = config.FrozenConfig().grid
    assert len(grid) == 8
    by_lr_wd: dict[tuple[float, float], list[float]] = {}
    for point in grid:
        by_lr_wd.setdefault((point.learning_rate, point.weight_decay), []).append(point.margin)
    assert len(by_lr_wd) == 4
    assert all(sorted(margins) == [0.5, 1.0] for margins in by_lr_wd.values())


# ---------------------------------------------------------------------------
# Integration: train.train_one wired end to end for binary_classifier. Not
# real training (budget 1, two-example synthetic corpus); results/ is never
# touched (checkpoint_dir redirected to tmp_path, declare_moment=False).
# ---------------------------------------------------------------------------


def _tiny_corpus() -> FrozenCorpus:
    """Two roots (one `fit`, one `dev`), each with one pair -- enough for
    `train.train_one`'s own `pairs.build_training_pairs`/`dev_subsample` to
    produce one training example and one dev example. Mirrors
    `tests/test_arm_subset.py::_tiny_corpus` (same shape, same verified
    trace pair); duplicated rather than imported, since that fixture is
    scoped to that file's `run_all` tests."""
    fit_spec, dev_spec = handshake(k=4), handshake(k=4)
    roots = {
        "root-fit": RootRecord(fsm_hash="root-fit", fsm=fit_spec.fsm, split="train", tuning_split="fit"),
        "root-dev": RootRecord(fsm_hash="root-dev", fsm=dev_spec.fsm, split="train", tuning_split="dev"),
    }
    specs = {
        "spec-fit": SpecRecord(spec_id="spec-fit", fsm_hash="root-fit", safety_hash="sh-fit", spec=fit_spec),
        "spec-dev": SpecRecord(spec_id="spec-dev", fsm_hash="root-dev", safety_hash="sh-dev", spec=dev_spec),
    }
    pairs_ = tuple(
        PairRecord(
            pair_hash=f"pair-{tag}-0",
            fsm_hash=f"root-{tag}",
            spec_id=f"spec-{tag}",
            tier="t3",
            horizon=len(_POSITIVE_EVENTS),
            witness_index=3,
            split="train",
            tuning_split=tag,
            positive=_POSITIVE_EVENTS,
            negative=_NEGATIVE_EVENTS,
            spec=spec,
            near_cluster_id=i,
        )
        for i, (tag, spec) in enumerate((("fit", fit_spec), ("dev", dev_spec)))
    )
    manifest = {
        "git_commit": "0" * 40,
        "seed": 0,
        "materialized_file_hashes": {},
        "near_cluster_assignment": {"root-fit": {"near_cluster_id": 0}, "root-dev": {"near_cluster_id": 1}},
    }
    return FrozenCorpus(manifest=manifest, roots=roots, specs=specs, pairs=pairs_, registry=())


def test_train_one_runs_end_to_end_for_binary_classifier(tmp_path: Path) -> None:
    """Not real training -- budget 1, a two-example synthetic corpus,
    `results/` never touched. Exercises the wiring the unit tests above
    cannot reach: `train._build_model`, `train.energies`'s arm branch and
    `train_one`'s loss-selection branch, together, the way
    `ctebm train --arms binary_classifier` will call them once the machine
    is free to actually train it (task brief)."""
    result = train.train_one(
        _tiny_corpus(),
        arm="binary_classifier",
        grid_index=0,
        model_seed=0,
        checkpoint_dir=tmp_path / "ckpt",
        budget=1,
        declare_moment=False,
    )
    assert result.steps == 1
    assert math.isfinite(result.final_loss)
    assert 0.0 <= result.best_dev_accuracy <= 1.0
    assert Path(result.checkpoint_path).exists()


def test_margin_only_grid_duplicates_train_to_bit_identical_results(tmp_path: Path) -> None:
    """The inertia documented at `train.TRAINABLE_ARMS`, demonstrated
    directly: grid indices 0 and 1 share `(learning_rate, weight_decay)`
    (`config.GRID`, `product(LEARNING_RATES, WEIGHT_DECAYS, MARGINS)`
    varies `margin` fastest) and differ only in `margin`. For
    `binary_classifier`, whose loss never reads `margin`, this must produce
    bit-identical training trajectories from the same seed."""
    grid = config.FrozenConfig().grid
    assert (grid[0].learning_rate, grid[0].weight_decay) == (grid[1].learning_rate, grid[1].weight_decay)
    assert grid[0].margin != grid[1].margin

    corpus = _tiny_corpus()
    r0 = train.train_one(
        corpus, arm="binary_classifier", grid_index=0, model_seed=0,
        checkpoint_dir=tmp_path / "ckpt0", budget=2, declare_moment=False,
    )
    r1 = train.train_one(
        corpus, arm="binary_classifier", grid_index=1, model_seed=0,
        checkpoint_dir=tmp_path / "ckpt1", budget=2, declare_moment=False,
    )
    assert r0.final_loss == r1.final_loss
    assert r0.best_dev_accuracy == r1.best_dev_accuracy
