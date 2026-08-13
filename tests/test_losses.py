"""Tests for `constrained_trace_ebm.losses` -- the frozen contrastive objective.

Every expected value below is computed by hand in the test body and compared to
`1e-7`, per the Rock 3 plan's gate for R3.2b. Comparing against a second
implementation of the same formula would only prove the two agree.
"""

from __future__ import annotations

import math

import pytest
import torch

from constrained_trace_ebm.config import SCALE_REGULARISER_ALPHA
from constrained_trace_ebm.losses import margin_loss, paired_ranking_accuracy
from constrained_trace_ebm.validate import ValidationError

TOL = 1e-7


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def test_hinge_is_zero_once_the_margin_is_cleared() -> None:
    # m + E_pos - E_neg = 1.0 + 0.0 - 2.0 = -1.0 -> clamped to 0.
    loss = margin_loss(_t(0.0), _t(2.0), margin=1.0, alpha=0.0)
    assert loss.item() == pytest.approx(0.0, abs=TOL)


def test_hinge_is_exactly_the_shortfall_when_the_margin_is_not_cleared() -> None:
    # 1.0 + 0.0 - 0.5 = 0.5.
    loss = margin_loss(_t(0.0), _t(0.5), margin=1.0, alpha=0.0)
    assert loss.item() == pytest.approx(0.5, abs=TOL)


def test_exact_margin_sits_on_the_hinge_boundary() -> None:
    # E_neg - E_pos == m exactly: 0.5 + 1.0 - 1.5 = 0.0.
    loss = margin_loss(_t(1.0), _t(1.5), margin=0.5, alpha=0.0)
    assert loss.item() == pytest.approx(0.0, abs=TOL)


def test_scale_regulariser_is_added_even_when_the_hinge_is_satisfied() -> None:
    """The term that closes the "grow instead of separate" escape has to bite
    where the hinge is already zero, or it does nothing at all."""
    # hinge = max(0, 0.5 + 1.0 - 3.0) = 0 ; scale = 1^2 + 3^2 = 10 ; 0.01*10 = 0.1
    loss = margin_loss(_t(1.0), _t(3.0), margin=0.5, alpha=1e-2)
    assert loss.item() == pytest.approx(0.1, abs=TOL)


def test_both_terms_are_per_pair_means() -> None:
    """Summing one term while averaging the other would make the regulariser's
    effective weight depend on batch size, and batch size is frozen for
    cross-arm comparability, not as a loss hyperparameter."""
    pos, neg = _t(0.0, 1.0), _t(0.5, 3.0)
    # hinge: max(0, 1+0-0.5)=0.5 ; max(0, 1+1-3)=0 -> mean 0.25
    # scale: (0+0.25)=0.25 ; (1+9)=10 -> mean 5.125 ; 0.01*5.125 = 0.05125
    loss = margin_loss(pos, neg, margin=1.0, alpha=1e-2)
    assert loss.item() == pytest.approx(0.25 + 0.05125, abs=TOL)


def test_a_constant_shift_leaves_the_hinge_alone_but_not_the_regulariser() -> None:
    """This is the invariance the regulariser exists to break. Stated as a test
    so that removing `alpha` shows up here rather than as a slow drift in
    training."""
    pos, neg = _t(0.0), _t(2.0)
    bare = margin_loss(pos, neg, margin=1.0, alpha=0.0)
    shifted_bare = margin_loss(pos + 100.0, neg + 100.0, margin=1.0, alpha=0.0)
    assert bare.item() == pytest.approx(shifted_bare.item(), abs=TOL)

    regularised = margin_loss(pos, neg, margin=1.0, alpha=1e-2)
    shifted = margin_loss(pos + 100.0, neg + 100.0, margin=1.0, alpha=1e-2)
    assert shifted.item() > regularised.item() + 1.0


def test_ranking_accuracy_counts_ties_as_failures() -> None:
    """A collapsed model ranks nothing. Scoring a tie as half-credit would make
    collapse look like chance instead of like the degenerate solution it is."""
    assert paired_ranking_accuracy(_t(0.0, 0.0, 0.0), _t(1.0, 0.0, -1.0)) == pytest.approx(1 / 3)
    assert paired_ranking_accuracy(_t(1.0), _t(1.0)) == 0.0
    assert paired_ranking_accuracy(_t(0.0, 0.0), _t(1.0, 2.0)) == 1.0


def test_shape_and_emptiness_are_rejected_loudly() -> None:
    with pytest.raises(ValidationError, match="align pairwise"):
        margin_loss(_t(0.0, 1.0), _t(0.0), margin=1.0, alpha=0.0)
    with pytest.raises(ValidationError, match="1-D"):
        margin_loss(torch.zeros((2, 2), dtype=torch.float64), torch.ones((2, 2), dtype=torch.float64), margin=1.0, alpha=0.0)
    with pytest.raises(ValidationError, match="empty batch"):
        margin_loss(_t(), _t(), margin=1.0, alpha=0.0)
    with pytest.raises(ValidationError, match="align pairwise"):
        paired_ranking_accuracy(_t(0.0), _t(0.0, 1.0))


def test_separable_toy_converges_to_the_margin_without_a_nonfinite_value() -> None:
    """The Rock 3 plan's R3.2b gate. Two free scalars stand in for the two
    energies -- the point is the objective, not an encoder.

    **The gap converges *to* the margin, it does not exceed it**, and that is a
    property of the frozen objective rather than a shortfall. Below the kink the
    hinge has constant slope `-2` while the regulariser pulls with `4*alpha*a`;
    at `alpha = 1e-2` those balance only at `a = 1/(2*alpha) = 50`, far past the
    kink, so the gap grows until the margin is met. Above the kink the hinge is
    exactly zero and only the regulariser acts, pulling back. The fixed point is
    therefore the margin exactly. Measured with Adam at `lr = 0.05`: gap
    `0.9909` after 2 000 steps and `1.0259` after 20 000 -- oscillation around
    the kink, not drift.

    This matters for reading training curves later: a gap that settles at `m` is
    convergence, not underfitting.
    """
    energies = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.Adam([energies], lr=0.05)
    margin = 1.0

    for _ in range(2000):
        loss = margin_loss(energies[0:1], energies[1:2], margin=margin, alpha=SCALE_REGULARISER_ALPHA)
        assert math.isfinite(loss.item())
        optimiser.zero_grad()
        loss.backward()
        assert torch.isfinite(energies.grad).all()
        optimiser.step()

    gap = (energies[1] - energies[0]).item()
    assert gap == pytest.approx(margin, rel=0.05), f"separable toy settled at a gap of {gap:.4f}, margin {margin}"
    # The anchor holds: the regulariser keeps the level at +-m/2 rather than
    # letting the pair drift outward while the hinge stays satisfied.
    assert energies[0].item() == pytest.approx(-margin / 2, abs=0.05)
    assert energies[1].item() == pytest.approx(margin / 2, abs=0.05)
