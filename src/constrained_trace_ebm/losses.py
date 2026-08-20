"""The contrastive margin objective and the dev selection metric.

`PLAN.md` ("Model design") freezes the objective as

    L = mean_pairs [ max(0, m + E_pos - E_neg) ]  +  alpha * mean_pairs [ E_pos^2 + E_neg^2 ]

with **every pair built inside one canonical specification, horizon and regime**
(`pairs.py` enforces that; this module assumes it and does not re-check).

**Sign convention, stated because getting it backwards is silent.** Higher energy
means *more violating* (`PROTOCOL.md` §4.4). So the valid member should score
**low** and the invalid member **high**, and the hinge is satisfied -- exactly
zero -- once `E_neg >= E_pos + m`. A model trained under the flipped convention
would produce a perfectly smooth loss curve and an AUROC below 0.5, which reads
as "the model failed" rather than "the sign is wrong".

**Why the regulariser is not optional.** The hinge is invariant under adding any
constant to every energy *and* under rescaling the whole landscape: `E -> cE`
with `c > 1` widens every gap, so a model can drive the hinge to zero by growing
instead of by separating. `alpha * (E_pos^2 + E_neg^2)` removes both escapes by
anchoring the scale. `PROTOCOL.md` §4.8 fixes `alpha = 1e-2` and explains the
magnitude; it is a constant, not a grid axis.

**Why the regulariser is averaged the same way as the hinge.** Applying it as a
sum while the hinge is a mean would make its effective weight depend on batch
size, and batch size is frozen for comparability across arms (§4.8), not as a
loss hyperparameter. Both terms are per-pair means.

**The gap converges *to* the margin and does not exceed it -- read training
curves accordingly.** Below the kink the hinge has constant slope `-2` in the
half-gap while the regulariser pulls with `4*alpha*a`; at `alpha = 1e-2` those
balance only at `a = 1/(2*alpha) = 50`, far beyond the kink, so the gap grows
until the margin is met. Above the kink the hinge is exactly zero and only the
regulariser acts, pulling back. The fixed point is the margin itself, with the
two energies anchored near `-m/2` and `+m/2`. Measured on the separable toy in
`tests/test_losses.py` (Adam, `lr = 0.05`): gap `0.9909` at 2 000 steps and
`1.0259` at 20 000 -- oscillation around the kink, not drift. **A gap that
settles at `m` is convergence, not underfitting**, and a run whose gap keeps
growing means `alpha` is not being applied.

*Not here, deliberately*: any reduction over padding. Energies arrive already
reduced per example (`E = sum_t sum_p e_{t,p}` over unmasked positions), so this
module sees one scalar per trace and cannot accidentally average over pad.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from constrained_trace_ebm.validate import ValidationError


def margin_loss(
    energy_pos: torch.Tensor,
    energy_neg: torch.Tensor,
    *,
    margin: float,
    alpha: float,
) -> torch.Tensor:
    """`PLAN.md`'s frozen objective for a batch of intra-spec pairs.

    `energy_pos` and `energy_neg` are 1-D and aligned: entry `i` of each is the
    same pair. Returns a scalar.
    """
    if energy_pos.shape != energy_neg.shape:
        raise ValidationError(
            f"margin_loss: energy_pos {tuple(energy_pos.shape)} and energy_neg "
            f"{tuple(energy_neg.shape)} must align pairwise"
        )
    if energy_pos.ndim != 1:
        raise ValidationError(f"margin_loss: expected 1-D energies, got {energy_pos.ndim}-D")
    if energy_pos.numel() == 0:
        raise ValidationError("margin_loss: empty batch")

    hinge = torch.clamp(margin + energy_pos - energy_neg, min=0.0).mean()
    scale = (energy_pos.square() + energy_neg.square()).mean()
    return hinge + alpha * scale


def paired_ranking_accuracy(energy_pos: torch.Tensor, energy_neg: torch.Tensor) -> float:
    """`PROTOCOL.md` §4.6's dev selection metric: the fraction of pairs ranked
    correctly, i.e. `E_neg > E_pos`.

    **Ties count as failures, not as half-credit.** A model that collapses every
    energy to one constant ranks nothing; scoring that as 0.5 would make it look
    like chance rather than like the degenerate solution it is, and the collapse
    is exactly what the scale regulariser is there to make visible.
    """
    if energy_pos.shape != energy_neg.shape:
        raise ValidationError(
            f"paired_ranking_accuracy: energy_pos {tuple(energy_pos.shape)} and energy_neg "
            f"{tuple(energy_neg.shape)} must align pairwise"
        )
    if energy_pos.numel() == 0:
        raise ValidationError("paired_ranking_accuracy: empty batch")
    return (energy_neg > energy_pos).double().mean().item()


# ---------------------------------------------------------------------------
# The `binary_classifier` control arm (`PLAN.md` Rock 4, wave 4.1). A
# separate objective, not a variant of `margin_loss`: there is no margin to
# bound a BCE head, and `paired_ranking_accuracy` above is reused unchanged
# for this arm's dev selection (`train.energies`) rather than duplicated,
# via the same energy-equivalent transform defined here.
# ---------------------------------------------------------------------------


def classifier_energy_equivalent(logit_valid: torch.Tensor) -> torch.Tensor:
    """`PROTOCOL.md` §6.2's synthesis cost for the `binary_classifier` arm:
    `-logit(valid)`, on the same "higher = more violating" scale as every
    energy arm's `E` (this module's own sign convention above). Applying
    this twice is the identity (`-(-x) = x`), which is exactly what lets
    `classifier_bce_loss` below take its inputs on the energy-equivalent
    scale and recover the original logits with the same function.
    """
    return -logit_valid


def classifier_bce_loss(energy_pos: torch.Tensor, energy_neg: torch.Tensor) -> torch.Tensor:
    """BCE loss for the `binary_classifier` control arm, in place of
    `margin_loss`'s hinge for the three energy arms.

    Takes its two arguments on the same energy-equivalent scale
    `train.py`'s `energies()` returns for *every* arm (higher = more
    violating), purely so that call site needs no classifier-specific
    return type; converts back to `logit(valid) = -energy` -- this arm's
    frozen, documented sign (`model.BinaryClassifier`) -- via
    `classifier_energy_equivalent` before scoring, rather than inlining the
    sign flip here too.

    `label_valid` is implicit in which side of the pair a score came from,
    the same convention `margin_loss` and `paired_ranking_accuracy` already
    use: `1` (the trace satisfies the spec) for `energy_pos`'s side, `0`
    (it violates the spec) for `energy_neg`'s side -- exactly
    `pairs.PrefixPair`'s `positive`/`negative` split, which `pairs.prefixes`
    already enforces to mean precisely that (`pairs.py`).

    **`margin` never appears in this function's signature, on purpose.**
    The classifier's grid point still carries one (`config.GRID`'s
    `lr x wd x margin` product, run in full per `PROTOCOL.md:801`), but a
    BCE head has nothing for a margin to bound -- see `train.TRAINABLE_ARMS`
    for what that makes of the 8-point grid for this arm alone.

    Uses `torch.nn.functional.binary_cross_entropy_with_logits` rather than
    a hand-written `-[y*log(sigmoid(x)) + (1-y)*log(1-sigmoid(x))]`: the
    built-in applies the log-sum-exp trick, so a confidently wrong logit
    (large in magnitude) cannot silently produce `log(0) = -inf` or a
    saturated-sigmoid `nan` gradient the way the naive formula can.
    """
    if energy_pos.shape != energy_neg.shape:
        raise ValidationError(
            f"classifier_bce_loss: energy_pos {tuple(energy_pos.shape)} and energy_neg "
            f"{tuple(energy_neg.shape)} must align pairwise"
        )
    if energy_pos.ndim != 1:
        raise ValidationError(f"classifier_bce_loss: expected 1-D energies, got {energy_pos.ndim}-D")
    if energy_pos.numel() == 0:
        raise ValidationError("classifier_bce_loss: empty batch")

    logit_valid = torch.cat(
        [classifier_energy_equivalent(energy_pos), classifier_energy_equivalent(energy_neg)]
    )
    label_valid = torch.cat([torch.ones_like(energy_pos), torch.zeros_like(energy_neg)])
    return F.binary_cross_entropy_with_logits(logit_valid, label_valid)
