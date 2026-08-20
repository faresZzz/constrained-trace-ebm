"""C2 localisation readout and the position-only baseline (Rock 4, PROTOCOL.md
§4.4; PLAN.md "Rock 4 -- Baselines and step localisation").

**The readout.** `e_t = sum_p e_{t,p}`, predicted witness = `argmax_t e_t` over
*unmasked* steps only, ties broken by the smallest `t` (declared here, not
stated in §4.4's prose). The energy sign is fixed elsewhere (`model.py`,
higher = more violating) -- this module never flips it.

**Ground truth is `Verdict.violation_index`, never `Record.corrupted_index`.**
The latter (`traces.py`) stores the T3 *trigger* -- the step that fired the
`RespondWithin` obligation -- which is often a different step from the
deadline actually witnessed as the violation (`traces.corrupt_t3`'s own
docstring says so). Scoring against the trigger would be silently wrong.
Every ground-truth value in this module comes from a fresh
`oracle.check(...).violation_index`; nothing here ever reads a
`corrupted_index` field, structurally, because no function below accepts one.

**Population.** PROTOCOL.md §4.4 / PLAN.md "Index space": C2 is scored on
**single-violation T2/T3 instances only**. T1 is excluded by *tier*, not
merely by slot count -- a transition violation is reported by
`oracle.violated_property_ids` as the single slot `["transition"]`, which
would otherwise satisfy a naive `len(...) == 1` eligibility check.

**Position-only baseline.** The training-set modal witness position
conditioned on `(tier, horizon)`; no trace access, no spec access
(`fit_position_only`/`PositionOnlyTable`). It has no checkpoint and no seed,
so the fitted table -- and its hash -- must be identical across every
`checkpoint_seed` (docs/rock4-registry-schemas.md).

**What this module deliberately leaves to its caller**: zeroing out a spec's
*padded* property slots before summing `e_{t,p}` over `p` (`predict_witness`
only takes a step mask, matching §4.4's two literal inputs -- a real spec's
property count can be less than the batch's padded slot dimension `P`,
`features.SpecFeatures.slot_mask`); and never feeding a `test_structural`
instance into `fit_position_only` (R9) -- this module has no split field to
check that with, exactly like `pairs.build_training_pairs(corpus, split)`
takes its split from the caller rather than guessing it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import torch

from constrained_trace_ebm.fsm import Spec, Trace, Verdict
from constrained_trace_ebm.oracle import check, violated_property_ids
from constrained_trace_ebm.validate import ValidationError

# ---------------------------------------------------------------------------
# The readout: e_{t,p} -> predicted witness step.
# ---------------------------------------------------------------------------


def predict_witness(
    step_property_energy: torch.Tensor,
    step_mask: torch.Tensor,
    slot_mask: torch.Tensor | None = None,
) -> int:
    """PROTOCOL.md §4.4: `e_t = sum_p e_{t,p}`; predicted witness =
    `argmax_t e_t` over unmasked steps. Ties broken by the smallest `t` --
    implemented as an explicit scan (never `torch.argmax`, whose tie
    behaviour is not a contract this project wants to depend on) so the rule
    is exactly the one stated and tested, not whatever the backend happens
    to do today.

    `step_property_energy`: `[T]` (already per-step) or `[T, P]` (summed
    over the last axis) -- `model.EnergyOutput.step_property_energy`'s
    per-instance slice, which `model.py` returns **raw and ungated**.
    `step_mask`: `[T]`, nonzero for a real step, zero for padding -- same
    convention as `model.EnergyModel`'s own `step_mask`.
    `slot_mask`: `[P]`, nonzero for a real property slot. Required whenever
    a `[T, P]` grid is passed for an arm that has slots, and omitted only
    for `event_only`, which has none -- mirroring `model.forward`'s own
    signature.

    **Why `slot_mask` is a parameter and not the caller's problem.**
    `config.PROPERTY_SLOTS` is 3 while every spec in this corpus carries
    exactly 2 properties, and the bilinear head's slot embedding has a bias,
    so a padded slot emits a *nonzero* `e_{t,p}` that **varies with `t`**.
    Summing it in would move the argmax. It would also make this readout
    disagree with the very quantity the model was trained on: `E` is
    `(raw * step_mask * slot_mask).sum()` (`model.py`), so an ungated `e_t`
    is not a decomposition of the model's energy at all. Leaving the gate to
    each caller would put a silent, undetectable wrong answer one forgotten
    argument away.
    """
    if step_property_energy.ndim == 2:
        if slot_mask is not None:
            if tuple(slot_mask.shape) != (step_property_energy.shape[-1],):
                raise ValidationError(
                    f"predict_witness: slot_mask shape {tuple(slot_mask.shape)} does not match the "
                    f"property axis {tuple(step_property_energy.shape)}"
                )
            step_property_energy = step_property_energy * slot_mask.to(step_property_energy.dtype)
        step_energy = step_property_energy.sum(dim=-1)
    elif step_property_energy.ndim == 1:
        step_energy = step_property_energy
    else:
        raise ValidationError(
            f"predict_witness: step_property_energy must be 1D [T] or 2D [T, P], got shape "
            f"{tuple(step_property_energy.shape)}"
        )
    if tuple(step_energy.shape) != tuple(step_mask.shape):
        raise ValidationError(
            f"predict_witness: step_mask shape {tuple(step_mask.shape)} does not match the step "
            f"axis {tuple(step_energy.shape)}"
        )
    mask = step_mask.bool()
    if not bool(mask.any()):
        raise ValidationError("predict_witness: step_mask has no unmasked (real) step")

    # `.detach()`: this is a readout, never a gradient path (the energy model's
    # own gradient use is Rock 5's repair/planning search, a different call
    # site entirely) -- detaching here means a caller forgetting `torch.no_grad()`
    # gets a silent, correct read instead of an "unexpected behavior" warning
    # on every `float()` below.
    step_energy = step_energy.detach()
    best_t: int | None = None
    best_e: float | None = None
    for t in range(step_energy.shape[0]):
        if not bool(mask[t]):
            continue
        e = float(step_energy[t])
        if best_e is None or e > best_e:  # strict '>': the first (smallest) t keeps ties
            best_e = e
            best_t = t
    assert best_t is not None  # unreachable -- mask.any() already checked above
    return best_t


# ---------------------------------------------------------------------------
# Metrics: exact_step / within_pm1.
# ---------------------------------------------------------------------------


class LocalisationScore(NamedTuple):
    """PROTOCOL.md §4.4's two C2 metrics for one instance. Field names match
    `results/localisation.csv`'s declared columns
    (docs/rock4-registry-schemas.md)."""

    exact_step: bool
    within_pm1: bool


def score(predicted: int, ground_truth: int) -> LocalisationScore:
    """`within_pm1` is a plain absolute difference -- deliberately not a
    circular/modular one, so a witness at step 0 or at the last unmasked
    step has a *truncated* neighbourhood, never one that wraps around the
    other end of the trace."""
    return LocalisationScore(
        exact_step=predicted == ground_truth,
        within_pm1=abs(predicted - ground_truth) <= 1,
    )


# ---------------------------------------------------------------------------
# Population selection: single-violation T2/T3 only.
# ---------------------------------------------------------------------------


def _tier_of(verdict: Verdict) -> str:
    """Tier derived from the verdict itself, never trusted from a caller
    label -- the same `"never:"` / `"respond:"` convention
    `census.semantic_signature` and `witness.TierWitness` already use,
    restated here as a tiny private check rather than imported: importing
    `census.py` would pull in an unrelated, much larger computation
    (canonical state paths, monitor compilation) for one string-prefix
    test."""
    if verdict.valid:
        return "pos"
    if verdict.violated == "transition":
        return "t1"
    if (verdict.violated or "").startswith("never:"):
        return "t2"
    if (verdict.violated or "").startswith("respond:"):
        return "t3"
    return "other"  # defensive: a bare Reach in `spec.properties`, not produced by this corpus


def is_c2_eligible(spec: Spec, trace: Trace) -> bool:
    """PROTOCOL.md §4.4 population: single-violation T2/T3 instances only
    (T1 excluded, multi-slot excluded). See module docstring for why T1
    needs its own check rather than falling out of the slot count alone."""
    verdict = check(spec, trace)
    if _tier_of(verdict) not in ("t2", "t3"):
        return False
    return len(violated_property_ids(spec, trace)) == 1


# ---------------------------------------------------------------------------
# The position-only baseline.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WitnessExample:
    """One C2-eligible instance: just enough to fit or score the
    position-only baseline against. `witness` is always a fresh
    `Verdict.violation_index` (see `witness_example` below), never
    `Record.corrupted_index`."""

    tier: str
    horizon: int
    witness: int


@dataclass(frozen=True)
class PositionOnlyTable:
    """PROTOCOL.md §4.4's position-only baseline: the training-set modal
    witness position conditioned on `(tier, horizon)`. No trace access, no
    spec access -- `predict` only ever consults `tier`/`horizon`. Carries no
    checkpoint or seed, so it is identical across every `checkpoint_seed`
    (docs/rock4-registry-schemas.md)."""

    table: Mapping[tuple[str, int], int]

    @property
    def table_hash(self) -> str:
        """Stable regardless of dict insertion order -- same recipe as
        `config.FrozenConfig.config_hash`: canonical JSON over sorted keys,
        sha256."""
        canonical = {f"{tier}|{horizon}": position for (tier, horizon), position in self.table.items()}
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()

    def predict(self, tier: str, horizon: int) -> int:
        key = (tier, horizon)
        if key not in self.table:
            raise ValidationError(f"PositionOnlyTable.predict: no fitted cell for (tier, horizon)={key!r}")
        return self.table[key]


def fit_position_only(examples: Iterable[WitnessExample]) -> PositionOnlyTable:
    """Fit the modal `(tier, horizon) -> position` table (own design
    decision, not specified by §4.4: ties broken by highest count, then
    smallest position -- the same "smallest index wins" rule
    `predict_witness` uses for its own tie-break).

    **Train-only is the caller's contract, not something this function can
    check**: `WitnessExample` carries no split field, so R9 compliance means
    never passing a `test_structural` instance in here -- exactly like
    `pairs.build_training_pairs(corpus, split)` takes its split from the
    caller rather than guessing it.
    """
    votes: dict[tuple[str, int], Counter[int]] = {}
    for example in examples:
        cell = (example.tier, example.horizon)
        votes.setdefault(cell, Counter())[example.witness] += 1
    if not votes:
        raise ValidationError("fit_position_only: no training examples given")

    table = {cell: min(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0] for cell, counter in votes.items()}
    return PositionOnlyTable(table=table)


def witness_example(spec: Spec, trace: Trace, horizon: int) -> WitnessExample | None:
    """`None` if `(spec, trace)` is not C2-eligible (`is_c2_eligible`);
    otherwise the `WitnessExample` `fit_position_only`/`score` consume.
    `witness` is always `check(spec, trace).violation_index` -- never a
    `corrupted_index`, which this function never even receives."""
    if not is_c2_eligible(spec, trace):
        return None
    verdict = check(spec, trace)
    return WitnessExample(tier=_tier_of(verdict), horizon=horizon, witness=verdict.violation_index)
