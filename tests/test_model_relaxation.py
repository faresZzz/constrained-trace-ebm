"""PROTOCOL.md §5's two acceptance criteria, measured on L3's energy.

`tests/test_relaxation.py` covers everything §5 freezes *around* these numbers
(base logits, tie-break, temperatures, the committed batch id). This file
measures the two numbers themselves, which need a model:

1. **Vertex equality** -- at exact one-hot inputs, the soft path's energy equals
   the hard path's to `1e-5` absolute.
2. **Interior consistency** -- Spearman `>= 0.95` between soft and hard energy
   rankings on the frozen batch at `tau = 0.5`.

**These are properties of the computation path, not of training**, so they are
measured on freshly initialised weights. A trained checkpoint would test the
same identity with more expensive machinery and no extra information -- and
measuring them *before* training is what makes them a precondition rather than a
post-hoc observation.

The seed is fixed so the measured numbers are reproducible; the criteria must
hold for any weights, so the test also sweeps several seeds rather than resting
on one lucky draw.
"""

from __future__ import annotations

import pytest
import torch

from constrained_trace_ebm import dataset
from constrained_trace_ebm import relaxation as R
from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
    state_marginal,
)
from constrained_trace_ebm.fsm import T_MAX
from constrained_trace_ebm.model import EnergyModel


@pytest.fixture(scope="module")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


@pytest.fixture(scope="module")
def batch(corpus: dataset.FrozenCorpus) -> R.ConsistencyBatch:
    frozen = R.consistency_batch(corpus)
    assert frozen.batch_id == R.FROZEN_BATCH_ID  # §5: the batch may not move
    return frozen


def _energy(model: EnergyModel, spec, trace: tuple[str, ...], event_dist: torch.Tensor, marginal: torch.Tensor) -> float:
    """One trace through the model, padded to `T_MAX` with a step mask so every
    horizon in the batch is scored by the identical code path."""
    horizon = len(trace)
    features = encode_spec(spec)

    padded_events = torch.zeros(1, T_MAX, event_dist.shape[1], dtype=torch.float64)
    padded_events[0, :horizon] = event_dist
    padded_marginal = torch.zeros(1, T_MAX + 1, marginal.shape[1], dtype=torch.float64)
    padded_marginal[0, : horizon + 1] = marginal
    step_mask = torch.zeros(1, T_MAX, dtype=torch.float64)
    step_mask[0, :horizon] = 1.0

    out = model(
        padded_events,
        step_mask,
        state_marginal=padded_marginal,
        spec_transitions=features.transitions.unsqueeze(0),
        spec_labels=features.labels.unsqueeze(0),
        spec_properties=features.properties.unsqueeze(0),
        slot_mask=features.slot_mask.unsqueeze(0),
    )
    return out.energy.item()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vertex_equality_at_exact_one_hot_inputs(batch: R.ConsistencyBatch, seed: int) -> None:
    """§5 criterion 1. Evaluated **at** the simplex vertex, not as a small-`tau`
    limit: a soft path that is subtly wrong converges to the right answer in the
    limit and hides there, so the limit is removed."""
    torch.manual_seed(seed)
    model = EnergyModel(arm="global")
    model.eval()

    worst = 0.0
    with torch.no_grad():
        for pair, trace in zip(batch.pairs, batch.traces):
            one_hot = encode_events(trace)
            soft = _energy(model, pair.spec, trace, one_hot, state_marginal(pair.spec.fsm, one_hot))
            hard = _energy(model, pair.spec, trace, one_hot, hard_state_marginal(pair.spec.fsm, trace))
            worst = max(worst, abs(soft - hard))

    print(f"\nseed {seed}: vertex max |E_soft - E_hard| = {worst!r}")
    assert worst <= R.VERTEX_TOLERANCE, f"vertex equality {worst} exceeds {R.VERTEX_TOLERANCE}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_interior_consistency_spearman_at_tau_half(batch: R.ConsistencyBatch, seed: int) -> None:
    """§5 criterion 2, on the frozen batch, at the frozen temperature."""
    torch.manual_seed(seed)
    model = EnergyModel(arm="global")
    model.eval()

    soft_energies: list[float] = []
    hard_energies: list[float] = []
    with torch.no_grad():
        for pair, trace in zip(batch.pairs, batch.traces):
            relaxed = R.tempered(R.base_logits(trace), R.INTERIOR_TEMPERATURE)
            soft_energies.append(_energy(model, pair.spec, trace, relaxed, state_marginal(pair.spec.fsm, relaxed)))
            one_hot = encode_events(trace)
            hard_energies.append(
                _energy(model, pair.spec, trace, one_hot, hard_state_marginal(pair.spec.fsm, trace))
            )

    rho = R.spearman(soft_energies, hard_energies)
    print(f"\nseed {seed}: Spearman(soft@tau=0.5, hard) = {rho:.6f} over {len(batch)} traces")
    assert rho >= R.SPEARMAN_FLOOR, f"Spearman {rho} below §5's floor {R.SPEARMAN_FLOOR}"


def test_snapped_relaxation_recovers_the_paired_hard_trace(batch: R.ConsistencyBatch) -> None:
    """§5's hard pairing: every soft input is paired **by id** with the hard
    trace it was built from. Asserted over the whole batch at every declared
    temperature, so the pairing cannot silently drift."""
    for pair, trace in zip(batch.pairs, batch.traces):
        logits = R.base_logits(trace)
        for tau in R.TEMPERATURES:
            assert R.snap(R.tempered(logits, tau)) == trace, (pair.pair_hash, tau)
