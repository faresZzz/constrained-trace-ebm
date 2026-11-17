"""Jalon 1, step 5: M2 (number and marks) and the learned controls C0, C1', C2.

Each check runs on the real code (must pass) and on a broken copy (must fail
with AssertionError): project rule 31.
"""

from __future__ import annotations

import random

import pytest
import torch

from constrained_trace_ebm import option_e as E
from constrained_trace_ebm import train
from constrained_trace_ebm.dataset import load_corpus
from constrained_trace_ebm.features import _K_OFFSET, _RESPONSE_OFFSET, _TRIGGER_OFFSET
from constrained_trace_ebm.fsm import Trace
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.model_v2 import RecursiveEnergy
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.pairs import PrefixPair


@pytest.fixture(scope="module")
def setup():
    """One corpus rule judged at every deadline 4..12 on one W = 1 trace: a batch of 9 inputs."""
    corpus = load_corpus()
    spec_id = min(corpus.specs)
    record = corpus.specs[spec_id]
    events = E.WalkTable(record.spec, 22).sample(6, False, random.Random(0))
    specs = {planning_hash(E.spec_at(record.spec, k)): E.spec_at(record.spec, k) for k in range(4, 13)}
    batch = [PrefixPair(f"t{k}", sid, record.fsm_hash, "registry", 22, "matched", 22, events, events, None, None)
             for k, sid in zip(range(4, 13), specs)]
    assert check(E.spec_at(record.spec, 6), Trace(events=events)).valid
    cache = train.FeatureCache(corpus, specs)
    return cache, batch


def _inputs(setup, arm="global"):
    cache, batch = setup
    return train._stack(cache, batch, "positive", arm)


# ---------------------------------------------------------------- M2: number against marks


def _check_encodings(setup, marks_model: RecursiveEnergy) -> None:
    """Marks: the number is gone from the slot and k unpadded marks remain. Number: no marks, k / 10 kept.
    Both: same parameters, so the only difference is how the deadline is written."""
    inputs = _inputs(setup)
    number = RecursiveEnergy(marks=False)
    assert [n for n, _ in number.named_parameters()] == [n for n, _ in marks_model.named_parameters()]
    tokens_n, pad_n, _ = number._tokens(**inputs)
    tokens_m, pad_m, _ = marks_model._tokens(**inputs)
    k = torch.arange(4, 13)
    assert tokens_m.shape[1] - tokens_n.shape[1] == 12  # 12 mark slots
    assert ((~pad_m).sum(1) - (~pad_n).sum(1)).tolist() == k.tolist()  # k live marks
    # the 9 inputs share the rule except k: the property tokens differ with the number, never with the marks
    assert not torch.allclose(tokens_n[:, 1:4], tokens_n[:1, 1:4].expand(9, -1, -1))
    assert torch.allclose(tokens_m[:, 1:4], tokens_m[:1, 1:4].expand(9, -1, -1))


def test_marks_and_number_differ_only_in_the_deadline(setup) -> None:
    _check_encodings(setup, RecursiveEnergy(marks=True))


class _LeakyMarks(RecursiveEnergy):
    """Writes the marks but forgets to remove the number from the slot."""

    def _tokens(self, **inputs):
        tokens, pad, n = super()._tokens(**inputs)
        return torch.cat([tokens[:, :1], self.slot(inputs["spec_properties"]), tokens[:, 4:]], 1), pad, n


def test_encodings_check_rejects_leaky_marks(setup) -> None:
    with pytest.raises(AssertionError):
        _check_encodings(setup, _LeakyMarks(marks=True))


def _check_modes(setup, model) -> None:
    """Training: one energy per outer loop (deep supervision). Evaluation: deterministic, one energy."""
    inputs = _inputs(setup)
    torch.manual_seed(0)
    model.train()
    assert model(**inputs).energy.shape == (8, 9)
    model.eval()
    a, b = model(**inputs).energy, model(**inputs).energy
    assert a.shape == (9,) and torch.equal(a, b)


def test_modes(setup) -> None:
    _check_modes(setup, RecursiveEnergy(marks=True))


class _NoisyEval(RecursiveEnergy):
    def forward(self, *args, **kwargs):  # leaves the random start and the noise on at evaluation
        self.training, was = True, self.training
        try:
            out = super().forward(*args, **kwargs)
        finally:
            self.training = was
        return type(out)(energy=out.energy[-1], step_property_energy=out.step_property_energy)


def test_modes_check_rejects_noisy_evaluation(setup) -> None:
    with pytest.raises(AssertionError):
        _check_modes(setup, _NoisyEval(marks=True))


# ---------------------------------------------------------------- the learned controls


def _check_controls(setup, mask=train._mask_control) -> None:
    base = _inputs(setup)

    def masked(arm):
        inputs = {k: v.clone() for k, v in base.items()}
        mask(inputs, arm)
        return inputs

    c0, c1p, c2 = masked("c0"), masked("c1p"), masked("c2")
    for key, value in c0.items():  # C0: the 9 deadlines give 9 identical inputs
        assert torch.equal(value, value[:1].expand_as(value)), key
    assert not c1p["event_dist"].any() and not c1p["state_marginal"].any()
    assert torch.equal(c1p["spec_properties"], base["spec_properties"])
    assert not c2["spec_properties"][:, :, _TRIGGER_OFFSET:_K_OFFSET].any()
    assert torch.equal(c2["spec_properties"][:, :, _K_OFFSET], base["spec_properties"][:, :, _K_OFFSET])
    assert base["spec_properties"][:, :, _TRIGGER_OFFSET:_RESPONSE_OFFSET].any()  # there was something to hide


def test_controls_hide_what_they_say(setup) -> None:
    _check_controls(setup)


def test_controls_check_rejects_c0_hiding_only_the_machine(setup) -> None:
    def machine_only(inputs, arm):
        if arm == "c0":
            for key in ("spec_transitions", "spec_labels"):
                inputs[key] = torch.zeros_like(inputs[key])
        else:
            train._mask_control(inputs, arm)

    with pytest.raises(AssertionError):
        _check_controls(setup, machine_only)


# ---------------------------------------------------------------- the recursion settles


def _check_state_bounded(setup, model) -> None:
    """|u| after 32 iterations stays within twice its value after 4: the fixed-point update converges."""
    inputs = _inputs(setup)
    model.eval()
    e_x, pad, _ = model._tokens(**inputs)
    u, norms = torch.zeros_like(e_x), []
    with torch.no_grad():
        for _ in range(32):
            u = u + (1 - model.lam) * (model._f(u + e_x, pad) - u)
            norms.append(u.norm(dim=-1).mean().item())
    assert norms[-1] < 2 * norms[3], norms[::4]


def test_state_bounded(setup) -> None:
    _check_state_bounded(setup, RecursiveEnergy(marks=True))


class _NoOutNorm(RecursiveEnergy):
    def _f(self, x, pad):  # the block as first written: residual path, no output norm
        for layer in self.block:
            x = layer(x, pad)
        return x


def test_state_bounded_rejects_block_without_output_norm(setup) -> None:
    with pytest.raises(AssertionError):
        _check_state_bounded(setup, _NoOutNorm(marks=True))
