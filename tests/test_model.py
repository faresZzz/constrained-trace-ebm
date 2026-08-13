"""Tests for `model.py`, L3's energy network (Rock 3, R3.2a).

Structure mirrors `test_features.py`: a structural import-hygiene test first
(R4, mechanical rather than trusting the docstring), then one test per
numbered requirement in the task brief, in order. Two things are worth
knowing before reading the gradient tests:

**A bug in `features.state_marginal`, found while writing this file and since
fixed.** Its propagation filled a preallocated buffer with in-place row
assignments (`marginal[t + 1] = ...`), which bumped the buffer's autograd
version counter and made `backward()` raise *"one of the variables needed for
gradient computation has been modified by an inplace operation"* at **every**
horizon, `T = 1` included. Nothing failed loudly: forward values were correct,
mass was conserved, and vertex agreement was exact -- only the gradient path was
dead, and only Rock 5 would eventually have noticed. The propagation now
accumulates rows in a list and stacks once, and
`test_state_marginal_is_differentiable_in_the_event_distribution` covers the
whole horizon range so a partial fix cannot pass. The gradient tests below feed
`state_marginal` from the **same** graph as `event_dist`, deliberately: a
detached copy would let a broken marginal hide behind a passing test, which is
precisely how this went unnoticed.

**Every numeric check below reports the *measured* max error, not just a
pass/fail**, per the task's "report failures with exact numbers rather than
tuning anything to hide them".
"""

from __future__ import annotations

import ast
import inspect

import pytest
import torch

from constrained_trace_ebm.config import (
    Architecture,
    N_EVENTS,
    PROPERTY_SLOTS,
    STATE_SLOTS,
    assert_capacity_matched,
    assert_within_parameter_limit,
)
from constrained_trace_ebm.features import encode_events, encode_spec, hard_state_marginal, state_marginal
from constrained_trace_ebm.fsm import Spec, arbiter, handshake
import constrained_trace_ebm.model as model_module
from constrained_trace_ebm.model import EnergyModel, EnergyOutput, EVENT_ONLY_D_FF
from constrained_trace_ebm.properties import Never, Reach
from constrained_trace_ebm.validate import ValidationError

# ---------------------------------------------------------------------------
# Fixtures: three specs (1, 2, 3 property slots), built from the existing
# FSM families rather than invented from scratch (fsm.py already carries the
# permissive/reachable-violation guarantees `tests/test_fsm.py` checks).
# ---------------------------------------------------------------------------


def _one_slot_spec() -> Spec:
    """`handshake`'s FSM, keeping only its `Never` -- P_MIN=1 is legal."""
    base = handshake(k=4)
    return Spec(fsm=base.fsm, properties=(Never(frozenset({"error"})),))


def _two_slot_spec() -> Spec:
    """`handshake` carries exactly two properties, no goal."""
    return handshake(k=4)


def _three_slot_spec() -> Spec:
    """`arbiter`'s two properties plus a goal -- 2 + 1 = P_MAX = 3 slots."""
    base = arbiter(n_clients=2, k=4)
    return Spec(fsm=base.fsm, properties=base.properties, goal=Reach(frozenset({"idle"}), k=5))


def _batch(spec: Spec, events_list: list[tuple[str, ...]]) -> dict[str, torch.Tensor]:
    """Pad a list of concrete traces under one shared spec into batched
    `EnergyModel.forward` keyword arguments."""
    horizons = [len(events) for events in events_list]
    horizon = max(horizons)
    batch = len(events_list)
    spec_features = encode_spec(spec)

    event_dist = torch.zeros(batch, horizon, N_EVENTS, dtype=torch.float64)
    marginal = torch.zeros(batch, horizon + 1, STATE_SLOTS, dtype=torch.float64)
    step_mask = torch.zeros(batch, horizon, dtype=torch.float64)
    for b, events in enumerate(events_list):
        t = len(events)
        dist = encode_events(events)
        event_dist[b, :t] = dist
        marginal[b, : t + 1] = state_marginal(spec.fsm, dist)
        step_mask[b, :t] = 1.0

    return dict(
        event_dist=event_dist,
        step_mask=step_mask,
        state_marginal=marginal,
        spec_transitions=spec_features.transitions.unsqueeze(0).expand(batch, -1, -1, -1).clone(),
        spec_labels=spec_features.labels.unsqueeze(0).expand(batch, -1, -1).clone(),
        spec_properties=spec_features.properties.unsqueeze(0).expand(batch, -1, -1).clone(),
        slot_mask=spec_features.slot_mask.unsqueeze(0).expand(batch, -1).clone(),
    )


def _explicit_energy(out: EnergyOutput, step_mask: torch.Tensor, slot_mask: torch.Tensor | None) -> torch.Tensor:
    """The reference computation test 3/4 check `out.energy` against,
    reimplemented independently of `EnergyModel.forward`'s own masking so a
    masking bug there cannot also be baked into the "expected" value."""
    if slot_mask is None:  # event_only: P = 1, no property-slot masking concept
        gate = step_mask.unsqueeze(-1)
    else:
        gate = step_mask.unsqueeze(-1) * slot_mask.unsqueeze(1)
    return (out.step_property_energy * gate).sum(dim=(1, 2))


# ---------------------------------------------------------------------------
# 1. Import hygiene (R4, structural). Exact forbidden list from the task
#    brief: monitors, soft, dataset, identity, census (not the same list as
#    features.py's own -- that one also names oracle; this file follows the
#    brief literally rather than substituting its own judgement).
# ---------------------------------------------------------------------------


def test_model_module_never_imports_forbidden_modules() -> None:
    tree = ast.parse(inspect.getsource(model_module))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}

    forbidden = ("monitors", "soft", "dataset", "identity", "census")
    offenders = [name for name in imported for bad in forbidden if bad in name]
    assert not offenders, f"model.py imports forbidden module(s): {offenders}"


# ---------------------------------------------------------------------------
# 2. Parameter counts.
# ---------------------------------------------------------------------------


def test_global_arm_under_parameter_limit() -> None:
    n = EnergyModel(arm="global").num_parameters()
    assert_within_parameter_limit(n)  # raises if >= 1,000,000


def test_event_only_capacity_matched_within_band() -> None:
    global_params = EnergyModel(arm="global").num_parameters()
    control_params = EnergyModel(arm="event_only").num_parameters()
    ratio = assert_capacity_matched(global_params, control_params)  # raises outside [0.95, 1.05]
    print(f"global={global_params} event_only(d_ff={EVENT_ONLY_D_FF})={control_params} ratio={ratio:.4f}")


def test_local_window_matches_global_parameter_count_and_shapes() -> None:
    """C3's whole premise: identical weights, identical shapes, not just an
    identical total count (two different shapes could sum to the same
    total)."""
    global_model = EnergyModel(arm="global")
    local_model = EnergyModel(arm="local_window")
    assert local_model.num_parameters() == global_model.num_parameters()

    global_shapes = {name: tuple(p.shape) for name, p in global_model.named_parameters()}
    local_shapes = {name: tuple(p.shape) for name, p in local_model.named_parameters()}
    assert global_shapes == local_shapes


# ---------------------------------------------------------------------------
# 3. E equals the explicit sum of unmasked e_{t,p}: 1/2/3 property slots x
#    horizons 14/22/30.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec_builder", [_one_slot_spec, _two_slot_spec, _three_slot_spec])
@pytest.mark.parametrize("horizon", [14, 22, 30])
def test_energy_equals_explicit_sum_of_grid(spec_builder, horizon: int) -> None:
    spec = spec_builder()
    torch.manual_seed(0)
    model = EnergyModel(arm="global")
    model.eval()
    inputs = _batch(spec, [("tick",) * horizon])

    out = model(**inputs)
    expected = _explicit_energy(out, inputs["step_mask"], inputs["slot_mask"])
    max_err = (out.energy - expected).abs().max().item()
    assert max_err <= 1e-6, f"max error {max_err} for {spec_builder.__name__} @ horizon={horizon}"


# ---------------------------------------------------------------------------
# 4. Padding invariance.
# ---------------------------------------------------------------------------


def test_padding_invariance() -> None:
    spec = _two_slot_spec()
    torch.manual_seed(0)
    model = EnergyModel(arm="global")
    model.eval()

    real_horizon = 14
    padded_horizon = 30
    events = ("tick",) * real_horizon

    unpadded = _batch(spec, [events])
    out_unpadded = unpadded_out = model(**unpadded)

    spec_features = encode_spec(spec)
    dist = encode_events(events)
    event_dist = torch.zeros(1, padded_horizon, N_EVENTS, dtype=torch.float64)
    event_dist[0, :real_horizon] = dist
    marginal = torch.zeros(1, padded_horizon + 1, STATE_SLOTS, dtype=torch.float64)
    marginal[0, : real_horizon + 1] = state_marginal(spec.fsm, dist)
    step_mask = torch.zeros(1, padded_horizon, dtype=torch.float64)
    step_mask[0, :real_horizon] = 1.0

    out_padded = model(
        event_dist,
        step_mask,
        state_marginal=marginal,
        spec_transitions=spec_features.transitions.unsqueeze(0),
        spec_labels=spec_features.labels.unsqueeze(0),
        spec_properties=spec_features.properties.unsqueeze(0),
        slot_mask=spec_features.slot_mask.unsqueeze(0),
    )

    max_err = (out_unpadded.energy - out_padded.energy).abs().max().item()
    assert max_err <= 1e-6, f"padding changed E by {max_err}"

    pad_contribution = (
        out_padded.step_property_energy[:, real_horizon:, :] * step_mask[:, real_horizon:].unsqueeze(-1)
    ).sum()
    assert pad_contribution.item() == 0.0, f"padded steps contributed {pad_contribution.item()} to E, not exactly 0"


# ---------------------------------------------------------------------------
# 5. Gradients: finite w.r.t. the event distribution and every parameter.
#    See module docstring for why `state_marginal` is detached in the
#    "w.r.t. event_dist" checks for the state/spec-consuming arms.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 3, 14, 30])
def test_state_marginal_is_differentiable_in_the_event_distribution(horizon: int) -> None:
    """The state marginal is on L3's gradient path and on Rock 5's
    (`PROTOCOL.md` §6.2 optimises relaxed events straight through it), so a
    marginal that cannot backpropagate is not a limitation to route around --
    it is a broken input.

    This regressed once: the propagation wrote rows in place into a preallocated
    buffer, which bumped its autograd version counter, and `backward()` raised
    *"one of the variables needed for gradient computation has been modified by
    an inplace operation"* at **every** horizon, `T = 1` included. Parametrised
    over the corpus's horizon range so a partial fix cannot pass.
    """
    spec = _two_slot_spec()
    z = torch.zeros(horizon, N_EVENTS, dtype=torch.float64, requires_grad=True)
    marginal = state_marginal(spec.fsm, torch.softmax(z, dim=-1))
    marginal.sum().backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("arm", ["global", "event_only", "local_window"])
def test_gradients_finite_wrt_every_parameter(arm: str) -> None:
    spec = _two_slot_spec()
    torch.manual_seed(0)
    model = EnergyModel(arm=arm)
    model.eval()
    events = ("tick",) * 14
    if arm == "event_only":
        event_dist = encode_events(events)
        out = model(event_dist.unsqueeze(0), torch.ones(1, 14, dtype=torch.float64))
    else:
        inputs = _batch(spec, [events])
        out = model(**inputs)

    out.energy.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{arm}: no gradient reached parameter {name}"
        assert torch.isfinite(p.grad).all(), f"{arm}: non-finite gradient in parameter {name}"


@pytest.mark.parametrize("arm", ["global", "event_only", "local_window"])
def test_gradients_finite_wrt_event_dist(arm: str) -> None:
    spec = _two_slot_spec()
    torch.manual_seed(0)
    model = EnergyModel(arm=arm)
    model.eval()
    events = ("tick",) * 14

    z = torch.zeros(14, N_EVENTS, dtype=torch.float64, requires_grad=True)
    event_dist = torch.softmax(z, dim=-1)
    step_mask = torch.ones(1, 14, dtype=torch.float64)

    if arm == "event_only":
        out = model(event_dist.unsqueeze(0), step_mask)
    else:
        # The state marginal shares `event_dist`'s autograd graph, so this
        # exercises *both* gradient paths into the model: the direct
        # `event_dist @ W_event` term and the state-marginal-mediated one.
        # Detaching here would have hidden a broken marginal behind a passing
        # test, which is exactly what happened before the in-place propagation
        # was fixed.
        spec_features = encode_spec(spec)
        marginal = state_marginal(spec.fsm, event_dist).unsqueeze(0)
        out = model(
            event_dist.unsqueeze(0),
            step_mask,
            state_marginal=marginal,
            spec_transitions=spec_features.transitions.unsqueeze(0),
            spec_labels=spec_features.labels.unsqueeze(0),
            spec_properties=spec_features.properties.unsqueeze(0),
            slot_mask=spec_features.slot_mask.unsqueeze(0),
        )

    out.energy.sum().backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all(), f"{arm}: non-finite gradient w.r.t. event logits"
    assert z.grad.abs().max().item() > 0.0, f"{arm}: gradient w.r.t. event_dist is identically zero"


def test_event_only_rejects_state_or_spec_inputs() -> None:
    """Runtime enforcement of §4.2, not just a naming convention: the
    control cannot be handed what it is being compared against for not
    seeing, even by a caller's mistake."""
    model = EnergyModel(arm="event_only")
    event_dist = encode_events(("tick",) * 14).unsqueeze(0)
    step_mask = torch.ones(1, 14, dtype=torch.float64)
    dummy_marginal = torch.zeros(1, 15, STATE_SLOTS, dtype=torch.float64)
    with pytest.raises(ValidationError):
        model(event_dist, step_mask, state_marginal=dummy_marginal)


def test_global_arm_requires_state_and_spec_inputs() -> None:
    model = EnergyModel(arm="global")
    event_dist = encode_events(("tick",) * 14).unsqueeze(0)
    step_mask = torch.ones(1, 14, dtype=torch.float64)
    with pytest.raises(ValidationError):
        model(event_dist, step_mask)  # missing state_marginal and spec tensors


# ---------------------------------------------------------------------------
# 6. Vertex behaviour: one-hot event_dist vs. the corresponding hard
#    marginal give identical energies.
# ---------------------------------------------------------------------------


def test_vertex_agreement_hard_vs_soft_marginal_at_a_hard_trace() -> None:
    spec = _two_slot_spec()
    events = ("tick",) * 22
    torch.manual_seed(0)
    model = EnergyModel(arm="global")
    model.eval()

    event_dist = encode_events(events)
    marginal_via_soft_path = state_marginal(spec.fsm, event_dist)
    marginal_via_hard_path = hard_state_marginal(spec.fsm, events)
    assert torch.equal(marginal_via_soft_path, marginal_via_hard_path)  # features.py's own guarantee

    spec_features = encode_spec(spec)
    step_mask = torch.ones(1, len(events), dtype=torch.float64)

    def energy_for(marginal: torch.Tensor) -> torch.Tensor:
        return model(
            event_dist.unsqueeze(0),
            step_mask,
            state_marginal=marginal.unsqueeze(0),
            spec_transitions=spec_features.transitions.unsqueeze(0),
            spec_labels=spec_features.labels.unsqueeze(0),
            spec_properties=spec_features.properties.unsqueeze(0),
            slot_mask=spec_features.slot_mask.unsqueeze(0),
        ).energy

    e_soft = energy_for(marginal_via_soft_path)
    e_hard = energy_for(marginal_via_hard_path)
    max_err = (e_soft - e_hard).abs().max().item()
    assert max_err == 0.0, f"vertex energies differ by {max_err}, expected exact equality"


# ---------------------------------------------------------------------------
# 7. Local mask really is local. Chosen approach: an end-to-end finite
#    perturbation on a 1-layer local_window instance, not a gradient check
#    and not a bare inspection of the mask tensor. Reasoning: asserting the
#    mask tensor's band structure in isolation would not catch
#    `forward` forgetting to actually apply it; a finite perturbation
#    exercises the real forward path and demands *exact* (not
#    approximately small) invariance for far positions, which is what a
#    hard -inf attention mask actually guarantees -- stronger than a
#    tolerance-based gradient check, and it sidesteps the
#    `state_marginal` autograd limitation entirely (no `.backward()` here).
# ---------------------------------------------------------------------------


def test_local_window_mask_blocks_information_beyond_the_band() -> None:
    spec = _two_slot_spec()
    torch.manual_seed(7)
    model = EnergyModel(arm="local_window", architecture=Architecture(layers=1))
    model.eval()

    horizon = 14
    spec_features = encode_spec(spec)
    torch.manual_seed(1)
    base = torch.rand(1, horizon, N_EVENTS, dtype=torch.float64)
    base = base / base.sum(dim=-1, keepdim=True)
    marginal = state_marginal(spec.fsm, base[0]).unsqueeze(0)
    step_mask = torch.ones(1, horizon, dtype=torch.float64)

    def run(event_dist: torch.Tensor) -> torch.Tensor:
        return model(
            event_dist,
            step_mask,
            state_marginal=marginal,
            spec_transitions=spec_features.transitions.unsqueeze(0),
            spec_labels=spec_features.labels.unsqueeze(0),
            spec_properties=spec_features.properties.unsqueeze(0),
            slot_mask=spec_features.slot_mask.unsqueeze(0),
        ).step_property_energy

    grid_before = run(base)
    t0 = 7
    perturbed = base.clone()
    perturbed[0, t0] = torch.tensor([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=torch.float64)
    grid_after = run(perturbed)

    diff = (grid_after - grid_before)[0].abs().amax(dim=-1)  # [T]
    far = [t for t in range(horizon) if abs(t - t0) > 1]
    near = [t for t in range(horizon) if abs(t - t0) <= 1]

    far_max_err = diff[far].max().item()
    assert far_max_err == 0.0, f"perturbing event {t0} changed a far step's energy by {far_max_err}"
    assert diff[near].max().item() > 0.0, "perturbation had no effect anywhere -- test would be vacuous"


# ---------------------------------------------------------------------------
# 8. Determinism.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["global", "event_only", "local_window"])
def test_determinism_same_seed_same_params_and_output(arm: str) -> None:
    torch.manual_seed(2026)
    model_a = EnergyModel(arm=arm)
    torch.manual_seed(2026)
    model_b = EnergyModel(arm=arm)

    for (name_a, p_a), (name_b, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert name_a == name_b
        assert torch.equal(p_a, p_b), f"{arm}: parameter {name_a} differs across identical seeds"

    model_a.eval()
    model_b.eval()
    events = ("tick",) * 14
    event_dist = encode_events(events).unsqueeze(0)
    step_mask = torch.ones(1, 14, dtype=torch.float64)

    if arm == "event_only":
        out_a = model_a(event_dist, step_mask)
        out_b = model_b(event_dist, step_mask)
    else:
        spec = _two_slot_spec()
        inputs = _batch(spec, [events])
        out_a = model_a(**inputs)
        out_b = model_b(**inputs)

    assert torch.equal(out_a.energy, out_b.energy)
    assert torch.equal(out_a.step_property_energy, out_b.step_property_energy)
