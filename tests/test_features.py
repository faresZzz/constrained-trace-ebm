"""Tests for `features.py`, L3's input encoder (Rock 3, R3.1a).

Every test here exists to defend one clause of R4 ("no monitor quantity ever
reaches L3") or of R5 ("bounds enforced at every entry, nothing truncated").
The two structural tests (import hygiene, forbidden-field deny-list) are the
ones that would catch a *future* regression, not just today's implementation
-- they are deliberately mechanical (AST parsing, dataclass field
introspection) rather than trusting a docstring's claim, mirroring
`test_optim.py`'s `test_optim_module_never_imports_oracle`.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect

import pytest
import torch

import constrained_trace_ebm.features as features_module
from constrained_trace_ebm import dataset
from constrained_trace_ebm.config import N_EVENTS, PROPERTY_SLOTS, STATE_SLOTS
from constrained_trace_ebm.features import (
    _TYPE_INDEX,
    _TYPE_OFFSET,
    N_ATOMIC_PROPS,
    SINK_ROW,
    SpecFeatures,
    encode_events,
    encode_spec,
    hard_state_marginal,
    relabel_states,
    state_marginal,
)
from constrained_trace_ebm.fsm import (
    FSM,
    K_MAX,
    MAX_STATES,
    SINK,
    T_MAX,
    Spec,
    arbiter,
    bounded_counter,
    handshake,
)
from constrained_trace_ebm.properties import Never, NextImplies, RespondWithin
from constrained_trace_ebm.validate import ValidationError

# ---------------------------------------------------------------------------
# 1. Import hygiene (R4, structural).
# ---------------------------------------------------------------------------


def test_features_module_never_imports_forbidden_modules() -> None:
    """Parses the module's own import statements -- see `test_optim.py`'s
    identical pattern for `optim.py`. A raw substring search over the
    docstring would false-positive on this module's own explanation of R4."""
    tree = ast.parse(inspect.getsource(features_module))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}

    forbidden = ("monitors", "dataset", "census", "oracle", "identity")
    offenders = [name for name in imported for bad in forbidden if bad in name]
    assert not offenders, f"features.py imports forbidden module(s): {offenders}"


# ---------------------------------------------------------------------------
# 2. Forbidden field names (R4, structural).
# ---------------------------------------------------------------------------


def test_spec_features_exposes_no_forbidden_field_names() -> None:
    forbidden = {
        "fsm_hash",
        "safety_hash",
        "spec_id",
        "near_cluster_id",
        "split",
        "tuning_split",
        "tier",
        "role",
        "witness_index",
        "pair_hash",
    }
    names = {f.name for f in dataclasses.fields(SpecFeatures)}
    hit = names & forbidden
    assert not hit, f"SpecFeatures exposes forbidden field(s): {hit}"


# ---------------------------------------------------------------------------
# 3. Sink: shape, mass conservation, no negative index, absorption.
# ---------------------------------------------------------------------------


def test_sink_row_is_a_positive_named_constant_distinct_from_sink() -> None:
    # SINK (-1, fsm.py) is a sentinel that must never itself be a tensor
    # index; SINK_ROW (10) is what every place below substitutes for it.
    assert SINK == -1
    assert SINK_ROW == MAX_STATES == 10
    assert SINK_ROW != SINK
    assert SINK_ROW >= 0


def test_state_marginal_shape_and_exact_mass_conservation() -> None:
    torch.manual_seed(0)
    fsm = arbiter(n_clients=2, k=4).fsm
    horizon = 12
    logits = torch.randn(horizon, N_EVENTS, dtype=torch.float64)
    event_dist = torch.softmax(logits, dim=-1)  # a genuinely fractional per-step distribution

    marginal = state_marginal(fsm, event_dist)
    assert marginal.shape == (horizon + 1, STATE_SLOTS)

    mass = marginal.sum(dim=-1)
    max_mass_error = (mass - 1.0).abs().max().item()
    assert max_mass_error < 1e-12, f"mass conservation error {max_mass_error:e} >= 1e-12"
    assert torch.all(marginal >= 0.0)


def test_undefined_event_routes_mass_to_sink_row_and_it_stays_there() -> None:
    # Same fixture as test_fsm.py's SINK test: from handshake(), "rel1" is
    # undefined at state 1, so derive_states gives (0, 1, SINK, SINK).
    fsm = handshake().fsm
    events = ("req0", "rel1", "tick")

    hard = hard_state_marginal(fsm, events)
    assert hard.shape == (4, STATE_SLOTS)
    assert hard[0, 0] == 1.0
    assert hard[1, 1] == 1.0
    assert hard[2, SINK_ROW] == 1.0
    assert hard[3, SINK_ROW] == 1.0  # stays there

    soft = state_marginal(fsm, encode_events(events))
    assert torch.equal(soft, hard)


# ---------------------------------------------------------------------------
# 4. Vertex agreement: soft marginal on one-hot input == hard marginal, exactly.
# ---------------------------------------------------------------------------


def test_vertex_agreement_soft_equals_hard_exactly_on_one_hot_input() -> None:
    fixtures = [
        (arbiter(n_clients=2, k=4).fsm, ("req0", "req1", "tick", "rel0", "reset")),
        (handshake(k=4).fsm, ("req0", "rel0", "tick", "req0")),  # legal, then a repeat req0 -> error state
        (bounded_counter(n=5, k=4).fsm, ("tick", "tick", "tick", "tick", "tick")),  # runs into overflow/error
        (handshake().fsm, ("req0", "rel1", "tick")),  # drives into SINK
    ]
    max_error = 0.0
    for fsm, events in fixtures:
        hard = hard_state_marginal(fsm, events)
        soft = state_marginal(fsm, encode_events(events))
        assert soft.shape == hard.shape
        assert torch.equal(soft, hard)
        max_error = max(max_error, (soft - hard).abs().max().item())

    assert max_error == 0.0


# ---------------------------------------------------------------------------
# 5. Padded states carry zero mass.
# ---------------------------------------------------------------------------


def test_padded_states_carry_zero_mass() -> None:
    spec = bounded_counter(n=6, k=4)  # n_states = 8, so rows 8 and 9 are padding
    fsm = spec.fsm
    assert fsm.n_states == 8

    torch.manual_seed(1)
    horizon = 9
    event_dist = torch.softmax(torch.randn(horizon, N_EVENTS, dtype=torch.float64), dim=-1)
    soft = state_marginal(fsm, event_dist)
    assert torch.equal(soft[:, fsm.n_states:MAX_STATES], torch.zeros(horizon + 1, MAX_STATES - fsm.n_states, dtype=torch.float64))

    events = ("tick",) * horizon
    hard = hard_state_marginal(fsm, events)
    assert torch.equal(hard[:, fsm.n_states:MAX_STATES], torch.zeros(horizon + 1, MAX_STATES - fsm.n_states, dtype=torch.float64))

    features = encode_spec(spec)
    assert torch.equal(
        features.labels[fsm.n_states:MAX_STATES], torch.zeros(MAX_STATES - fsm.n_states, N_ATOMIC_PROPS, dtype=torch.float64)
    )
    assert torch.equal(
        features.transitions[fsm.n_states:MAX_STATES],
        torch.zeros(MAX_STATES - fsm.n_states, N_EVENTS, STATE_SLOTS, dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# 6. Relabelling.
# ---------------------------------------------------------------------------


def test_relabel_states_matches_a_manually_permuted_encoding() -> None:
    spec = handshake(k=4)  # 4 states
    n = spec.fsm.n_states
    permutation = [1, 0, 3, 2]  # a derangement of range(4)

    relabelled = relabel_states(spec, permutation)
    assert relabelled.fsm.initial == permutation[spec.fsm.initial]

    original = encode_spec(spec)
    permuted = encode_spec(relabelled)

    # Properties/goal are untouched: they name events and propositions, never
    # state ids.
    assert torch.equal(original.properties, permuted.properties)
    assert torch.equal(original.slot_mask, permuted.slot_mask)

    # Extend the permutation to the full STATE_SLOTS axis (sink and padded
    # rows are fixed points), then build the inverse for gather-style
    # indexing: expected[d] = original[inv[d]].
    perm_full = list(range(STATE_SLOTS))
    for old, new in enumerate(permutation):
        perm_full[old] = new
    inv_full = [0] * STATE_SLOTS
    for old, new in enumerate(perm_full):
        inv_full[new] = old
    inv_idx = torch.tensor(inv_full)

    expected_labels = original.labels[inv_idx]
    assert torch.equal(permuted.labels, expected_labels)

    expected_transitions = original.transitions[inv_idx][:, :, inv_idx]
    assert torch.equal(permuted.transitions, expected_transitions)

    # And an independent, non-tensor sanity check on a couple of concrete edges.
    for (state, event), target in spec.fsm.transitions.items():
        assert relabelled.fsm.transitions[(permutation[state], event)] == permutation[target]
    for state, labels in spec.fsm.labels.items():
        assert relabelled.fsm.labels[permutation[state]] == labels
    assert n == relabelled.fsm.n_states


def test_relabel_states_rejects_a_non_bijection() -> None:
    spec = handshake(k=4)
    with pytest.raises(ValidationError):
        relabel_states(spec, [0, 0, 1, 2])  # not a bijection on range(4)


# ---------------------------------------------------------------------------
# 7. Bounds (R5): each violation raises ValidationError naming the bound.
# ---------------------------------------------------------------------------


def test_over_t_max_trace_raises() -> None:
    events = ("tick",) * (T_MAX + 1)
    with pytest.raises(ValidationError, match="T_MAX"):
        encode_events(events)
    with pytest.raises(ValidationError, match="T_MAX"):
        hard_state_marginal(handshake().fsm, events)
    with pytest.raises(ValidationError, match="T_MAX"):
        state_marginal(handshake().fsm, torch.zeros(T_MAX + 1, N_EVENTS, dtype=torch.float64))


def test_over_max_states_fsm_raises() -> None:
    bad_fsm = FSM(n_states=MAX_STATES + 1, transitions={}, initial=0, labels={})
    bad_spec = Spec(fsm=bad_fsm, properties=(Never(frozenset({"grant0"})),))
    with pytest.raises(ValidationError, match=r"MAX_STATES|n_states"):
        encode_spec(bad_spec)
    with pytest.raises(ValidationError, match=r"MAX_STATES|n_states"):
        hard_state_marginal(bad_fsm, ("tick",))
    with pytest.raises(ValidationError, match=r"MAX_STATES|n_states"):
        state_marginal(bad_fsm, torch.zeros(1, N_EVENTS, dtype=torch.float64))


def test_over_k_max_deadline_raises() -> None:
    fsm = handshake().fsm
    bad_spec = Spec(fsm=fsm, properties=(RespondWithin("req0", "grant0", k=K_MAX + 1),))
    with pytest.raises(ValidationError, match=rf"out of range \[1, {K_MAX}\]"):
        encode_spec(bad_spec)


def test_over_p_max_property_list_raises() -> None:
    fsm = handshake().fsm
    bad_spec = Spec(
        fsm=fsm,
        properties=(
            Never(frozenset({"grant0"})),
            Never(frozenset({"idle"})),
            Never(frozenset({"busy"})),
            Never(frozenset({"error"})),
        ),
    )
    with pytest.raises(ValidationError, match=r"P_MAX|property slots"):
        encode_spec(bad_spec)


def test_next_implies_raises_not_implemented_rather_than_being_dropped() -> None:
    fsm = handshake().fsm
    spec = Spec(fsm=fsm, properties=(NextImplies("req0", "busy"),))
    with pytest.raises(NotImplementedError):
        encode_spec(spec)


# ---------------------------------------------------------------------------
# 8. The C1-int input invariant (PROTOCOL.md §4.1) -- the most important test.
# ---------------------------------------------------------------------------


def test_c1_int_registry_dynamics_are_bit_identical_across_spec_a_and_spec_b() -> None:
    """For every quadruple in the frozen 30-root C1-int registry, spec_a and
    spec_b share the identical FSM and labelling and differ only in one
    `Never` conjunction (PROTOCOL.md §4.1). Every dynamics-derived encoding
    must therefore be bit-identical between them, and the property-slot
    encodings must differ in exactly the one slot holding that `Never`."""
    corpus = dataset.load_corpus()
    registry = corpus.registry
    assert len(registry) == 30

    never_col = _TYPE_OFFSET + _TYPE_INDEX["never"]
    n_checked = 0
    for row in registry:
        feat_a = encode_spec(row.spec_a)
        feat_b = encode_spec(row.spec_b)

        assert torch.equal(feat_a.transitions, feat_b.transitions), row.fsm_hash
        assert torch.equal(feat_a.labels, feat_b.labels), row.fsm_hash

        for trace in (row.x, row.y):
            marginal_a = hard_state_marginal(row.spec_a.fsm, trace)
            marginal_b = hard_state_marginal(row.spec_b.fsm, trace)
            assert torch.equal(marginal_a, marginal_b), row.fsm_hash

        diff_slots = [i for i in range(PROPERTY_SLOTS) if not torch.equal(feat_a.properties[i], feat_b.properties[i])]
        assert len(diff_slots) == 1, (row.fsm_hash, diff_slots)
        assert feat_a.properties[diff_slots[0], never_col] == 1.0, row.fsm_hash
        assert feat_b.properties[diff_slots[0], never_col] == 1.0, row.fsm_hash
        assert torch.equal(feat_a.slot_mask, feat_b.slot_mask), row.fsm_hash

        n_checked += 1

    assert n_checked == 30


def test_event_encoding_cannot_see_the_specification() -> None:
    """The other half of the C1-int input invariant, and the half that cannot be
    asserted by comparing two encodings: the event tensor is spec-independent
    because `encode_events` has **no specification parameter at all**. Checking
    `encode_events(t) == encode_events(t)` would compare a function to itself and
    prove nothing, so the guarantee is asserted on the signature, where it
    actually lives."""
    parameters = inspect.signature(encode_events).parameters
    assert list(parameters) == ["events"], parameters
    assert not any(name in parameters for name in ("spec", "fsm", "monitor", "properties"))
