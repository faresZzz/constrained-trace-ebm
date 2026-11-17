"""Jalon 1, step 2: the judge accepts deadlines up to 12, M1 keeps k / 10.

Each check is a function run on the real code (must pass) and on a broken copy
(must fail with AssertionError): project rule 31.
"""

from __future__ import annotations

import random

import pytest

from constrained_trace_ebm import features, specs, validate
from constrained_trace_ebm import option_e as E
from constrained_trace_ebm.fsm import K_MAX, Spec, Trace, derive_states, handshake
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import RespondWithin
from constrained_trace_ebm.validate import ValidationError

_FSM = handshake().fsm
_PROP = RespondWithin("req0", "grant0", k=1)


def _walks(n: int, seed: int = 0) -> list[tuple[str, ...]]:
    """Random legal walks of `_FSM`, length 1 to 30."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        state, events = _FSM.initial, []
        for _ in range(rng.randint(1, 30)):
            event = rng.choice(sorted(e for (s, e) in _FSM.transitions if s == state))
            events.append(event)
            state = _FSM.transitions[(state, event)]
        out.append(tuple(events))
    return out


_WALKS = _walks(400)


def _check_step(k_star=E.k_star) -> int:
    """For every walk and every k in 1..12, the judge says 1[k >= k*]. Returns the case count."""
    cases = 0
    for events in _WALKS:
        ks, _ = k_star(_PROP, _FSM, derive_states(_FSM, events), events)
        for k in range(1, 13):
            spec = Spec(fsm=_FSM, properties=(RespondWithin("req0", "grant0", k),))
            try:
                valid = check(spec, Trace(events=events)).valid
            except ValidationError as err:
                raise AssertionError(f"judge refuses k={k}: {err}") from err
            assert valid == (k >= ks), (events, k, ks)
            cases += 1
    return cases


def test_judge_step_up_to_12() -> None:
    assert K_MAX == 12
    assert _check_step() == 400 * 12
    with pytest.raises(ValidationError, match=r"out of range \[1, 12\]"):
        check(Spec(fsm=_FSM, properties=(RespondWithin("req0", "grant0", 13),)), Trace(events=("req0",)))


def test_judge_step_rejects_old_bound(monkeypatch) -> None:
    monkeypatch.setattr(validate, "K_MAX", 10)  # the bound left at 10
    with pytest.raises(AssertionError, match="refuses k=11"):
        _check_step()


def test_judge_step_rejects_wrong_k_star() -> None:
    def no_plus_one(prop, fsm, states, events):  # forgets the "+ 1" of the end of trace
        ks, end = E.k_star(prop, fsm, states, events)
        return (ks - 1, end) if end else (ks, end)

    with pytest.raises(AssertionError):
        _check_step(no_plus_one)


def _check_m1_scale() -> None:
    """M1 reads k / 10 for every k the judge accepts, 12 included."""
    for k in range(1, 13):
        props = features.encode_spec(Spec(fsm=_FSM, properties=(RespondWithin("req0", "grant0", k),))).properties
        assert props[0, features._K_OFFSET].item() == pytest.approx(k / 10), k


def test_m1_scale_frozen_at_10() -> None:
    _check_m1_scale()


def test_m1_scale_rejects_moved_scale(monkeypatch) -> None:
    monkeypatch.setattr(features, "K_MAX_V2", 12)  # normalisation following the judge bound
    with pytest.raises(AssertionError):
        _check_m1_scale()


def _check_corpus_v2_bounds(module=specs) -> None:
    """Corpus v2 generation keeps its deadlines in 4..10."""
    assert (module.RESPOND_K_MIN, module.RESPOND_K_MAX) == (4, 10)


def test_corpus_v2_bounds_unchanged() -> None:
    _check_corpus_v2_bounds()


def test_corpus_v2_bounds_rejects_followed_bound(monkeypatch) -> None:
    monkeypatch.setattr(specs, "RESPOND_K_MAX", K_MAX)  # generation following the judge bound
    with pytest.raises(AssertionError):
        _check_corpus_v2_bounds()
