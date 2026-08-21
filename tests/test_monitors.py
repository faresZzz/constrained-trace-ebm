"""Focused gold tests for deterministic product-monitor compilation.

The oracle tests own L1 semantics and ``test_soft.py`` owns L1/L2 agreement.
These tests pin down the compilation boundary between them with literal FSMs
and hand-counted monitor states.
"""

from __future__ import annotations

import pytest

from constrained_trace_ebm import monitors
from constrained_trace_ebm.fsm import EVENTS, FSM, M_MAX, Spec
from constrained_trace_ebm.monitors import (
    REJECT,
    ProductMonitor,
    assert_within_grammar,
    compile_monitor,
)
from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin
from constrained_trace_ebm.validate import SpecTooLargeError, ValidationError


@pytest.fixture(autouse=True)
def clear_monitor_cache() -> None:
    """Keep identity assertions and monkeypatched limits independent."""
    monitors._CACHE.clear()
    yield
    monitors._CACHE.clear()


def _fsm(
    n_states: int,
    transitions: dict[tuple[int, str], int],
    labels: dict[int, frozenset[str]],
) -> FSM:
    return FSM(n_states=n_states, transitions=transitions, initial=0, labels=labels)


def _step(monitor: ProductMonitor, monitor_state: int, fsm_state: int, event: str) -> int:
    return monitor.delta[monitor_state][fsm_state][EVENTS.index(event)]


def test_product_monitor_acceptance_is_exactly_nonreject() -> None:
    monitor = ProductMonitor(n_states=2, initial=1, delta=(((0,),), ((1,),)))
    assert not monitor.accepts(REJECT)
    assert monitor.accepts(1)


def test_never_compiles_initial_and_arrival_rejection() -> None:
    fsm = _fsm(
        2,
        {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1},
        {0: frozenset({"idle"}), 1: frozenset({"error"})},
    )
    monitor = compile_monitor(Spec(fsm, (Never(frozenset({"error"})),)))
    assert monitor.initial != REJECT
    assert _step(monitor, monitor.initial, 0, "tick") == monitor.initial
    assert _step(monitor, monitor.initial, 0, "req0") == REJECT

    initially_bad = _fsm(1, {(0, "tick"): 0}, {0: frozenset({"error"})})
    assert compile_monitor(Spec(initially_bad, (Never(frozenset({"error"})),))).initial == REJECT


def test_next_implies_uses_trigger_and_destination_labels() -> None:
    fsm = _fsm(
        3,
        {(0, "req0"): 1, (0, "tick"): 2, (1, "req0"): 2, (2, "tick"): 2},
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"idle"})},
    )
    monitor = compile_monitor(Spec(fsm, (NextImplies("req0", "busy"),)))
    after_good_trigger = _step(monitor, monitor.initial, 0, "req0")
    assert after_good_trigger != REJECT
    assert _step(monitor, monitor.initial, 0, "tick") == monitor.initial
    assert _step(monitor, after_good_trigger, 1, "req0") == REJECT


def test_respond_within_tracks_oldest_deadline_and_response_resets() -> None:
    fsm = _fsm(
        3,
        {(0, "req0"): 1, (1, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2, (2, "tick"): 2},
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"grant0"})},
    )
    monitor = compile_monitor(Spec(fsm, (RespondWithin("req0", "grant0", k=2),)))
    waiting = _step(monitor, monitor.initial, 0, "req0")
    assert waiting != REJECT
    # A later trigger does not reset the oldest obligation: its deadline is now due.
    assert _step(monitor, waiting, 1, "req0") == REJECT
    # A response resolves the open obligation and returns to the no-obligation state.
    assert _step(monitor, waiting, 1, "rel0") == monitor.initial


def test_reach_compiles_countdown_done_and_deadline_rejection() -> None:
    transitions = {(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 2}
    reached = _fsm(3, transitions, {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"full"})})
    monitor = compile_monitor(Spec(reached, (Reach(frozenset({"full"}), k=2),)))
    one_step_left = _step(monitor, monitor.initial, 0, "tick")
    done = _step(monitor, one_step_left, 1, "tick")
    assert one_step_left != REJECT
    assert done != REJECT
    assert _step(monitor, done, 2, "tick") == done

    unreached = _fsm(3, transitions, {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"busy"})})
    deadline_monitor = compile_monitor(Spec(unreached, (Reach(frozenset({"full"}), k=2),)))
    assert _step(deadline_monitor, _step(deadline_monitor, deadline_monitor.initial, 0, "tick"), 1, "tick") == REJECT


def test_invalid_property_is_rejected_through_the_public_compiler() -> None:
    fsm = _fsm(1, {(0, "tick"): 0}, {0: frozenset({"idle"})})
    with pytest.raises(ValidationError, match="unknown property type"):
        compile_monitor(Spec(fsm, (object(),)))  # type: ignore[arg-type]


def test_product_reject_collapses_any_dead_component_to_one_state() -> None:
    fsm = _fsm(
        2,
        {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1},
        {0: frozenset({"idle"}), 1: frozenset({"error"})},
    )
    monitor = compile_monitor(
        Spec(fsm, (Never(frozenset({"error"})), NextImplies("req0", "busy")))
    )
    assert _step(monitor, monitor.initial, 0, "req0") == REJECT
    assert monitor.n_states == 2  # the safe tuple and the single shared REJECT tuple


def test_undefined_event_freezes_monitor_while_fsm_sink_handles_rejection() -> None:
    fsm = _fsm(1, {(0, "tick"): 0}, {0: frozenset({"idle"})})
    monitor = compile_monitor(Spec(fsm, (Never(frozenset({"error"})),)))
    assert _step(monitor, monitor.initial, 0, "rel1") == monitor.initial


def test_closure_covers_defined_edges_from_an_unreachable_fsm_state() -> None:
    fsm = _fsm(
        2,
        {(0, "tick"): 0, (1, "tick"): 1},
        {0: frozenset({"idle"}), 1: frozenset({"error"})},
    )
    monitor = compile_monitor(Spec(fsm, (Never(frozenset({"error"})),)))
    assert _step(monitor, monitor.initial, 1, "tick") == REJECT


def test_compiled_table_is_dense_closed_and_reject_is_absorbing() -> None:
    fsm = _fsm(
        2,
        {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1},
        {0: frozenset({"idle"}), 1: frozenset({"busy"})},
    )
    monitor = compile_monitor(Spec(fsm, (RespondWithin("req0", "grant0", k=2),)))
    assert len(monitor.delta) == monitor.n_states
    assert all(len(rows) == fsm.n_states for rows in monitor.delta)
    assert all(len(row) == len(EVENTS) for rows in monitor.delta for row in rows)
    assert all(0 <= target < monitor.n_states for rows in monitor.delta for row in rows for target in row)
    assert all(target == REJECT for row in monitor.delta[REJECT] for target in row)


def test_structural_cache_key_reuses_equal_specs_and_separates_changes() -> None:
    labels = {0: frozenset({"idle"}), 1: frozenset({"full"})}
    first = Spec(_fsm(2, {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1}, labels), (Never(frozenset({"error"})),))
    same = Spec(_fsm(2, {(1, "tick"): 1, (0, "req0"): 1, (0, "tick"): 0}, dict(reversed(labels.items()))), (Never(frozenset({"error"})),))
    changed = Spec(_fsm(2, {(0, "tick"): 0, (0, "req0"): 0, (1, "tick"): 1}, labels), (Never(frozenset({"error"})),))
    goal_changed = Spec(first.fsm, first.properties, goal=Reach(frozenset({"full"}), 2))
    monitor = compile_monitor(first)
    assert compile_monitor(same) is monitor
    assert compile_monitor(changed) is not monitor
    assert compile_monitor(goal_changed) is not monitor


def test_grammar_gate_and_m_max_comparison_are_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    # A k=2 RespondWithin monitor has: REJECT, no obligation, one step remaining.
    fsm = _fsm(
        2,
        {(0, "req0"): 1, (1, "tick"): 1},
        {0: frozenset({"idle"}), 1: frozenset({"busy"})},
    )
    spec = Spec(fsm, (RespondWithin("req0", "grant0", k=2),))
    assert M_MAX == 128
    assert compile_monitor(spec).n_states == 3
    assert_within_grammar(spec)

    monitors._CACHE.clear()
    monkeypatch.setattr(monitors, "M_MAX", 3)
    assert compile_monitor(spec).n_states == 3
    monitors._CACHE.clear()
    monkeypatch.setattr(monitors, "M_MAX", 2)
    with pytest.raises(SpecTooLargeError, match="M_MAX=2"):
        assert_within_grammar(spec)
