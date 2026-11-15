"""Hard energies and greedy descent (protocol task 5; tests T7, T8).

    spec_stepper(spec)        (initial, step): step(state, event) is the next
                              (FSM state, monitor state), or None when the event
                              is refused (undefined transition or monitor REJECT)
    e_conf(stepper, a)        number of refused events, each skipped
    e_conf_table(stepper, a, alphabet)
                              [T, n]: E_conf of a with a_t replaced by x
    greedy_descent(table_fn, a0, alphabet, is_valid, max_steps=None)
                              lowest one-event neighbour (ties: leftmost
                              position, then smallest event index) until valid;
                              .path (a0 first), .outcome in
                              {"valid", "valley", "out_of_steps"}
"""

from dataclasses import dataclass

import numpy as np

from constrained_trace_ebm.fsm import EVENTS
from constrained_trace_ebm.monitors import REJECT, compile_monitor


def spec_stepper(spec):
    monitor = compile_monitor(spec)

    def step(state, event):
        s, m = state
        target = spec.fsm.transitions.get((s, event))
        if target is None:
            return None
        m_next = monitor.delta[m][s][EVENTS.index(event)]
        return None if m_next == REJECT else (target, m_next)

    return (spec.fsm.initial, monitor.initial), step


def e_conf(stepper, a):
    state, step = stepper
    refused = 0
    for event in a:
        nxt = step(state, event)
        if nxt is None:
            refused += 1
        else:
            state = nxt
    return refused


def e_conf_table(stepper, a, alphabet):
    # shortcut: re-runs the stepper per cell (T^2 n steps, ~5k at T = 30); fine for milestone 0.
    a = tuple(a)
    return np.array([[e_conf(stepper, a[:t] + (e,) + a[t + 1:]) for e in alphabet] for t in range(len(a))])


@dataclass(frozen=True)
class Descent:
    path: list
    outcome: str


def greedy_descent(table_fn, a0, alphabet, is_valid, max_steps=None):
    a = tuple(a0)
    path = [a]
    for _ in range(len(a) if max_steps is None else max_steps):
        if is_valid(a):
            return Descent(path, "valid")
        table = np.asarray(table_fn(a), dtype=float)
        here = table[0][alphabet.index(a[0])]
        best = min((table[t][x], t, x) for t in range(len(a)) for x, e in enumerate(alphabet) if e != a[t])
        if best[0] >= here:
            return Descent(path, "valley")
        a = a[: best[1]] + (alphabet[best[2]],) + a[best[1] + 1:]
        path.append(a)
    return Descent(path, "valid" if is_valid(a) else "out_of_steps")
