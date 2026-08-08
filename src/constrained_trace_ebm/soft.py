"""L2: the exact **differentiable** control (PLAN.md, "L2, stated precisely").

L2 computes `log P_q(spec satisfied)` under the mean-field law over event
sequences `q(a_0..a_{T-1}) = prod_t softmax(z_t)`, exactly, and differentiably in
`z`. It is a **control with an exact objective, not an upper bound on
performance**: an exact objective is not the easiest one to descend, and a
smoother learned surrogate may well beat it (PLAN.md, "The three levels").

Four things make it exact, and each of them is a place a plausible shortcut would
have been wrong:

1. **The propagated law is joint over (FSM state x product-monitor state).**
   Propagating the two marginals separately is *not* exact -- they correlate,
   because the same event choice moves both. For the same reason conjunctive
   satisfaction is not the product of per-property probabilities, which is why
   `monitors.py` builds one product monitor rather than running several.
2. **The partial transition function is completed with an absorbing rejecting
   sink**, carried as a dedicated appended row (index `fsm.n_states`) so that
   mass on an undefined event is counted as a violation rather than silently
   renormalised away. The sentinel `SINK = -1` is never used as an index
   (PROTOCOL.md §1).
3. **Everything runs in the log semiring.** `-log P` is `+inf` on an invalid hard
   trace; the exact zero-mass verdict is therefore kept separate from the
   numerically stable energy, and epsilon-clamping the probability would destroy
   exactness. Gradients are meaningful only at documented interior logits.
4. **Acceptance is the truncation convention of `oracle.py`**: an obligation
   still outstanding at the horizon, or a goal still in time, is pending, hence
   accepted.

Complexity is `O(T * |S| * |Sigma| * |M|)` with `|S|` counting the sink and every
factor bounded by PROTOCOL.md §1.

*Not here, deliberately*: the dynamics-only state marginal L3 receives
(PROTOCOL.md §2) and batching over instances. Both belong to the rocks that
first need them; neither is required to prove L2 exact.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from constrained_trace_ebm.fsm import EVENTS, T_MAX, Spec
from constrained_trace_ebm.monitors import REJECT, ProductMonitor, compile_monitor
from constrained_trace_ebm.validate import ValidationError

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}


def hard_logits(events: Sequence[str], dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Logits sitting **exactly** on simplex vertices: `0` on the taken event and
    `-inf` elsewhere, so `softmax` is exactly one-hot rather than one-hot in the
    limit. Used to check L2 against L1 on hard traces without a temperature knob
    that could hide a wrong soft calculation."""
    z = torch.full((len(events), len(EVENTS)), float("-inf"), dtype=dtype)
    for t, event in enumerate(events):
        if event not in _EVENT_INDEX:
            raise ValidationError(f"unknown event {event!r} at step {t}")
        z[t, _EVENT_INDEX[event]] = 0.0
    return z


def _scatter_logsumexp(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """Log-semiring scatter: `out[i] = logsumexp(values[index == i])`, `-inf` when
    no source lands on `i`.

    The shift is `detach`ed, as in any log-sum-exp, and the `s == 0` branch is
    computed on a substituted `1.0` rather than on `0.0`: `torch.where` selects
    in the forward pass but both branches are still evaluated, and `log(0)` would
    put a NaN into the graph even where it is masked out.
    """
    neg_inf = torch.full((size,), float("-inf"), dtype=values.dtype)
    shift = neg_inf.scatter_reduce(0, index, values, reduce="amax", include_self=True)
    shift = torch.where(torch.isinf(shift), torch.zeros_like(shift), shift).detach()
    total = torch.zeros(size, dtype=values.dtype).scatter_add(
        0, index, torch.exp(values - shift[index])
    )
    positive = total > 0
    return torch.where(positive, shift + torch.log(torch.where(positive, total, torch.ones_like(total))), neg_inf)


def _transition_tables(spec: Spec, monitor: ProductMonitor) -> tuple[torch.Tensor, int, int]:
    """Flat target index `[a, s, m] -> s' * M + m'`, plus `(n_states_with_sink, M)`.

    The sink is the appended row `s == fsm.n_states`; it is absorbing and freezes
    the monitor, since mass that has left for the sink can never be satisfied and
    where its monitor component would have gone is irrelevant.
    """
    fsm = spec.fsm
    sink = fsm.n_states
    n_s = fsm.n_states + 1
    n_m = monitor.n_states

    rows: list[list[list[int]]] = []
    for a, event in enumerate(EVENTS):
        per_state = []
        for s in range(n_s):
            target = None if s == sink else fsm.transitions.get((s, event))
            if target is None:
                # Undefined event, or already in the sink: absorbed, monitor frozen.
                per_state.append([sink * n_m + m for m in range(n_m)])
            else:
                per_state.append([target * n_m + monitor.delta[m][s][a] for m in range(n_m)])
        rows.append(per_state)
    return torch.tensor(rows, dtype=torch.long), n_s, n_m


def log_satisfaction(
    spec: Spec, logits: torch.Tensor, monitor: ProductMonitor | None = None
) -> torch.Tensor:
    """`log P_q(spec satisfied)` for `q = prod_t softmax(logits[t])`, exactly.

    `logits` has shape `[T, len(EVENTS)]`. Returns a scalar tensor,
    differentiable in `logits`, equal to `-inf` exactly when the satisfying set
    has zero mass. Pass `monitor` to reuse a compiled product monitor across
    calls on the same spec.
    """
    if logits.ndim != 2 or logits.shape[1] != len(EVENTS):
        raise ValidationError(f"logits must have shape [T, {len(EVENTS)}], got {tuple(logits.shape)}")
    horizon = logits.shape[0]
    if not 1 <= horizon <= T_MAX:
        raise ValidationError(f"horizon {horizon} outside 1..T_MAX={T_MAX}")

    compiled = compile_monitor(spec)
    if monitor is not None and monitor != compiled:
        raise ValidationError("provided monitor does not match the specification")
    monitor = compiled
    index, n_s, n_m = _transition_tables(spec, monitor)
    index = index.reshape(-1)

    log_q = torch.log_softmax(logits, dim=-1)

    lp = torch.full((n_s * n_m,), float("-inf"), dtype=log_q.dtype)
    lp[spec.fsm.initial * n_m + monitor.initial] = 0.0

    for t in range(horizon):
        values = lp.reshape(1, n_s, n_m) + log_q[t].reshape(-1, 1, 1)
        lp = _scatter_logsumexp(values.reshape(-1), index, n_s * n_m)

    accepting = torch.zeros((n_s, n_m), dtype=torch.bool)
    accepting[: spec.fsm.n_states, :] = True  # everything but the sink row
    accepting[:, REJECT] = False
    return torch.logsumexp(lp.reshape(n_s, n_m)[accepting], dim=0)
