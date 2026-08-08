"""Property classes checked by the oracle (see `oracle.py`).

Three classes, matching OBJECTIFS.md §5/§6. Each is a frozen dataclass with a
stable, human-readable `id()` (also used as `str(prop)`) so a `Verdict.violated`
string round-trips to "which property, with which parameters" without needing
the `Spec` around.

Precise semantics (decided here, enforced in `oracle.py`, tested in
`tests/test_oracle.py`):

- `Never(props)`: violated at the first trace index `i` where every prop in
  `props` holds in `labels[states[i]]` (i.e. `props <= labels[states[i]]`).
  Checked at every state, including the initial one.

- `NextImplies(trigger, required)`: for every step `t` where `events[t] ==
  trigger`, `required` must hold in `labels[states[t + 1]]`. Since `states[t +
  1]` always exists whenever `events[t]` does, this property can never be
  "pending" at the end of a trace -- it is resolved at `t + 1` or not at all.

- `RespondWithin(trigger, response, k)`: every occurrence of `events[t] ==
  trigger` opens an obligation with deadline `t + k` (inclusive: `response`
  may hold anywhere in `labels[states[t+1]] .. labels[states[t+k]]`). If
  `response` holds while an obligation is open, it resolves *all* currently
  open obligations for that property (a single boolean label does not
  distinguish which trigger it is answering -- documented simplification).
  **Decision**: if the trace ends (length < deadline) before an obligation's
  deadline is reached, that is NOT a violation -- the trace may simply be a
  truncated prefix of a longer legal execution. A violation is only reported
  once the deadline index is actually present in the trace and `response`
  did not hold there.

- `Reach(props, k)`: some state among indices `0 .. k` must satisfy every prop
  in `props`. This is the **goal** class (PLAN.md, "Goals: planning, not only
  verification"): a goal is one more property slot, flagged `goal` rather than
  `constraint` by the corpus, and it therefore reaches the model through exactly
  the same channel as the constraints -- no goal-conditioning mechanism, no
  architecture change. Same truncation rule as `RespondWithin`: a trace that
  ends before state index `k` leaves the goal *pending*, not violated. It is the
  dual of `Never`, which is why it takes a `frozenset` too: `Never` forbids a
  conjunction of labels everywhere, `Reach` requires one somewhere in time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Never:
    """Forbids any state where every proposition in `props` holds simultaneously."""

    props: frozenset[str]

    def id(self) -> str:
        return "never:" + "+".join(sorted(self.props))

    def __str__(self) -> str:
        return self.id()


@dataclass(frozen=True)
class NextImplies:
    """Every `trigger` event must be immediately followed by `required` holding."""

    trigger: str
    required: str

    def id(self) -> str:
        return f"next:{self.trigger}->{self.required}"

    def __str__(self) -> str:
        return self.id()


@dataclass(frozen=True)
class RespondWithin:
    """Every `trigger` event must be answered by `response` within `k` steps."""

    trigger: str
    response: str
    k: int

    def id(self) -> str:
        return f"respond:{self.trigger}->{self.response}@k={self.k}"

    def __str__(self) -> str:
        return self.id()


@dataclass(frozen=True)
class Reach:
    """Requires some state within the first `k` steps to satisfy every prop."""

    props: frozenset[str]
    k: int

    def id(self) -> str:
        return "reach:" + "+".join(sorted(self.props)) + f"@k={self.k}"

    def __str__(self) -> str:
        return self.id()


Property = Never | NextImplies | RespondWithin | Reach
