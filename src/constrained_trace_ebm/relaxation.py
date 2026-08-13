"""The hard/soft consistency protocol (`PROTOCOL.md` §5), and its frozen batch.

`PLAN.md` makes the energy take **expected embeddings**, so Rock 5 can optimise
relaxed events under the same function that Rock 3 trained on hard ones. If the
two paths computed different things, the gradients Rock 5 follows would descend
an objective nobody trained, and nothing downstream would say so out loud.

§5 freezes the whole test, not just its threshold, because every free knob is a
place the test could be made to pass:

- **base logits** `z_t = log(one_hot(a_t) * (1 - eps) + eps/|Sigma|)`, `eps = 0.05`
  -- the scale is fixed rather than tuned per test;
- **hard pairing**: every soft input is paired, by id, with the hard trace it was
  built from;
- **ties**: `argmax` ties break to the lowest event index, deterministically;
- **held-out batch**: a fixed, committed batch id, frozen before any run.

Acceptance, both required:

1. **Vertex equality** -- evaluated *directly at simplex vertices* (exact one-hot
   inputs, **not** a small-`tau` limit): the soft-path energy equals the
   hard-input energy to `1e-5` absolute.
2. **Interior consistency** -- Spearman `>= 0.95` between soft and hard energy
   rankings on the frozen batch at `tau = 0.5`.

**Why the vertex check is not a small-`tau` limit.** At `tau -> 0` the softmax
approaches one-hot but never reaches it, so a soft path that is subtly wrong --
say, one that normalises the state marginal instead of carrying rejected mass --
converges to the right answer and hides the defect in the limit. Evaluating
*at* the vertex removes the limit and with it the hiding place.

**Which split the frozen batch comes from, and why.** The `dev` split
(`PROTOCOL.md` §4.7). It is held out from fitting, so "held-out batch" is true in
§5's sense, and it is inside R9's train/dev allowance, so freezing it costs no
structural-test quantity. Drawing it from `fit` would have meant testing
consistency on traces the model was trained on; drawing it from
`test_structural` would have spent held-out data on a check that decides no
estimand.

**Why the batch is committed as a hash of its ids.** So that "the batch was
frozen beforehand" is checkable rather than asserted. The id is a function of the
frozen corpus alone, so it is reproducible on any machine and cannot be
re-drawn after seeing a result.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from constrained_trace_ebm.dataset import DEV, FrozenCorpus, PairRecord
from constrained_trace_ebm.fsm import EVENTS
from constrained_trace_ebm.validate import ValidationError

RELAXATION_EPSILON = 0.05
TEMPERATURES: tuple[float, ...] = (1.0, 0.5, 0.25, 0.1)
INTERIOR_TEMPERATURE = 0.5
VERTEX_TOLERANCE = 1e-5
SPEARMAN_FLOOR = 0.95

# Traces per (tier, horizon) cell in the frozen consistency batch. Eight cells
# exist (t1/t2 at horizons 14/22/30, t3 at 22/30), and both members of every
# drawn pair are kept, so the batch holds 8 * 8 * 2 = 128 traces.
BATCH_PER_CELL = 8

# §5 requires "a fixed, committed batch id, frozen before any run". Committing it
# here, in code, is what makes that claim checkable instead of merely asserted:
# `tests/test_relaxation.py` recomputes the id from the frozen corpus and fails
# if it moves, so the batch cannot be re-drawn after a result is seen.
#
# Frozen 2026-08-12, before any L3 model existed. 128 traces over 28 distinct FSM
# roots, drawn from `dev` alone.
FROZEN_BATCH_ID = "f98a78ee69cf56ece836ddf54e96b00d96d9b582d2f4ccdd0c62221b64c8cbfa"


def base_logits(events: tuple[str, ...]) -> torch.Tensor:
    """§5's frozen base logits: `log(one_hot * (1 - eps) + eps/|Sigma|)`.

    Finite everywhere -- unlike `soft.hard_logits`'s `0`/`-inf` vertex encoding,
    which is the right tool for checking L2 against L1 but useless as a starting
    point for a temperature sweep, since `-inf/tau` is `-inf` at every `tau`.
    """
    n = len(EVENTS)
    index = {event: i for i, event in enumerate(EVENTS)}
    probs = torch.full((len(events), n), RELAXATION_EPSILON / n, dtype=torch.float64)
    for t, event in enumerate(events):
        if event not in index:
            raise ValidationError(f"base_logits: unknown event {event!r} at step {t}")
        probs[t, index[event]] += 1.0 - RELAXATION_EPSILON
    return probs.log()


def tempered(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """The §5 relaxation: a temperature-scaled softmax over event logits."""
    if tau <= 0.0:
        raise ValidationError(f"tempered: tau must be positive, got {tau}")
    return torch.softmax(logits / tau, dim=-1)


def snap(distribution: torch.Tensor) -> tuple[str, ...]:
    """`argmax` with §5's declared tie-break: lowest event index wins.

    `torch.argmax`'s tie behaviour is not contractual across versions or
    devices, so the tie-break is implemented rather than inherited.
    """
    best = distribution.max(dim=-1, keepdim=True).values
    first = (distribution == best).double().argmax(dim=-1)
    return tuple(EVENTS[i] for i in first.tolist())


@dataclass(frozen=True)
class ConsistencyBatch:
    """The frozen §5 batch: hard traces paired with their specs, plus the id that
    makes "frozen beforehand" checkable."""

    batch_id: str
    pairs: tuple[PairRecord, ...]
    traces: tuple[tuple[str, ...], ...]

    def __len__(self) -> int:
        return len(self.traces)


def consistency_batch(corpus: FrozenCorpus, *, per_cell: int = BATCH_PER_CELL) -> ConsistencyBatch:
    """A deterministic, outcome-blind, stratified draw from `dev`.

    Both members of each drawn pair are included -- a batch of valid traces only
    would test consistency on half the energy range, and the invalid member is
    where a wrong soft path is most likely to diverge.
    """
    by_cell: dict[tuple[str, int], list[PairRecord]] = defaultdict(list)
    for pair in corpus.pairs_for_tuning_split(DEV):
        by_cell[(pair.tier, pair.horizon)].append(pair)

    chosen: list[PairRecord] = []
    for cell in sorted(by_cell):
        ordered = sorted(by_cell[cell], key=lambda p: p.pair_hash)
        if len(ordered) < per_cell:
            raise ValidationError(f"consistency_batch: cell {cell} holds {len(ordered)} pairs, need {per_cell}")
        chosen.extend(ordered[:per_cell])

    traces: list[tuple[str, ...]] = []
    pairs: list[PairRecord] = []
    for pair in chosen:
        for trace in (pair.positive, pair.negative):
            pairs.append(pair)
            traces.append(trace)

    digest = hashlib.sha256("\n".join(f"{p.pair_hash}:{''.join(t)}" for p, t in zip(pairs, traces)).encode())
    return ConsistencyBatch(batch_id=digest.hexdigest(), pairs=tuple(pairs), traces=tuple(traces))


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation, with **average ranks on ties**.

    Implemented rather than imported: adding a dependency for twenty lines would
    be the wrong trade, and tie handling is the only subtle part. Ties matter
    here because a degenerate energy assigns the same value to many traces, and
    ranking those arbitrarily would report a correlation the model has not
    earned.
    """
    if len(a) != len(b):
        raise ValidationError(f"spearman: length mismatch {len(a)} vs {len(b)}")
    if len(a) < 2:
        raise ValidationError("spearman: needs at least two observations")

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = average
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    mean_a, mean_b = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    if var_a == 0.0 or var_b == 0.0:
        # A constant ranking has no correlation to report. Returning 0.0 rather
        # than nan keeps the gate meaningful: a collapsed energy fails §5's
        # floor instead of propagating a nan that a comparison silently drops.
        return 0.0
    return cov / math.sqrt(var_a * var_b)
