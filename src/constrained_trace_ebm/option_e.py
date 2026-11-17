"""Jalon 1: the deadline step k* and the option-E corpus.

Statement 1 of `docs/jalon1/PROTOCOLE_JALON_1_2026-11-16.md`: for a trace whose
other properties all hold (W = 1), the verdict of `RespondWithin(trigger,
response, k)` is the step `1[k >= k*]`, with

    k* = max_i min(l(i), L - i + 1)

over every trigger at state index i < L, where l(i) is the delay of the first
response after i (infinite if none) and L is the number of events. k* = 0 when
no trigger fires. A trace is in the "end of trace" stratum when one of the
obligations that sets k* is still open at the end: k* then comes from the trace
length, not from an observed response.

Option E (decision D1) makes the delay faults by changing only the deadline: a
W = 1 trace of known k* is judged at several k, wrong below k* and right from
k* on. `WalkTable` samples such traces exactly and uniformly within a class
(k*, from_end); `build` equalises k* in every (machine, rule) cell and writes
the registries; `two_rule_pairs` and `same_delay_pairs` turn them into training
pairs.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from constrained_trace_ebm.dataset import DEV, FIT, TEST_STRUCTURAL, FrozenCorpus
from constrained_trace_ebm.fsm import FSM, K_MAX, Spec, Trace
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.pairs import PrefixPair
from constrained_trace_ebm.properties import Never, RespondWithin

SEEN_DELAYS = (4, 5, 6, 8, 9)  # D4
HELD_OUT_DELAYS = (7, 10, 11, 12)  # no rule of these delays enters fit (D4)
GRID_MAIN = tuple(range(4, 10))  # D2-bis
GRID_EXTRA = tuple(range(4, 13))
KSTAR_MAIN = tuple(range(5, 10))
KSTAR_EXTRA = (10, 11, 12)
HORIZONS = (22, 30)

# registry name -> (k* values, from_end, splits it is drawn for)
REGISTRIES: dict[str, tuple[tuple[int, ...], bool, tuple[str, ...]]] = {
    "fit": (KSTAR_MAIN, False, (FIT,)),
    "main": (KSTAR_MAIN, False, (DEV, TEST_STRUCTURAL)),
    "extra": (KSTAR_EXTRA, False, (DEV, TEST_STRUCTURAL)),
    "end": (KSTAR_MAIN, True, (DEV, TEST_STRUCTURAL)),
}


def k_star(prop: RespondWithin, fsm: FSM, states: Sequence[int], events: Sequence[str]) -> tuple[int, bool]:
    """`(k*, from_end)` for one legal walk (`states` = `derive_states(fsm, events)`).

    The deadline `prop.k` is ignored: k* is what the trace demands of it.
    """
    last = len(states) - 1
    has_response = [prop.response in fsm.labels.get(s, frozenset()) for s in states]
    best, from_end = 0, False
    for i in range(last):
        if events[i] != prop.trigger:
            continue
        delay = next((j for j in range(1, last - i + 1) if has_response[i + j]), None)
        need, open_at_end = (delay, False) if delay is not None else (last - i + 1, True)
        if need > best:
            best, from_end = need, open_at_end
        elif need == best:
            from_end = from_end or open_at_end
    return best, from_end


def split_rule(spec: Spec) -> tuple[RespondWithin, tuple]:
    respond = [p for p in spec.properties if isinstance(p, RespondWithin)]
    if len(respond) != 1:
        raise ValueError(f"option E needs exactly one RespondWithin, got {len(respond)}")
    return respond[0], tuple(p for p in spec.properties if not isinstance(p, RespondWithin))


def spec_at(spec: Spec, k: int) -> Spec:
    """The same rule with its RespondWithin deadline set to `k`."""
    respond, others = split_rule(spec)
    return replace(spec, properties=tuple(sorted(others + (replace(respond, k=k),), key=lambda p: p.id())))


def cell_key(spec: Spec) -> str:
    """The rule without its deadline: two specs of one machine differing only in k share a cell."""
    return planning_hash(spec_at(spec, 1))


# ---------------------------------------------------------------------------
# Exact uniform sampler: legal walks with W = 1, by class (k*, from_end).
# ---------------------------------------------------------------------------
# A walk state at index j is (q, age, m): q the FSM state, age = j - o for the
# oldest open obligation o (None if none open), m the largest delay a response
# has needed so far. A response resolves every open obligation, so only the
# oldest one matters. A need above K_MAX is pruned: no class above 12 is asked for.


class WalkTable:
    """Counts of every W = 1 walk of length `horizon`, with predecessors for exact uniform sampling."""

    def __init__(self, spec: Spec, horizon: int) -> None:
        prop, others = split_rule(spec)
        fsm = spec.fsm
        forbidden = {s for n in others if isinstance(n, Never) for s, lab in fsm.labels.items() if n.props <= lab}
        resp = {s for s, lab in fsm.labels.items() if prop.response in lab}
        moves: dict[int, list[tuple[str, int]]] = {}
        for (s, e), t in sorted(fsm.transitions.items()):
            moves.setdefault(s, []).append((e, t))
        self.horizon = horizon
        self.layers: list[dict[tuple, int]] = [{}]
        self.preds: list[dict[tuple, list[tuple[tuple, str]]]] = [{}]
        if fsm.initial not in forbidden:
            self.layers[0][(fsm.initial, None, 0)] = 1
        for _ in range(horizon):
            layer: dict[tuple, int] = {}
            preds: dict[tuple, list[tuple[tuple, str]]] = {}
            for x, count in self.layers[-1].items():
                q, age, m = x
                for e, t in moves.get(q, ()):
                    if t in forbidden:
                        continue
                    a = age if age is not None else (0 if e == prop.trigger else None)
                    a = None if a is None else a + 1
                    m2 = m
                    if a is not None and t in resp:
                        m2, a = max(m, a), None
                    elif a is not None and a >= K_MAX:
                        continue  # needs more than K_MAX whatever follows
                    y = (t, a, m2)
                    layer[y] = layer.get(y, 0) + count
                    preds.setdefault(y, []).append((x, e))
            self.layers.append(layer)
            self.preds.append(preds)

    @staticmethod
    def classify(state: tuple) -> tuple[int, bool]:
        _, age, m = state
        end = 0 if age is None else age + 1
        return max(m, end), end > 0 and end >= m

    def count(self, k_star: int, from_end: bool) -> int:
        return sum(c for x, c in self.layers[-1].items() if self.classify(x) == (k_star, from_end))

    def sample(self, k_star: int, from_end: bool, rng: random.Random) -> tuple[str, ...]:
        """One walk drawn uniformly among those of class (k_star, from_end)."""
        finals = sorted(
            ((x, c) for x, c in self.layers[-1].items() if self.classify(x) == (k_star, from_end)),
            key=lambda xc: _order(xc[0]),
        )
        x = _weighted(finals, rng)
        events: list[str] = []
        for j in range(self.horizon, 0, -1):
            options = sorted(self.preds[j][x], key=lambda pe: (pe[1], _order(pe[0])))
            x, e = _weighted([(pe, self.layers[j - 1][pe[0]]) for pe in options], rng)
            events.append(e)
        return tuple(reversed(events))


def _order(state: tuple) -> tuple[int, int, int]:
    q, age, m = state
    return q, -1 if age is None else age, m


def _weighted(items, rng: random.Random):
    total = sum(c for _, c in items)
    if total == 0:
        raise ValueError("empty class")
    r = rng.randrange(total)
    for item, c in items:
        if r < c:
            return item
        r -= c
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# The corpus: k* equalised in every (machine, rule) cell, per horizon.
# ---------------------------------------------------------------------------


def _rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{'|'.join(parts)}".encode()).hexdigest()
    return random.Random(int(digest, 16) % 2**63)


def _distinct(table: WalkTable, k: int, from_end: bool, n: int, rng: random.Random) -> list[tuple[str, ...]] | None:
    """`n` distinct walks of the class, or None when the class holds fewer."""
    if table.count(k, from_end) < n:
        return None
    seen: dict[tuple[str, ...], None] = {}
    while len(seen) < n:
        seen.setdefault(table.sample(k, from_end, rng), None)
    return list(seen)


def cells(corpus: FrozenCorpus) -> dict[str, tuple[str, str]]:
    """cell -> (fsm_hash, base spec_id): one base spec per distinct rule of a machine (lowest spec_id)."""
    out: dict[str, tuple[str, str]] = {}
    for spec_id in sorted(corpus.specs):
        record = corpus.specs[spec_id]
        out.setdefault(cell_key(record.spec), (record.fsm_hash, spec_id))
    return out


def build(corpus: FrozenCorpus, seed: int, *, n_fit: int, n_eval: int) -> dict:
    """Every registry of option E. A cell that cannot give `n` distinct traces for
    every (horizon, k*) of a registry is left out of that registry and counted."""
    traces: list[dict] = []
    counts: dict[str, dict[str, int]] = {}
    for cell, (fsm_hash, spec_id) in sorted(cells(corpus).items()):
        split = corpus.roots[fsm_hash].tuning_split
        spec = corpus.specs[spec_id].spec
        tables = {h: WalkTable(spec, h) for h in HORIZONS}
        for name, (k_values, from_end, splits) in REGISTRIES.items():
            if split not in splits:
                continue
            n = n_fit if split == FIT else n_eval
            drawn = {
                (h, k): _distinct(tables[h], k, from_end, n, _rng(seed, cell, name, str(h), str(k)))
                for h in HORIZONS
                for k in k_values
            }
            tally = counts.setdefault(f"{split}/{name}", {"cells": 0, "excluded": 0})
            if any(v is None for v in drawn.values()):
                tally["excluded"] += 1
                continue
            tally["cells"] += 1
            for (h, k), walks in drawn.items():
                for events in walks:
                    traces.append(
                        {"cell": cell, "fsm_hash": fsm_hash, "spec_id": spec_id, "split": split,
                         "registry": name, "horizon": h, "k_star": k, "events": list(events)}
                    )
    return {"seed": seed, "n_fit": n_fit, "n_eval": n_eval, "counts": counts, "traces": traces}


def write(result: dict, path: Path) -> None:
    path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")))


# ---------------------------------------------------------------------------
# Training pairs. Option-E pairs are full length: the prefix relabelling of
# `pairs.prefixes` is for Hamming-1 corpus pairs.
# ---------------------------------------------------------------------------


_IDS: dict[tuple[str, int], tuple[Spec, str]] = {}


def rule_at(corpus: FrozenCorpus, spec_id: str, k: int) -> tuple[Spec, str]:
    """(spec, spec_id) of corpus rule `spec_id` at deadline k. Memoised: canonical hashing is the slow part."""
    key = (spec_id, k)
    if key not in _IDS:
        spec = spec_at(corpus.specs[spec_id].spec, k)
        _IDS[key] = spec, planning_hash(spec)
    return _IDS[key]


def _pair(corpus, row: dict, k_pos: int, k_neg: int, pos: tuple[str, ...], neg: tuple[str, ...], tier: str):
    (spec_pos, id_pos), (spec_neg, id_neg) = rule_at(corpus, row["spec_id"], k_pos), rule_at(corpus, row["spec_id"], k_neg)
    vp, vn = check(spec_pos, Trace(events=pos)), check(spec_neg, Trace(events=neg))
    if not vp.valid or vn.valid:
        raise AssertionError(f"option-E pair mislabelled: {tier} {row['cell']} k*={row['k_star']}")
    key = "|".join([tier, id_pos, id_neg, *pos, "/", *neg])
    return PrefixPair(
        parent_pair_hash=hashlib.sha256(key.encode()).hexdigest()[:16],
        spec_id=id_pos,
        fsm_hash=row["fsm_hash"],
        tier=tier,
        horizon=row["horizon"],
        regime="matched",
        length=len(pos),
        positive=pos,
        negative=neg,
        positive_violation_index=None,
        negative_violation_index=vn.violation_index,
        negative_spec_id=id_neg,
    )


def two_rule_pairs(corpus: FrozenCorpus, rows: list[dict], delays: Sequence[int] = SEEN_DELAYS) -> list[PrefixPair]:
    """Same trace, two deadlines: the largest delay below k* (wrong) against the smallest from k* on (right)."""
    out = []
    for row in rows:
        lo = [d for d in delays if d < row["k_star"]]
        hi = [d for d in delays if d >= row["k_star"]]
        if lo and hi:
            events = tuple(row["events"])
            out.append(_pair(corpus, row, min(hi), max(lo), events, events, "e_rules"))
    return out


def same_delay_pairs(
    corpus: FrozenCorpus, rows: list[dict], rng: random.Random, delays: Sequence[int] = SEEN_DELAYS
) -> list[PrefixPair]:
    """One rule, two traces of the same cell and horizon: k* <= d (right) against k* > d (wrong).

    One pair per trace that has a partner, the delay and partner drawn uniformly
    among the possible ones. These are the pairs a delay-only energy cannot win.
    """
    by_group: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        by_group.setdefault((row["cell"], row["horizon"]), []).append(row)
    out = []
    for row in rows:
        group = by_group[(row["cell"], row["horizon"])]
        options = [(d, other) for d in delays for other in group
                   if (row["k_star"] <= d < other["k_star"]) or (other["k_star"] <= d < row["k_star"])]
        if not options:
            continue
        d, other = options[rng.randrange(len(options))]
        good, bad = (row, other) if row["k_star"] <= d else (other, row)
        out.append(_pair(corpus, row, d, d, tuple(good["events"]), tuple(bad["events"]), "e_traces"))
    return out


def extra_specs(corpus: FrozenCorpus, rows: list[dict], delays: Sequence[int] = GRID_EXTRA) -> dict[str, Spec]:
    """spec_id -> Spec for every (cell, k) the pairs and the registries may ask the feature cache for."""
    out = {}
    for spec_id in sorted({row["spec_id"] for row in rows}):
        for k in delays:
            spec, sid = rule_at(corpus, spec_id, k)
            out[sid] = spec
    return out
