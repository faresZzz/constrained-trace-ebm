"""Milestone 2, step 3: M3 wired to the two solvers, the data of arms A1, A2, A3, and their FIT-only training.

M3 is evaluated as in milestone 1 (`jalon1.py`, `bascule.model_table`): `model.eval()`, CPU float64, no name
permutation (permutations are a training augmentation only, `jalon1_r1.fit_model`).

Every function that touches machines refuses anything that is not FIT (`_require_fit`).
No dev, test_structural or sealed machine is ever read by this module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from constrained_trace_ebm import features, jalon1, jalon1_r1 as R, option_e as E, train
from constrained_trace_ebm.dataset import FIT
from constrained_trace_ebm.exact import descend as D, dp, rounding
from constrained_trace_ebm.fsm import EVENTS
from constrained_trace_ebm.losses import margin_loss
from constrained_trace_ebm.pairs import PrefixPair

NEW_TIERS = ("a1", "a2", "a2l")
_KEY = "_probe_rule"  # rule id of the throw-away caches used for single-rule evaluation
_EMPTY = SimpleNamespace(pairs=(), specs={}, roots={})


# ---------------------------------------------------------------------------
# Guard and small helpers
# ---------------------------------------------------------------------------


def _require_fit(corpus, machine, split=FIT):
    """Raise unless `machine` is a FIT machine of `corpus` and the row's split label is FIT."""
    root = corpus.roots.get(machine)
    if split != FIT or root is None or root.tuning_split != FIT:
        raise ValueError(f"jalon2_arms accepts FIT machines only, not {machine!r} (split {split!r})")


_AUTOMATA: dict = {}


def _automaton(rule_id, spec, length):
    key = (rule_id, length)
    if key not in _AUTOMATA:
        _AUTOMATA[key] = dp.from_spec(spec, length)
    return _AUTOMATA[key]


def source_rules(corpus, rows):
    """FIT option-E rows at a seen delay, with the rule at their own k* (D14): ([row + rule_id], {rule_id: spec}).

    Same selection as `scripts/jalon2_step1.kept_sources` (without its oracle audit)."""
    sources, rules = [], {}
    for row in rows:
        _require_fit(corpus, row["fsm_hash"], row["split"])
        if row["k_star"] not in E.SEEN_DELAYS:
            continue
        spec, rule_id = E.rule_at(corpus, row["spec_id"], row["k_star"])
        rules[rule_id] = spec
        sources.append({**row, "rule_id": rule_id})
    return sources, rules


_HASHES: dict = {}


def _make_pair(corpus, rule_id, fsm_hash, tier, positive, negative):
    """Full-length PrefixPair whose hash derives from the content and is absent from the corpus,
    so that FeatureCache recomputes the margins from the events."""
    key = "|".join(["j2", tier, rule_id, *positive, "/", *negative])
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    if id(corpus.pairs) not in _HASHES:
        _HASHES[id(corpus.pairs)] = {p.pair_hash for p in corpus.pairs}
    if digest in _HASHES[id(corpus.pairs)]:
        raise ValueError("pair hash collides with a corpus pair")
    return PrefixPair(parent_pair_hash=digest, spec_id=rule_id, fsm_hash=fsm_hash, tier=tier,
                      horizon=len(positive), regime="matched", length=len(positive),
                      positive=tuple(positive), negative=tuple(negative),
                      positive_violation_index=None, negative_violation_index=None)


def _spec_inputs(cache, rule_ids, arm):
    """The rule inputs of M3, masked exactly as `train._stack` masks them (blind, khid)."""
    dummy = [PrefixPair(parent_pair_hash=f"spec|{r}", spec_id=r, fsm_hash="", tier="spec", horizon=1,
                        regime="matched", length=1, positive=(EVENTS[0],), negative=(EVENTS[0],),
                        positive_violation_index=None, negative_violation_index=None) for r in rule_ids]
    x = train._stack(cache, dummy, "positive", arm)
    return {k: x[k] for k in ("spec_transitions", "spec_labels", "spec_properties", "slot_mask")}


def _check_alphabet(A):
    if tuple(A.alphabet) != tuple(EVENTS):
        raise ValueError("automaton alphabet must be features.EVENTS, in order")


# ---------------------------------------------------------------------------
# M3 on the solvers (A.1, A.2)
# ---------------------------------------------------------------------------


def m3_table(model, spec, A, arm):
    """`table_fn` of solver D: table[t, x] = M3 energy of a with position t replaced by alphabet[x].

    Every neighbour is run again through the machine (hard_state_marginal of the neighbour); a throw-away
    FeatureCache keyed by neighbour index is used, never the training cache (its key would return the states
    of another trace). The cache is made anew at every call: solver D calls table_fn once per round, and a cache
    kept across calls would serve round j the states of round 0 (caught by the shared-cache mutant).
    table[t, a_t] = E(a)."""
    _check_alphabet(A)
    model.eval()

    def table_fn(a):
        cache = train.FeatureCache(_EMPTY, {_KEY: spec})
        a = tuple(a)
        if len(a) != A.T:
            raise ValueError("trace length differs from the automaton horizon")
        traces, cells = [a], []
        for t in range(A.T):
            for x, e in enumerate(A.alphabet):
                if e != a[t]:
                    traces.append(a[:t] + (e,) + a[t + 1:])
                    cells.append((t, x))
        batch = [PrefixPair(parent_pair_hash=f"nb{i}", spec_id=_KEY, fsm_hash="", tier="nb", horizon=A.T,
                            regime="matched", length=A.T, positive=nb, negative=nb,
                            positive_violation_index=None, negative_violation_index=None)
                 for i, nb in enumerate(traces)]
        with torch.no_grad():
            energy = model(**train.on_device(model, train._stack(cache, batch, "positive", arm))).energy
        energy = energy.reshape(-1).cpu().numpy()
        table = np.empty((A.T, len(A.alphabet)))
        for t in range(A.T):
            table[t, A.index[a[t]]] = energy[0]
        for (t, x), value in zip(cells, energy[1:]):
            table[t, x] = value
        return table

    return table_fn


def m3_energy_q(model, spec, A, arm):
    """`energy_q` of solver B: q [T, N] positive float64 -> scalar tensor, differentiable.

    event_dist = q (same order as A.alphabet = EVENTS), state_marginal = features.state_marginal(fsm, q), the
    rule inputs and the arm mask as in `_stack`."""
    _check_alphabet(A)
    cache = train.FeatureCache(_EMPTY, {_KEY: spec})
    rule = _spec_inputs(cache, [_KEY], arm)
    model.eval()

    def energy_q(q):
        return model(event_dist=q[None], step_mask=torch.ones(1, A.T, dtype=torch.float64),
                     state_marginal=features.state_marginal(spec.fsm, q)[None], **rule).energy.reshape(-1)[0]

    return energy_q


# ---------------------------------------------------------------------------
# Data of the arms
# ---------------------------------------------------------------------------


def a1_pairs(corpus, rows, rng, per_trace=1):
    """A1: per valid FIT trace, `per_trace` uniform faulty one-gesture neighbours (same machine, same rule).
    Pair = (positive: the valid trace, negative: the neighbour); tier "a1"."""
    sources, rules = source_rules(corpus, rows)
    out = []
    for row in sources:
        a = tuple(row["events"])
        A = _automaton(row["rule_id"], rules[row["rule_id"]], len(a))
        if not A.accepts(a):
            raise ValueError("a1_pairs expects valid traces")
        distance = dp.dopt_table(A, a)
        faulty = [(t, x) for t in range(A.T) for x, e in enumerate(A.alphabet) if e != a[t] and distance[t, x] > 0]
        for t, x in rng.sample(faulty, min(per_trace, len(faulty))):
            out.append(_make_pair(corpus, row["rule_id"], row["fsm_hash"], "a1", a,
                                  a[:t] + (A.alphabet[x],) + a[t + 1:]))
    return out


@dataclass(frozen=True)
class Label:
    round: int
    kind: str  # "dead end" or "valley"
    positive: tuple
    negative: tuple


def _useful(A, a):
    """Neighbours (t, x) of a where the exact repair distance drops by one."""
    distance = dp.dopt_table(A, a)
    d = distance[0, A.index[a[0]]]
    return [(t, x) for t in range(A.T) for x in range(len(A.alphabet)) if distance[t, x] == d - 1]


def _bad_live_round(rnd):
    return rnd.live and rnd.end in ("dead end", "valley")


def a2_labels(table_fn, A, a0, rng):
    """Run solver D (budget T); for each LIVE round that ends badly, (useful neighbour u, chosen b* or a_j).

    Returns (labels, Descent). Dead rounds give nothing."""
    descent = D.descend(table_fn, A, tuple(a0))
    labels = []
    for j, rnd in enumerate(descent.rounds):
        if not _bad_live_round(rnd):
            continue
        a = descent.path[j]
        useful = _useful(A, a)
        t, x = useful[rng.randrange(len(useful))]
        u = a[:t] + (A.alphabet[x],) + a[t + 1:]
        if rnd.end == "valley":
            b = a
        else:
            t2, x2 = rnd.choice
            b = a[:t2] + (A.alphabet[x2],) + a[t2 + 1:]
        labels.append(Label(j, rnd.end, u, b))
    return labels, descent


def ladder(A, c, rng):
    """An exact optimal repair path from c: c, c_1, ..., c_d (valid), each step a uniform useful neighbour (D20)."""
    path = [tuple(c)]
    for _ in range(A.T + 1):  # each useful step lowers the exact distance by one: at most d_S(c) <= T steps
        if A.accepts(path[-1]):
            return path
        useful = _useful(A, path[-1])
        t, x = useful[rng.randrange(len(useful))]
        a = path[-1]
        path.append(a[:t] + (A.alphabet[x],) + a[t + 1:])
    raise ValueError("no valid trace reached: the steps were not useful")


def ladder_labels(A, labels, path, rng):
    """D20: for each A2 label at round j, the rungs of an exact repair from a_j whose first step is A2's u:
    (c_{i+1}, c_i) for every rung. A2's own pair (u, b*) is kept by the caller."""
    out = []
    for lab in labels:
        rungs = [path[lab.round]] + ladder(A, lab.positive, rng)
        out.extend((lower, higher) for higher, lower in zip(rungs, rungs[1:]))
    return out


def a2_round(model, corpus, registry_rows, arm, rng, rules, with_ladder=False):
    """One collection phase of A2 on registry rows (FIT): (pairs with tier "a2", counts). `with_ladder` (D20,
    A2-ladder) adds the rungs of an exact repair from each a_j, tier "a2l"."""
    pairs = []
    counts = dict(rows=0, rounds=0, live_rounds=0, dead_ends=0, valleys=0, pairs=0, successes=0)
    for row in registry_rows:
        _require_fit(corpus, row["machine"])
        spec = rules[row["rule_id"]]
        A = _automaton(row["rule_id"], spec, row["length"])
        labels, descent = a2_labels(m3_table(model, spec, A, arm), A, tuple(row["events"]), rng)
        counts["rows"] += 1
        counts["rounds"] += len(descent.rounds)
        counts["live_rounds"] += descent.live_rounds
        counts["dead_ends"] += descent.dead_end_count
        counts["valleys"] += descent.valley_count
        counts["successes"] += descent.success
        for lab in labels:
            pairs.append(_make_pair(corpus, row["rule_id"], row["machine"], "a2", lab.positive, lab.negative))
        if with_ladder:
            for lower, higher in ladder_labels(A, labels, descent.path, rng):
                pairs.append(_make_pair(corpus, row["rule_id"], row["machine"], "a2l", lower, higher))
    counts["pairs"] = len(pairs)
    return pairs, counts


@dataclass(frozen=True)
class SoftExample:
    rule_id: str
    fsm_hash: str
    a0: tuple  # the faulty trace the soft trace is centred on
    q: torch.Tensor  # [T, N] float64
    target: float  # -log P(q)
    beta: float
    t: int  # number of one-hot prefix positions


def _soft_rows(A, a0, beta):
    return torch.tensor(np.exp(rounding._centred(A, a0, beta)), dtype=torch.float64)


def _optimal_repair(A, a0):
    path = D.descend(D.exact_table(A), A, a0).path
    if not A.accepts(path[-1]):
        raise ValueError("no exact repair found")
    return path[-1]


def default_law(A, a0, repair, rng, betas):
    """Default law of the soft traces, modelled on what solver B queries (A.2): beta uniform in `betas`, a start
    length t uniform in 0..T-1; the first t positions one-hot on the gestures of an optimal repair of a0 (exact,
    `descend` on the exact table), the rest exp(centred(A, a0, beta)). t <= T-1, so q is never fully one-hot."""
    beta = rng.choice(list(betas))
    t = rng.randrange(A.T)
    q = _soft_rows(A, a0, beta)
    for i in range(t):
        q[i] = 0
        q[i, A.index[repair[i]]] = 1
    return q, beta, t


def a3_soft(corpus, registry_rows, rng, betas=(1, 2, 4, 6), *, rules, n=None, law=default_law):
    """Soft traces of A3: (examples, counts). Target -log P(q) must be finite, else the example is rejected
    and counted. `n` draws (default: one per row), each from a uniform registry row."""
    rows = list(registry_rows)
    for row in rows:
        _require_fit(corpus, row["machine"])
    out, drawn, rejected, repairs = [], 0, 0, {}
    for _ in range(len(rows) if n is None else n):
        i = rng.randrange(len(rows))
        row = rows[i]
        a0 = tuple(row["events"])
        A = _automaton(row["rule_id"], rules[row["rule_id"]], len(a0))
        if i not in repairs:
            repairs[i] = _optimal_repair(A, a0)
        q, beta, t = law(A, a0, repairs[i], rng, betas)
        target = D.neg_log_p_torch(A)(q).item()
        drawn += 1
        if not _finite(target):
            rejected += 1
            continue
        out.append(SoftExample(row["rule_id"], row["machine"], a0, q, target, float(beta), t))
    return out, dict(drawn=drawn, rejected=rejected, kept=len(out))


def _finite(x):
    return math.isfinite(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _pair_inputs(cache, batch, side, arm):
    return train._stack(cache, batch, side, arm)


def _soft_inputs(cache, batch, arm):
    q = torch.stack([e.q for e in batch])
    marginal = torch.stack([features.state_marginal(cache.spec(e.rule_id).fsm, e.q) for e in batch])
    return dict(event_dist=q, step_mask=torch.ones(q.shape[:2], dtype=torch.float64), state_marginal=marginal,
                **_spec_inputs(cache, [e.rule_id for e in batch], arm))


def _soft_batch(soft, rng, size=64):
    length = soft[rng.randrange(len(soft))].q.shape[0]
    group = [e for e in soft if e.q.shape[0] == length]
    return rng.sample(group, min(size, len(group)))


def _soft_mse(model, cache, soft, arm, size=128):
    """Mean squared error on a fixed slice of the soft examples (no augmentation)."""
    if not soft:
        return None
    fixed = sorted(soft, key=lambda e: (e.q.shape[0], e.rule_id, e.beta, e.t, e.target))[:size]
    model.eval()
    total = 0.0
    with torch.no_grad():
        for length in sorted({e.q.shape[0] for e in fixed}):
            group = [e for e in fixed if e.q.shape[0] == length]
            energy = model(**_soft_inputs(cache, group, arm)).energy.reshape(-1)
            total += ((energy - torch.tensor([e.target for e in group], dtype=torch.float64)) ** 2).sum().item()
    return total / len(fixed)


def init_path(init, base_arm, seed):
    path = Path(init)
    return path / f"{base_arm}_s{seed}.pt" if path.is_dir() else path


def state_hash(state_dict):
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        digest.update(key.encode())
        digest.update(state_dict[key].detach().cpu().double().numpy().tobytes())
    return digest.hexdigest()


def load_init(arm, base_arm, init, seed):
    """Model of seed i starting from the weights of seed i (the seed written in the checkpoint is checked).
    `init` is a checkpoint file, or a folder holding `<base_arm>_s<seed>.pt`."""
    path = init_path(init, base_arm, seed)
    payload = torch.load(path, weights_only=False, map_location="cpu")
    if payload["arm"] != base_arm or payload["model_seed"] != seed:
        raise ValueError(f"{path}: holds arm {payload['arm']!r} seed {payload['model_seed']}, "
                         f"expected {base_arm!r} seed {seed}")
    model = train._build_model(arm).cpu().double()
    model.load_state_dict(payload["state_dict"])
    return model


def train_arm(corpus, rows, arm, base_arm, init, j1_pairs, new_pairs=None, soft=None, *, steps, share=0.5,
              soft_weight=1.0, seed=0, log=None, checkpoint=None, rules=None, phases=1, collect=None,
              balance_new=False, margin_new=0.5):
    """FIT-only continuation of M3 from `init` (seed i -> seed i): Adam 1e-3, CPU float64, margin loss (0.5, 1e-2).

    Each step: with probability `share` a batch of the new pairs (a1/a2), else a batch of the milestone 1 pairs
    (`_stream`); same permutations/rename as `fit_model`. With `soft` (A3), every step also adds
    `soft_weight * mean((E(q) - target)^2)` on a batch of soft traces. The blind control is `arm=base_arm=
    "m3s_blind"`: the mask is applied inside `_stack` / `_spec_inputs` for every kind of batch.

    A2: `phases > 1` with `collect(model, phase) -> pairs` called at every phase boundary; the pairs it returns
    are added to the new pairs, optimiser and model continue. `balance_new`: the new-pair batches draw their kind
    (a1 or a2) uniformly, so the few a2 pairs are not drowned by the a1 pairs (fit test, 25/11: 149 a2 pairs among
    8 213 new pairs reached 49 % ranking accuracy without it). `margin_new`: the margin of the new-pair batches
    (the milestone 1 pairs keep 0.5). With the scale term, valid and faulty traces settle about one margin apart;
    A2 asks for a ladder among faulty traces (up to five rungs), which a 0.5 margin per rung cannot fit inside that
    gap (fit diagnostic, 25/11: more A2 pairs, more valleys).

    Returns (model, summary)."""
    if arm not in train.M3_ARMS or steps < 1 or not j1_pairs or phases < 1:
        raise ValueError("train_arm needs an M3 arm, positive steps, phases and nonempty milestone 1 pairs")
    new_pairs = list(new_pairs or [])
    soft = list(soft or [])
    for hash_ in {p.fsm_hash for p in [*j1_pairs, *new_pairs]} | {e.fsm_hash for e in soft}:
        _require_fit(corpus, hash_)
    started = time.perf_counter()
    model = load_init(arm, base_arm, init, seed)
    init_sha = state_hash(model.state_dict())
    extra = {**E.extra_specs(corpus, [r for r in rows if r["split"] == FIT]), **(rules or {})}
    cache = train.FeatureCache(corpus, extra)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng, generator = random.Random(seed), torch.Generator().manual_seed(seed)
    fixed = jalon1.dev_slice(list(j1_pairs), size=320)
    j1_stream = R._stream(list(j1_pairs), rng, False)
    new_stream = R._stream(new_pairs, rng, balance_new) if new_pairs else None
    boundaries = {steps * k // phases: k for k in range(1, phases)}
    curve, collections = [], []
    for step in range(1, steps + 1):
        model.train()
        from_new = new_stream is not None and rng.random() < share
        batch = next(new_stream if from_new else j1_stream)
        sides = [_pair_inputs(cache, batch, side, arm) for side in ("positive", "negative")]
        permutation = R.permutations(len(batch), generator)
        pos, neg = [model(**R.rename(x, permutation)).energy.reshape(-1) for x in sides]
        loss = margin_loss(pos, neg, margin=margin_new if from_new else 0.5, alpha=1e-2)
        if soft:
            sb = _soft_batch(soft, rng)
            x = _soft_inputs(cache, sb, arm)
            energy = model(**R.rename(x, R.permutations(len(sb), generator))).energy.reshape(-1)
            target = torch.tensor([e.target for e in sb], dtype=torch.float64)
            loss = loss + soft_weight * ((energy - target) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite FIT loss")
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step in boundaries and collect is not None and step < steps:
            fresh, counts = collect(model, boundaries[step])
            for hash_ in {p.fsm_hash for p in fresh}:
                _require_fit(corpus, hash_)
            new_pairs.extend(fresh)
            new_stream = R._stream(list(new_pairs), rng, balance_new) if new_pairs else None
            collections.append(dict(step=step, phase=boundaries[step], **counts))
        if step == 1 or step % 50 == 0 or step == steps:
            point = {"step": step, "loss": loss.item(),
                     "fit_tiers": R.tier_accuracy(model, cache, fixed + jalon1.dev_slice(new_pairs, 320), arm),
                     "soft_mse": _soft_mse(model, cache, soft, arm), "new_pairs": len(new_pairs)}
            curve.append(point)
            if log:
                log(point)
    summary = dict(arm=arm, base_arm=base_arm, seed=seed, steps=steps, share=share, soft_weight=soft_weight,
                   balance_new=balance_new, margin_new=margin_new,
                   phases=phases, n_j1=len(j1_pairs), n_new=len(new_pairs), n_soft=len(soft),
                   init_sha=init_sha, final_sha=state_hash(model.state_dict()), collections=collections,
                   curve=curve, seconds=time.perf_counter() - started)
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arm": arm, "model_seed": seed, "state_dict": model.state_dict(), "best_step": steps,
                    "best_dev_accuracy": None, "selection": "final_fit_only", "steps": steps,
                    "precision": "float64", "balanced": False, "held": None, "curve": curve,
                    "init_sha": init_sha, "recipe": {k: v for k, v in summary.items() if k != "curve"}},
                   checkpoint)
    return model, summary


def a2_collector(corpus, registry_rows, arm, rules, seed, rows_per_phase, with_ladder=False):
    """`collect` for `train_arm`: a2_round on `rows_per_phase` uniform FIT registry rows, with the current model."""
    rows = list(registry_rows)
    rng = random.Random(seed)

    def collect(model, phase):
        sample = rng.sample(rows, min(rows_per_phase, len(rows)))
        return a2_round(model, corpus, sample, arm, rng, rules, with_ladder)

    return collect
