"""Jalon 1, step 3: the option-E corpus (exact sampler, registries, pairs, cache).

Each check is a function run on the real code (must pass) and on a broken copy
(must fail with AssertionError): project rule 31.
"""

from __future__ import annotations

import dataclasses
import itertools
import random
from collections import Counter

import pytest

from constrained_trace_ebm import option_e as E
from constrained_trace_ebm import train
from constrained_trace_ebm.dataset import FIT, load_corpus
from constrained_trace_ebm.features import _K_OFFSET
from constrained_trace_ebm.fsm import Spec, Trace, derive_states, handshake
from constrained_trace_ebm.oracle import check

_SPEC = handshake()
_PROP, _OTHERS = E.split_rule(_SPEC)


# ---------------------------------------------------------------- the exact table


def _brute_counts(horizon: int) -> Counter:
    """Every legal walk, W by the judge, class by `k_star` (capped at 12 like the table)."""
    fsm = _SPEC.fsm
    out: Counter = Counter()
    for events in itertools.product(sorted({e for (_, e) in fsm.transitions}), repeat=horizon):
        states = derive_states(fsm, events)
        if -1 in states or not check(Spec(fsm=fsm, properties=_OTHERS), Trace(events=events)).valid:
            continue
        cls = E.k_star(_PROP, fsm, states, events)
        if cls[0] <= 12:
            out[cls] += 1
    return out


def _check_counts(table_cls=E.WalkTable, horizon: int = 7) -> None:
    table = table_cls(_SPEC, horizon)
    brute = _brute_counts(horizon)
    got = Counter({(k, fe): table.count(k, fe) for k in range(13) for fe in (False, True)})
    assert +got == brute, (got, brute)


def test_table_counts_match_brute_force() -> None:
    _check_counts()


class _EndOffByOne(E.WalkTable):
    @staticmethod
    def classify(state):  # forgets the "+ 1" of an obligation open at the end
        _, age, m = state
        end = 0 if age is None else age
        return max(m, end), end > 0 and end >= m


def test_table_counts_reject_off_by_one() -> None:
    with pytest.raises(AssertionError):
        _check_counts(_EndOffByOne)


def _check_uniform(table_cls=E.WalkTable) -> None:
    """Every member of a small class is drawn, none more than twice as often as another."""
    table = table_cls(_SPEC, 6)
    k, fe = min(((k, fe) for k in range(13) for fe in (False, True) if table.count(k, fe) > 5),
                key=lambda c: table.count(*c))
    n = table.count(k, fe)
    freq = Counter(table.sample(k, fe, random.Random(i)) for i in range(400 * n))
    assert len(freq) == n and max(freq.values()) < 2 * min(freq.values()), freq


def test_sampler_is_uniform() -> None:
    _check_uniform()


class _IgnoresCounts(E.WalkTable):
    def sample(self, k_star, from_end, rng):  # picks predecessors uniformly, not by their counts
        layers = self.layers
        self.layers = [{x: 1 for x in layer} for layer in layers[:-1]] + [layers[-1]]
        try:
            return super().sample(k_star, from_end, rng)
        finally:
            self.layers = layers


def test_sampler_uniformity_rejects_unweighted_walk() -> None:
    with pytest.raises(AssertionError):
        _check_uniform(_IgnoresCounts)


# ---------------------------------------------------------------- the registries


@pytest.fixture(scope="module")
def small():
    corpus = load_corpus()
    roots = sorted(corpus.roots)[:24]
    specs = {k: v for k, v in corpus.specs.items() if v.fsm_hash in roots}
    sub = dataclasses.replace(corpus, specs=specs)
    return sub, E.build(sub, 7, n_fit=2, n_eval=2)


def _check_registries(corpus, result) -> None:
    rows = result["traces"]
    assert rows
    per_cell: dict = {}
    for row in rows:
        name, split = row["registry"], row["split"]
        k_values, from_end, splits = E.REGISTRIES[name]
        assert split in splits and corpus.roots[row["fsm_hash"]].tuning_split == split
        spec = corpus.specs[row["spec_id"]].spec
        prop, _ = E.split_rule(spec)
        events = tuple(row["events"])
        assert len(events) == row["horizon"]
        assert E.k_star(prop, spec.fsm, derive_states(spec.fsm, events), events) == (row["k_star"], from_end)
        for k in range(1, 13):  # the judge itself: the step sits at k*
            assert check(E.spec_at(spec, k), Trace(events=events)).valid == (k >= row["k_star"])
        per_cell.setdefault((row["cell"], name), Counter())[(row["horizon"], row["k_star"])] += 1
    n = {FIT: result["n_fit"]}
    for (cell, name), tally in per_cell.items():  # k* equalised in every cell, both horizons
        k_values = E.REGISTRIES[name][0]
        split = next(r["split"] for r in rows if r["cell"] == cell)
        assert tally == Counter({(h, k): n.get(split, result["n_eval"]) for h in E.HORIZONS for k in k_values})
    assert sum(t["cells"] for t in result["counts"].values()) == len(per_cell)


def test_registries_are_exact_and_equalised(small) -> None:
    _check_registries(*small)


def test_registries_check_rejects_unequal_cell(small) -> None:
    corpus, result = small
    broken = dict(result, traces=result["traces"][1:])  # one trace lost: its cell is no longer equalised
    with pytest.raises(AssertionError):
        _check_registries(corpus, broken)


def test_registries_check_rejects_shifted_k_star(small) -> None:
    corpus, result = small
    rows = [dict(r, k_star=r["k_star"] + 1) if i == 0 else r for i, r in enumerate(result["traces"])]
    with pytest.raises(AssertionError):
        _check_registries(corpus, dict(result, traces=rows))


# ---------------------------------------------------------------- the pairs


def _accuracy(pairs, energy) -> float:
    """Paired accuracy of an energy (spec, events) -> float; a tie counts as a failure."""
    return sum(energy(p.spec_id, p.positive, p) < energy(p.spec_for("negative"), p.negative, p) for p in pairs) / len(pairs)


def _check_pairs(corpus, rows, rng=None) -> tuple[float, float]:
    """Delay-only energy wins every two-rule pair and no same-delay pair; the exact energy wins all.

    Returns the delay-only accuracies (two-rule, same-delay)."""
    fit = [r for r in rows if r["registry"] == "fit"]
    rules = E.two_rule_pairs(corpus, fit)
    traces = E.same_delay_pairs(corpus, fit, rng or random.Random(0))
    specs = E.extra_specs(corpus, fit)
    assert rules and traces
    assert all(E.split_rule(specs[s])[0].k in E.SEEN_DELAYS for p in rules + traces for s in (p.spec_id, p.spec_for("negative")))

    def k_of(spec_id):
        return E.split_rule(specs[spec_id])[0].k

    def exact(spec_id, events, _p):
        spec = specs[spec_id]
        ks, _ = E.k_star(E.split_rule(spec)[0], spec.fsm, derive_states(spec.fsm, events), events)
        return max(0, ks - k_of(spec_id))

    def delay_only(spec_id, _events, _p):
        return -k_of(spec_id)

    assert _accuracy(rules, exact) == 1.0 and _accuracy(traces, exact) == 1.0
    acc = (_accuracy(rules, delay_only), _accuracy(traces, delay_only))
    assert acc == (1.0, 0.0), acc
    return acc


def test_pairs_separate_the_delay_only_cheat(small) -> None:
    corpus, result = small
    _check_pairs(corpus, result["traces"])


def test_pairs_check_rejects_two_rule_pairs_only(small, monkeypatch) -> None:
    corpus, result = small
    # broken: the corpus as first written, with no same-delay pairs -> delay-only wins everything
    monkeypatch.setattr(E, "same_delay_pairs", lambda c, rows, rng: E.two_rule_pairs(c, rows))
    with pytest.raises(AssertionError):
        _check_pairs(corpus, result["traces"])


# ---------------------------------------------------------------- the cache reads the negative's rule


class _SpecForBroken(E.PrefixPair):
    def spec_for(self, side):  # forgets the negative's own rule
        return self.spec_id


def _check_cache_reads_negative_rule(corpus, rows, pair_cls=None) -> None:
    rows = rows[:4]
    pairs = E.two_rule_pairs(corpus, rows)
    if pair_cls is not None:
        pairs = [pair_cls(**{f.name: getattr(p, f.name) for f in dataclasses.fields(p)}) for p in pairs]
    cache = train.FeatureCache(corpus, E.extra_specs(corpus, rows))
    # slots are sorted by id: "never:..." then "respond:..." then the goal
    for side, pick in (("positive", min), ("negative", max)):
        props = train._stack(cache, pairs, side, "global")["spec_properties"]
        expected = [pick(d for d in E.SEEN_DELAYS if (d >= r["k_star"]) == (side == "positive")) / 10 for r in rows]
        assert props[:, 1, _K_OFFSET].tolist() == pytest.approx(expected), (side, props[:, 1, _K_OFFSET])


def test_cache_reads_negative_rule(small) -> None:
    corpus, result = small
    _check_cache_reads_negative_rule(corpus, [r for r in result["traces"] if r["registry"] == "fit"])


def test_cache_check_rejects_single_rule_pairs(small) -> None:
    corpus, result = small
    with pytest.raises(AssertionError):
        _check_cache_reads_negative_rule(corpus, [r for r in result["traces"] if r["registry"] == "fit"], _SpecForBroken)
