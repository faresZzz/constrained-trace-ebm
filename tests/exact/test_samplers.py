"""T10 (samplers part) -- `exact/samplers.py`, arms S1 and S2 (protocol task 6).

Expected API:

    samplers.random_sampler(spec, a0, rng, budget)   S1: optim.random_repair
    samplers.cem_sampler(spec, a0, rng, budget)      S2: the CEM loop of arms.py,
                                                     copied with the iteration
                                                     count as budget // 30 (at least 1)
Both return an object with .events and .feu_spent; budget = m x 3T, m in {1, 4, 16}.
"""

import random

import pytest

from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import samplers
except ImportError:
    samplers = None


@pytest.fixture(autouse=True)
def _module_written():
    if samplers is None:
        pytest.fail("exact/samplers.py is not written yet (task 6)")


def _cases():
    for _, make, T in BF.E0_CASES:
        spec = make()
        valid = BF.spec_valid(spec)
        pool = [a for a in BF.all_traces(BF.EVENTS, T) if not valid(a)]
        for a0 in random.Random(0).sample(pool, 3):
            yield spec, a0


@pytest.mark.parametrize("m", [1, 4, 16])
def test_t10_samplers_respect_budget(m):
    for spec, a0 in _cases():
        budget = m * 3 * len(a0)
        for sampler in (samplers.random_sampler, samplers.cem_sampler):
            if sampler is samplers.cem_sampler and budget < 30:
                continue  # one CEM iteration is 30 evaluations; dev horizons (T >= 14) never go below (journal)
            out = sampler(spec, a0, random.Random(1), budget)
            assert 0 < out.feu_spent <= budget, (sampler.__name__, a0)
            assert len(out.events) == len(a0)


def test_t10_samplers_reproducible():
    spec, a0 = next(_cases())
    for sampler in (samplers.random_sampler, samplers.cem_sampler):
        a = sampler(spec, a0, random.Random(5), 48)
        b = sampler(spec, a0, random.Random(5), 48)
        assert a.events == b.events
