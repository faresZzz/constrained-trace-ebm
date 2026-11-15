"""T10 (samplers part) -- `exact/samplers.py`, arms S1 and S2 (protocol task 6).

Expected API:

    samplers.random_sampler(spec, a0, rng, budget)   S1: optim.random_repair
    samplers.cem_sampler(spec, a0, rng, budget)      S2: the CEM loop of arms.py,
                                                     copied with the iteration
                                                     count as budget // 30 (at least 1)
Both return an object with .events and .feu_spent; budget = m x 3T, m in {1, 4, 16}.
"""

import random

from tests.exact import bruteforce as BF
from tests.exact.harness import three_way


def _cases():
    for _, make, T in BF.E0_CASES:
        spec = make()
        valid = BF.spec_valid(spec)
        pool = [a for a in BF.all_traces(BF.EVENTS, T) if not valid(a)]
        for a0 in random.Random(0).sample(pool, 2):
            yield spec, a0


def t10_samplers_budget(impl):
    """No sampler spends more than its budget m x 3T (m = 1, 4, 16)."""
    sp = impl.samplers
    for spec, a0 in _cases():
        for m in (1, 4, 16):
            budget = m * 3 * len(a0)
            for sampler in (sp.random_sampler, sp.cem_sampler):
                if sampler is sp.cem_sampler and budget < 30:
                    continue  # one CEM iteration is 30 evaluations; dev horizons (T >= 14) never go below (journal)
                out = sampler(spec, a0, random.Random(1), budget)
                assert 0 < out.feu_spent <= budget, (m, a0)
                assert len(out.events) == len(a0)


def t10_samplers_reproducible(impl):
    """The same seed gives the same trace."""
    sp = impl.samplers
    for spec, a0 in _cases():
        for sampler in (sp.random_sampler, sp.cem_sampler):
            assert sampler(spec, a0, random.Random(5), 48).events == sampler(spec, a0, random.Random(5), 48).events


CHECKS = {
    "T10_samplers_budget": (t10_samplers_budget, ["sampler_ignores_budget"]),
    "T10_samplers_reproducible": (t10_samplers_reproducible, ["sampler_unseeded"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("samplers",))
