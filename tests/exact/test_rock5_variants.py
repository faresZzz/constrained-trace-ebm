"""T11 -- `exact/rock5_variants.py`, arms G0 to G6 (protocol task 6).

`optim.py` stays frozen; the module is a copy of `gradient_repair` with five
switches. Expected API:

    rock5_variants.ARMS        {"G0": {}, "G1": {"start_at_a0": True},
                                "G2": {"check_iterates": True}, "G3": {"anneal": True},
                                "G4": {"reset_adam": True}, "G5": {"radius": 4},
                                "G6": the five together}
    rock5_variants.repair(spec, a0, rng, **switches) -> optim.SearchOutcome
"""

import random

import pytest

from constrained_trace_ebm.optim import gradient_repair
from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import rock5_variants
except ImportError:
    rock5_variants = None


@pytest.fixture(autouse=True)
def _module_written():
    if rock5_variants is None:
        pytest.fail("exact/rock5_variants.py is not written yet (task 6)")


def _e0_cases():
    for _, make, T in BF.E0_CASES:
        spec = make()
        valid = BF.spec_valid(spec)
        pool = [a for a in BF.all_traces(BF.EVENTS, T) if not valid(a)]
        for a0 in random.Random(0).sample(pool, 4):
            yield spec, a0


def test_t11_arm_table():
    arms = rock5_variants.ARMS
    assert set(arms) == {f"G{k}" for k in range(7)}
    assert arms["G0"] == {}
    merged = {}
    for k in range(1, 6):
        assert len(arms[f"G{k}"]) == 1
        merged.update(arms[f"G{k}"])
    assert arms["G6"] == merged


def test_t11_g0_equals_frozen_rock5_on_e0():
    for k, (spec, a0) in enumerate(_e0_cases()):
        want = gradient_repair(spec, a0, random.Random(k))
        got = rock5_variants.repair(spec, a0, random.Random(k), **rock5_variants.ARMS["G0"])
        assert got == want


@pytest.mark.parametrize("arm", ["G1", "G6"])
def test_t11_start_at_a0_arms_ignore_the_seed(arm):
    for spec, a0 in _e0_cases():
        a = rock5_variants.repair(spec, a0, random.Random(0), **rock5_variants.ARMS[arm])
        b = rock5_variants.repair(spec, a0, random.Random(1), **rock5_variants.ARMS[arm])
        assert a.events == b.events


@pytest.mark.slow
def test_t11_g0_equals_frozen_rock5_on_exploration():
    """The protocol's check: 10 exploration traces, same seed passed to both."""
    from constrained_trace_ebm.dataset import load_corpus
    from constrained_trace_ebm.exact import registry

    corpus = load_corpus()
    instances = registry.dev_registry(corpus)
    exploration, _ = registry.split(instances, registry.exploration_ids())
    for k, inst in enumerate(sorted(exploration, key=lambda i: i.instance_id)[:10]):
        spec = corpus.specs[inst.spec_id].spec
        want = gradient_repair(spec, inst.start_events, random.Random(k))
        got = rock5_variants.repair(spec, inst.start_events, random.Random(k), **rock5_variants.ARMS["G0"])
        assert got == want, inst.instance_id
