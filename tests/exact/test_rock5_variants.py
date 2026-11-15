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
from tests.exact import reference
from tests.exact.harness import three_way


def _e0_cases():
    for _, make, T in BF.E0_CASES:
        spec = make()
        valid = BF.spec_valid(spec)
        pool = [a for a in BF.all_traces(BF.EVENTS, T) if not valid(a)]
        for a0 in random.Random(0).sample(pool, 4):
            yield spec, a0


def t11_arm_table(impl):
    """G0 has no switch, G1 to G5 one each, G6 all five together."""
    arms = impl.rock5_variants.ARMS
    assert set(arms) == {f"G{k}" for k in range(7)}
    assert arms["G0"] == {}
    merged = {}
    for k in range(1, 6):
        assert len(arms[f"G{k}"]) == 1
        merged.update(arms[f"G{k}"])
    assert arms["G6"] == merged and len(merged) == 5


def t11_g0_equals_rock5_e0(impl):
    """Non-regression: G0 returns exactly optim.gradient_repair's outcome, same seed."""
    rv = impl.rock5_variants
    for k, (spec, a0) in enumerate(_e0_cases()):
        assert rv.repair(spec, a0, random.Random(k), **rv.ARMS["G0"]) == gradient_repair(spec, a0, random.Random(k))


def t11_start_at_a0_ignores_seed(impl):
    """G1 and G6 start at a0: two different seeds give the same trace."""
    rv = impl.rock5_variants
    for arm in ("G1", "G6"):
        for spec, a0 in _e0_cases():
            a = rv.repair(spec, a0, random.Random(0), **rv.ARMS[arm])
            b = rv.repair(spec, a0, random.Random(1), **rv.ARMS[arm])
            assert a.events == b.events, arm


def t11_g0_equals_rock5_exploration(impl):
    """The protocol's check: 10 exploration traces of dev, same seed passed to both."""
    corpus = reference.corpus()
    instances = reference.registry.dev_registry(corpus)
    exploration, _ = reference.registry.split(instances, reference.registry.exploration_ids())
    rv = impl.rock5_variants
    for k, inst in enumerate(exploration[:10]):
        spec = corpus.specs[inst.spec_id].spec
        want = gradient_repair(spec, inst.start_events, random.Random(k))
        assert rv.repair(spec, inst.start_events, random.Random(k), **rv.ARMS["G0"]) == want, inst.instance_id




FAST = {
    "T11_arm_table": (t11_arm_table, ["g6_incomplete"]),
    "T11_g0_equals_rock5_e0": (t11_g0_equals_rock5_e0, ["g0_other_renorm"]),
    "T11_start_at_a0_ignores_seed": (t11_start_at_a0_ignores_seed, ["start_uses_rng"]),
}
SLOW = {"T11_g0_equals_rock5_exploration": (t11_g0_equals_rock5_exploration, ["g0_other_renorm"])}

test_real, test_reference_passes, test_mutant_fails = three_way(FAST, needs=("rock5_variants",))
test_real_slow, test_reference_passes_slow, test_mutant_fails_slow = three_way(
    SLOW, needs=("rock5_variants",), marks=(pytest.mark.slow,))
