"""T13 (seeds, deterministic arms) and T14 (every output judged) -- `exact/run.py`
(protocol task 7).

Expected API:

    run.MASTER_SEED = 20261115
    run.derive_seed(arm, instance_id, rep)   int from SHA-256 of
                                             (MASTER_SEED, arm, instance_id, rep)
    run.ARMS                 the 21 arm names: R1, R1*, R2, R3, R4, G0..G6, U0, U1,
                             U2, S1_m1, S1_m4, S1_m16, S2_m1, S2_m4, S2_m16
    run.DETERMINISTIC_ARMS   {"R1", "R1*", "R2", "R3", "R4", "G1", "G6", "U0"}
    run.run_arm(arm, spec, inst, rep=0) -> dict with at least "events", "valid", "feu";
                             "valid" comes from `oracle.check`, called through the
                             module attribute (so a test can count the calls)
"""

import random

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import oracle
from constrained_trace_ebm.search import min_hamming_repair
from constrained_trace_ebm.synthesis import RepairInstance
from tests.exact.harness import three_way

PROTOCOL_ARMS = (
    ["R1", "R1*", "R2", "R3", "R4"]
    + [f"G{k}" for k in range(7)]
    + ["U0", "U1", "U2"]
    + [f"S{s}_m{m}" for s in (1, 2) for m in (1, 4, 16)]
)
_INSTANCE = {}


def _toy_instance():
    """A hand-built repair instance on handshake k=2 with d_opt = 2, at T = 10 so
    that every budget m x 3T is at least one CEM iteration (30 evaluations)."""
    if not _INSTANCE:
        spec, T = FS.handshake(k=2), 10
        rng = random.Random(0)
        while True:
            a0 = tuple(rng.choice(FS.EVENTS) for _ in range(T))
            found = min_hamming_repair(spec, a0)
            if found is not None and found[1] == 2:
                break
        _INSTANCE["i"] = spec, RepairInstance(
            instance_id="toy:r2", spec_id="handshake_k2", fsm_hash="toy", near_cluster_id=0,
            tier="toy", horizon=T, base_pair_hash="toy", start_events=a0, d_opt=2, optimal_repair=found[0],
        )
    return _INSTANCE["i"]


def t13_arm_lists(impl):
    """The 21 arms of the protocol, in order; the 8 deterministic ones."""
    assert list(impl.run.ARMS) == PROTOCOL_ARMS
    assert set(impl.run.DETERMINISTIC_ARMS) == {"R1", "R1*", "R2", "R3", "R4", "G1", "G6", "U0"}


def t13_derived_seeds(impl):
    """A seed depends on (arm, instance, repetition), each of them, and on nothing else."""
    ds = impl.run.derive_seed
    s = ds("G0", "abc:r1", 0)
    assert isinstance(s, int) and s == ds("G0", "abc:r1", 0)
    others = {ds("G2", "abc:r1", 0), ds("G0", "abd:r1", 0), ds("G0", "abc:r1", 1)}
    assert s not in others and len(others) == 3


def t13_deterministic_arms_repeat(impl):
    """A deterministic arm returns the same trace at repetitions 0 and 1."""
    spec, inst = _toy_instance()
    for arm in sorted(impl.run.DETERMINISTIC_ARMS):
        assert impl.run.run_arm(arm, spec, inst, rep=0)["events"] == impl.run.run_arm(arm, spec, inst, rep=1)["events"], arm


def t14_every_output_judged(impl):
    """P5: every arm's output goes through oracle.check, and 'valid' is the oracle's verdict."""
    spec, inst = _toy_instance()
    real = oracle.check
    calls = []

    def counting(s, trace):
        calls.append(trace)
        return real(s, trace)

    oracle.check = counting
    try:
        for arm in impl.run.ARMS:
            before = len(calls)
            row = impl.run.run_arm(arm, spec, inst, rep=0)
            assert len(calls) > before, arm
            assert tuple(calls[-1].events) == tuple(row["events"]), arm
            assert row["valid"] == real(spec, calls[-1]).valid, arm
    finally:
        oracle.check = real


CHECKS = {
    "T13_arm_lists": (t13_arm_lists, ["arm_list_missing_r1_star"]),
    "T13_derived_seeds": (t13_derived_seeds, ["seed_ignores_rep"]),
    "T13_deterministic_arms_repeat": (t13_deterministic_arms_repeat, ["deterministic_arm_uses_seed"]),
    "T14_every_output_judged": (t14_every_output_judged, ["skips_oracle"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("run",))
