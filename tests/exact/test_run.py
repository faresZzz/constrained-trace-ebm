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

import pytest

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import oracle
from constrained_trace_ebm.search import min_hamming_repair
from constrained_trace_ebm.synthesis import RepairInstance
from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import run
except ImportError:
    run = None

PROTOCOL_ARMS = (
    ["R1", "R1*", "R2", "R3", "R4"]
    + [f"G{k}" for k in range(7)]
    + ["U0", "U1", "U2"]
    + [f"S{s}_m{m}" for s in (1, 2) for m in (1, 4, 16)]
)


@pytest.fixture(autouse=True)
def _module_written():
    if run is None:
        pytest.fail("exact/run.py is not written yet (task 7)")


@pytest.fixture(scope="module")
def toy_instance():
    """A hand-built repair instance on handshake k=2 with d_opt = 2, at T = 10 so
    that every budget m x 3T is at least one CEM iteration (30 evaluations)."""
    spec, T = FS.handshake(k=2), 10
    rng = random.Random(0)
    while True:
        a0 = tuple(rng.choice(BF.EVENTS) for _ in range(T))
        found = min_hamming_repair(spec, a0)
        if found is not None and found[1] == 2:
            break
    inst = RepairInstance(
        instance_id="toy:r2", spec_id="handshake_k2", fsm_hash="toy", near_cluster_id=0,
        tier="toy", horizon=T, base_pair_hash="toy", start_events=a0, d_opt=2, optimal_repair=found[0],
    )
    return spec, inst


# ------------------------------------------------------------------ T13
def test_t13_arm_lists():
    assert list(run.ARMS) == PROTOCOL_ARMS
    assert set(run.DETERMINISTIC_ARMS) == {"R1", "R1*", "R2", "R3", "R4", "G1", "G6", "U0"}


def test_t13_derived_seeds():
    s = run.derive_seed("G0", "abc:r1", 0)
    assert isinstance(s, int) and s == run.derive_seed("G0", "abc:r1", 0)
    others = {run.derive_seed("G2", "abc:r1", 0), run.derive_seed("G0", "abd:r1", 0), run.derive_seed("G0", "abc:r1", 1)}
    assert s not in others and len(others) == 3


def test_t13_deterministic_arms_repeat(toy_instance):
    spec, inst = toy_instance
    for arm in sorted(run.DETERMINISTIC_ARMS):
        a = run.run_arm(arm, spec, inst, rep=0)
        b = run.run_arm(arm, spec, inst, rep=1)
        assert a["events"] == b["events"], arm


# ------------------------------------------------------------------ T14
def test_t14_every_output_goes_through_the_oracle(toy_instance, monkeypatch):
    spec, inst = toy_instance
    real = oracle.check
    calls = []

    def counting(s, trace):
        calls.append(trace)
        return real(s, trace)

    monkeypatch.setattr(oracle, "check", counting)
    for arm in run.ARMS:
        before = len(calls)
        row = run.run_arm(arm, spec, inst, rep=0)
        assert len(calls) > before, arm
        assert row["valid"] == real(spec, calls[-1]).valid
        assert tuple(calls[-1].events) == tuple(row["events"]), arm
