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
    run.ENERGIES             the 7 energies of A3, in order
    run.energy_rows(spec, inst)   one row per energy: energy, outcome, steps, hamming,
                             valid (oracle) of the greedy descent from a0 (T15, added
                             16/11 with the energies pass)
    run.instance_facts(spec, inst)  instance_id, spec_id, fsm_hash, tier, horizon,
                             d_opt, n_opt, log_sat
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


def _energy_instance():
    """handshake k=2 at T = 4 (1 296 traces, small enough for the brute reference):
    d_opt = 3, 14 optimal repairs, and E_conf's greedy descent stops on a plateau."""
    spec = FS.handshake(k=2)
    a0 = ("req0", "req0", "req1", "rel0")
    return spec, RepairInstance(
        instance_id="toy4:r3", spec_id="handshake_k2", fsm_hash="m_toy", near_cluster_id=0, tier="toy",
        horizon=4, base_pair_hash="toy4", start_events=a0, d_opt=3, optimal_repair=a0,
    )


def t15_energy_pass(impl):
    """A3 pass: the seven energies, each descent judged by the oracle; on d_opt the descent
    takes exactly d_opt steps to a valid trace (theorem 5.3); here E_conf stops on a plateau."""
    spec, inst = _energy_instance()
    rows = {r["energy"]: r for r in impl.run.energy_rows(spec, inst)}
    assert tuple(rows) == tuple(impl.run.ENERGIES) == ("E_conf", "d_opt", "E_b0.5", "E_b1", "E_b2", "E_b6", "E_bstar")
    d = rows["d_opt"]
    assert d["outcome"] == "valid" and d["valid"] and d["steps"] == d["hamming"] == 3, d
    assert rows["E_conf"]["outcome"] == "valley" and not rows["E_conf"]["valid"], rows["E_conf"]
    for r in rows.values():
        assert r["valid"] == (r["outcome"] == "valid") and r["steps"] >= r["hamming"], r


def t15_instance_facts(impl):
    """N_opt and log|Sat| by enumeration; the bootstrap unit is the machine (fsm_hash)."""
    import itertools
    import math
    spec, inst = _energy_instance()
    f = impl.run.instance_facts(spec, inst)
    valid = [b for b in itertools.product(FS.EVENTS, repeat=4) if oracle.check(spec, FS.Trace(events=b)).valid]
    dists = [sum(x != y for x, y in zip(inst.start_events, b)) for b in valid]
    assert f["d_opt"] == min(dists) == 3 and f["n_opt"] == dists.count(3) == 14, f
    assert abs(f["log_sat"] - math.log(len(valid))) < 1e-9, f
    assert (f["fsm_hash"], f["spec_id"], f["tier"]) == ("m_toy", "handshake_k2", "toy"), f


CHECKS = {
    "T15_energy_pass": (t15_energy_pass, ["energy_steps_off_by_one", "energy_dopt_is_e_conf"]),
    "T15_instance_facts": (t15_instance_facts, ["facts_nopt_one", "facts_machine_is_spec"]),
    "T13_arm_lists": (t13_arm_lists, ["arm_list_missing_r1_star"]),
    "T13_derived_seeds": (t13_derived_seeds, ["seed_ignores_rep"]),
    "T13_deterministic_arms_repeat": (t13_deterministic_arms_repeat, ["deterministic_arm_uses_seed"]),
    "T14_every_output_judged": (t14_every_output_judged, ["skips_oracle"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("run",))
