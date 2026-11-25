"""Milestone 2, step 3 instruments: each check runs on the real code and on a retained realistic mutant.

Synthetic machines only (`fsm.handshake`), random seeded M3 weights, temporary directories. No production
corpus, dev, test_structural or sealed data is opened (a guard below makes any such open fail the test).
A check raises AssertionError when the code under test is wrong; a mutant test passes only if it does.
"""

import itertools
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from constrained_trace_ebm import features, jalon1_r1 as R, jalon2_arms as J, option_e as E, train
from constrained_trace_ebm.exact import descend as D, dp, rounding
from constrained_trace_ebm.fsm import EVENTS, handshake
from constrained_trace_ebm.model_v3 import StatefulEnergy
from constrained_trace_ebm.pairs import PrefixPair

FIT_HASH, DEV_HASH = "aaaa0001", "aaaa0002"
T = 5


@pytest.fixture(autouse=True)
def forbid_production_data(monkeypatch):
    original = Path.open

    def guarded(path, *args, **kwargs):
        resolved = path.resolve()
        data = Path(__file__).resolve().parents[1] / "data"
        if resolved.is_relative_to(data):
            raise AssertionError("tests must not open production milestone data")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def corpus():
    return SimpleNamespace(
        roots={FIT_HASH: SimpleNamespace(tuning_split="fit"), DEV_HASH: SimpleNamespace(tuning_split="dev")},
        specs={"j2arms_fit": SimpleNamespace(spec=handshake(4), fsm_hash=FIT_HASH),
               "j2arms_dev": SimpleNamespace(spec=handshake(4), fsm_hash=DEV_HASH)},
        pairs=())


C = corpus()
SPEC, RULE = E.rule_at(C, "j2arms_fit", 4)
A = dp.from_spec(SPEC, T)
SAT = sorted(a for a in itertools.product(EVENTS, repeat=T) if A.accepts(a))
FAULTY = [a for a in itertools.product(EVENTS, repeat=T) if not A.accepts(a) and 2 <= dp.dopt(A, a)[0]][:7:3]


def option_rows(machine=FIT_HASH, spec_id="j2arms_fit", split="fit", n=6):
    step = len(SAT) // n
    return [dict(fsm_hash=machine, spec_id=spec_id, split=split, horizon=T, k_star=4, events=list(a),
                 registry="fit", cell="c")
            for a in SAT[::step][:n]]


def registry_rows(machine=FIT_HASH, n=4):
    return [dict(id=str(i), machine=machine, rule_id=RULE, events=a, k=dp.dopt(A, a)[0], length=T)
            for i, a in enumerate((FAULTY * 2)[:n])]


RULES = {RULE: SPEC}


def model(seed):
    torch.manual_seed(seed)
    return StatefulEnergy("S").double()


def solo_energy(m, trace, arm="m3s", spec=SPEC):
    """Energy of one trace scored alone, through train._stack."""
    cache = train.FeatureCache(J._EMPTY, {J._KEY: spec})
    pair = PrefixPair("solo", J._KEY, "", "x", len(trace), "matched", len(trace), trace, trace, None, None)
    with torch.no_grad():
        return m(**train._stack(cache, [pair], "positive", arm)).energy.item()


def neighbour(a, t, x):
    return a[:t] + (EVENTS[x],) + a[t + 1:]


# ------------------------------------------------------------------ 1. m3_table


def stale_table(m, spec, A_, arm):
    """Mutant: the state marginal of the original trace is reused for every neighbour."""
    cache = train.FeatureCache(J._EMPTY, {J._KEY: spec})

    def table_fn(a):
        rows, cells = [a], []
        for t in range(A_.T):
            for x, e in enumerate(EVENTS):
                if e != a[t]:
                    rows.append(neighbour(a, t, x))
                    cells.append((t, x))
        batch = [PrefixPair(f"s{i}", J._KEY, "", "x", A_.T, "matched", A_.T, r, r, None, None)
                 for i, r in enumerate(rows)]
        inputs = train._stack(cache, batch, "positive", arm)
        inputs["state_marginal"] = features.hard_state_marginal(spec.fsm, a)[None].expand(len(rows), -1, -1)
        with torch.no_grad():
            energy = m(**inputs).energy.numpy()
        table = np.empty((A_.T, 6))
        for t in range(A_.T):
            table[t, A_.index[a[t]]] = energy[0]
        for (t, x), v in zip(cells, energy[1:]):
            table[t, x] = v
        return table

    return table_fn


def zero_diagonal_table(m, spec, A_, arm):
    real = J.m3_table(m, spec, A_, arm)

    def table_fn(a):
        table = real(a)
        for t in range(A_.T):
            table[t, A_.index[a[t]]] = 0.0
        return table

    return table_fn


def check_table(impl):
    for seed, arm in ((1, "m3s"), (2, "m3s_blind")):
        m = model(seed)
        table_fn = impl(m, SPEC, A, arm)  # one table_fn, several traces: solver D calls it once per round
        for a in (FAULTY[0], SAT[3], FAULTY[0]):
            table = table_fn(a)
            own = solo_energy(m, a, arm)
            assert table.shape == (T, 6)
            for t in range(T):
                assert abs(table[t, A.index[a[t]]] - own) < 1e-12  # diagonal = E(a)
                for x in range(6):
                    if EVENTS[x] != a[t]:
                        assert abs(table[t, x] - solo_energy(m, neighbour(a, t, x), arm)) < 1e-12


def test_table_real():
    check_table(J.m3_table)


def shared_cache_table(m, spec, A_, arm):
    """Mutant: one FeatureCache kept across calls (keys nb0, nb1, ... reused), so from the second call on the
    states are those of the first trace. This was the first version of m3_table (found at review, 25/11)."""
    cache = train.FeatureCache(J._EMPTY, {J._KEY: spec})

    def table_fn(a):
        rows, cells = [tuple(a)], []
        for t in range(A_.T):
            for x, e in enumerate(EVENTS):
                if e != a[t]:
                    rows.append(neighbour(a, t, x))
                    cells.append((t, x))
        batch = [PrefixPair(f"nb{i}", J._KEY, "", "nb", A_.T, "matched", A_.T, r, r, None, None)
                 for i, r in enumerate(rows)]
        with torch.no_grad():
            energy = m(**train._stack(cache, batch, "positive", arm)).energy.reshape(-1).numpy()
        table = np.empty((A_.T, 6))
        for t in range(A_.T):
            table[t, A_.index[a[t]]] = energy[0]
        for (t, x), v in zip(cells, energy[1:]):
            table[t, x] = v
        return table

    return table_fn


@pytest.mark.parametrize("mutant", [stale_table, zero_diagonal_table, shared_cache_table])
def test_table_mutants_fail(mutant):
    with pytest.raises(AssertionError):
        check_table(mutant)


def test_table_drives_descend():
    m = model(3)
    result = D.descend(J.m3_table(m, SPEC, A, "m3s"), A, FAULTY[0])
    assert len(result.rounds) >= 1 and result.evaluations == 1 + T * 5 * len(result.rounds)


# ------------------------------------------------------------------ 2. m3_energy_q


def stale_energy_q(m, spec, A_, arm):
    """Mutant: the state marginal is that of a fixed trace (a0), not recomputed from q."""
    real_rule = J._spec_inputs(train.FeatureCache(J._EMPTY, {J._KEY: spec}), [J._KEY], arm)
    stale = features.hard_state_marginal(spec.fsm, FAULTY[0])[None]

    def energy_q(q):
        return m(event_dist=q[None], step_mask=torch.ones(1, A_.T, dtype=torch.float64), state_marginal=stale,
                 **real_rule).energy.reshape(-1)[0]

    return energy_q


def detached_energy_q(m, spec, A_, arm):
    """Mutant: no gradient through the state marginal."""
    real_rule = J._spec_inputs(train.FeatureCache(J._EMPTY, {J._KEY: spec}), [J._KEY], arm)

    def energy_q(q):
        marginal = features.state_marginal(spec.fsm, q.detach())[None]
        return m(event_dist=q[None], step_mask=torch.ones(1, A_.T, dtype=torch.float64), state_marginal=marginal,
                 **real_rule).energy.reshape(-1)[0]

    return energy_q


def check_energy_q_exact(impl):
    for seed, arm in ((1, "m3s"), (2, "m3s_blind")):
        m = model(seed)
        energy_q = impl(m, SPEC, A, arm)
        for a in (FAULTY[1], SAT[5], FAULTY[2]):
            q = features.encode_events(a)
            assert energy_q(q).item() == solo_energy(m, a, arm)  # bit for bit


def check_energy_q_gradient(impl):
    m = model(4)
    energy_q = impl(m, SPEC, A, "m3s")
    q = torch.tensor(np.exp(rounding._centred(A, FAULTY[0], 2.0)), dtype=torch.float64)
    q = q.clone().requires_grad_(True)
    g, = torch.autograd.grad(energy_q(q), q)
    assert torch.isfinite(g).all()
    for t, x in itertools.product(range(T), range(6)):
        up, down = q.detach().clone(), q.detach().clone()
        up[t, x] += 1e-6
        down[t, x] -= 1e-6
        numeric = (energy_q(up) - energy_q(down)).item() / 2e-6
        assert abs(numeric - g[t, x].item()) < 1e-6 * max(1.0, abs(numeric))


def test_energy_q_real():
    check_energy_q_exact(J.m3_energy_q)
    check_energy_q_gradient(J.m3_energy_q)


def test_energy_q_stale_margin_mutant_fails():
    with pytest.raises(AssertionError):
        check_energy_q_exact(stale_energy_q)


def test_energy_q_detached_mutant_fails():
    with pytest.raises(AssertionError):
        check_energy_q_gradient(detached_energy_q)


def test_round_grad_runs_with_m3():
    for arm in ("m3s", "m3s_blind"):
        out = D.round_grad(J.m3_energy_q(model(5), SPEC, A, arm), A, FAULTY[0], 6.0)
        assert len(out.events) == T and all(e in EVENTS for e in out.events)


# ------------------------------------------------------------------ 3. a1_pairs


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def check_a1(impl):
    rows = option_rows()
    pairs = impl(C, rows, random.Random(0), per_trace=2)
    assert pairs
    by_positive = {}
    for p in pairs:
        assert p.tier == "a1" and p.spec_id == RULE and p.fsm_hash == FIT_HASH and p.length == T
        assert A.accepts(p.positive) and not A.accepts(p.negative)
        assert hamming(p.positive, p.negative) == 1
        by_positive.setdefault(p.positive, []).append(p)
        assert p.parent_pair_hash not in {q.pair_hash for q in C.pairs}
    assert len({p.parent_pair_hash for p in pairs}) == len(pairs)
    assert set(by_positive) == {tuple(r["events"]) for r in rows}
    assert all(len({q.negative for q in v}) == len(v) == 2 for v in by_positive.values())


def check_a1_refuses_dev():
    try:
        J.a1_pairs(C, option_rows(DEV_HASH, "j2arms_dev", "fit"), random.Random(0))
    except ValueError:
        return
    raise AssertionError("a dev machine was accepted")


def test_a1_real():
    check_a1(J.a1_pairs)
    check_a1_refuses_dev()


def test_a1_keeps_valid_neighbour_mutant_fails(monkeypatch):
    real = dp.dopt_table
    monkeypatch.setattr(J.dp, "dopt_table", lambda A_, a: real(A_, a) + 1)  # every neighbour looks faulty
    with pytest.raises(AssertionError):
        check_a1(J.a1_pairs)


def test_a1_accepts_dev_mutant_fails(monkeypatch):
    monkeypatch.setattr(J, "_require_fit", lambda *args, **kwargs: None)
    with pytest.raises(AssertionError):
        check_a1_refuses_dev()


# ------------------------------------------------------------------ 4. a2_labels

BIN = dp.from_traces([("1", "1", "1")], ("0", "1"))
A0 = ("0", "0", "1")  # d = 2, T = 3: moving 1 -> 0 is a harmful step that kills the trace


def energy_table(A_, energy):
    return lambda a: np.array([[energy(a[:t] + (e,) + a[t + 1:]) for e in A_.alphabet] for t in range(A_.T)])


def zeros_energy(a):
    return -a.count("0")  # prefers more zeros: a (useless) wrong energy


def check_a2_labels(impl):
    for seed in range(40):
        labels, descent = impl(energy_table(BIN, zeros_energy), BIN, A0, random.Random(seed))
        # round 0 is live and ends in a dead end; round 1 (a = 000, d = 3 > 2 rounds left) is dead: no label
        assert [r.live for r in descent.rounds[:2]] == [True, False]
        assert descent.rounds[0].end == "dead end" and descent.rounds[1].end == "valley"
        assert [(l.round, l.kind) for l in labels] == [(0, "dead end")]
        lab = labels[0]
        assert lab.negative == ("0", "0", "0")  # the chosen neighbour b*
        assert lab.positive in {("1", "0", "1"), ("0", "1", "1")}  # useful: d drops to 1
        assert dp.dopt(BIN, lab.positive)[0] == 1 and hamming(lab.positive, A0) == 1
    # a live valley: the negative is a_j itself
    for seed in range(40):
        labels, _ = impl(lambda a: np.zeros((3, 2)), BIN, A0, random.Random(seed))
        assert [(l.round, l.kind, l.negative) for l in labels] == [(0, "valley", A0)]
        assert dp.dopt(BIN, labels[0].positive)[0] == 1
    # the exact energy d_S never produces a pair
    for a in itertools.product("01", repeat=3):
        assert impl(D.exact_table(BIN), BIN, a, random.Random(0))[0] == []


def check_a2_judge_on_rule(impl):
    """Perfect judge on a real rule: every label is a live bad round and u is useful."""
    for a in FAULTY:
        labels, descent = impl(D.judge_table(A), A, a, random.Random(1))
        for lab in labels:
            current = descent.path[lab.round]
            assert descent.rounds[lab.round].live
            assert dp.dopt(A, lab.positive)[0] == dp.dopt(A, current)[0] - 1 and hamming(lab.positive, current) == 1


def test_a2_labels_real():
    check_a2_labels(J.a2_labels)
    check_a2_judge_on_rule(J.a2_labels)


def test_a2_dead_rounds_mutant_fails(monkeypatch):
    monkeypatch.setattr(J, "_bad_live_round", lambda rnd: rnd.end in ("dead end", "valley"))
    with pytest.raises(AssertionError):
        check_a2_labels(J.a2_labels)


def test_a2_u_from_all_neighbours_mutant_fails(monkeypatch):
    monkeypatch.setattr(J, "_useful", lambda A_, a: [(t, x) for t in range(A_.T) for x in range(len(A_.alphabet))
                                                      if A_.alphabet[x] != a[t]])
    with pytest.raises(AssertionError):
        check_a2_labels(J.a2_labels)


def test_a2_round_counts():
    m = model(6)
    pairs, counts = J.a2_round(m, C, registry_rows(), "m3s", random.Random(0), RULES)
    assert counts["pairs"] == len(pairs) and counts["rows"] == 4
    assert pairs  # the seeded random model does make live mistakes on these rows
    assert counts["pairs"] <= counts["dead_ends"] + counts["valleys"]  # live bad rounds only
    assert counts["live_rounds"] <= counts["rounds"]
    for p in pairs:
        assert p.tier == "a2" and p.spec_id == RULE and p.fsm_hash == FIT_HASH
        assert hamming(p.positive, p.negative) <= 2 and p.positive != p.negative


# ------------------------------------------------------------------ 5. a3_soft


def sat_probability(q):
    return sum(math.prod(q[t, A.index[e]].item() for t, e in enumerate(a)) for a in SAT)


def check_a3(impl, mutant_law=None):
    rows = registry_rows(n=4)
    examples, counts = impl(C, rows, random.Random(3), (1, 2, 4, 6), rules=RULES, n=24)
    assert counts["kept"] == len(examples) and counts["drawn"] == 24 and counts["rejected"] == 0
    assert any(e.t > 0 for e in examples) and any(e.t == 0 for e in examples)
    for e in examples:
        assert 0 <= e.t <= T - 1 and e.beta in (1, 2, 4, 6)
        assert math.isfinite(e.target)
        centred = np.exp(rounding._centred(A, e.a0, e.beta))  # independent of the module under test
        np.testing.assert_allclose(e.q[e.t:].numpy(), centred[e.t:], rtol=1e-12)
        for i in range(e.t):
            assert e.q[i].sum().item() == 1.0 and (e.q[i] == 1).sum().item() == 1
        # the fixed prefix is the start of an OPTIMAL repair of a0 (brute force over SAT, independent of the module)
        prefix = tuple(EVENTS[int(e.q[i].argmax())] for i in range(e.t))
        d0 = min(hamming(v, e.a0) for v in SAT)
        assert any(v[:e.t] == prefix and hamming(v, e.a0) == d0 for v in SAT)
        np.testing.assert_allclose(e.target, -math.log(sat_probability(e.q)), rtol=1e-9)
    return examples


def check_a3_rejects_infinite(impl):
    def faulty_one_hot(A_, a0, repair, rng, betas):  # fully one-hot on the faulty a0
        return torch.tensor(features.encode_events(a0).numpy(), dtype=torch.float64), 1.0, A_.T

    examples, counts = impl(C, registry_rows(), random.Random(0), rules=RULES, n=8, law=faulty_one_hot)
    assert counts["rejected"] == 8 and examples == []
    assert all(math.isfinite(e.target) for e in examples)


def test_a3_real():
    check_a3(J.a3_soft)
    check_a3_rejects_infinite(J.a3_soft)


def test_a3_wrong_beta_mutant_fails(monkeypatch):
    real = J._soft_rows
    monkeypatch.setattr(J, "_soft_rows", lambda A_, a0, beta: real(A_, a0, 2 * beta))
    with pytest.raises(AssertionError):
        check_a3(J.a3_soft)


def test_a3_prefix_from_a0_mutant_fails(monkeypatch):
    """Mutant: the one-hot prefix copies the faulty a0 instead of an optimal repair (added at review, 25/11)."""
    monkeypatch.setattr(J, "_optimal_repair", lambda A_, a0: a0)
    with pytest.raises(AssertionError):
        check_a3(J.a3_soft)


def test_a3_accepts_one_hot_faulty_mutant_fails(monkeypatch):
    monkeypatch.setattr(J, "_finite", lambda x: True)
    with pytest.raises(AssertionError):
        check_a3_rejects_infinite(J.a3_soft)


# ------------------------------------------------------------------ training world


def write_checkpoint(directory, arm, seed, weights_seed):
    m = model(weights_seed)
    path = Path(directory) / f"{arm}_s{seed}.pt"
    torch.save({"arm": arm, "model_seed": seed, "state_dict": m.state_dict()}, path)
    return path, m


def training_data(n=6):
    rows = option_rows(n=n)
    a1 = J.a1_pairs(C, rows, random.Random(0), per_trace=2)
    j1 = [PrefixPair(**{**p.__dict__, "tier": "e_rules", "parent_pair_hash": "j1" + p.parent_pair_hash[2:]})
          for p in a1]
    soft, _ = J.a3_soft(C, registry_rows(), random.Random(1), rules=RULES, n=12)
    return rows, j1, a1, soft


class Probe:
    """Records, for every forward call, the sum of |spec_properties|."""

    def __init__(self, monkeypatch):
        self.sums = []
        real = train._build_model

        def build(arm):
            m = real(arm)
            m.register_forward_pre_hook(lambda mod, args, kwargs: self.sums.append(
                kwargs["spec_properties"].abs().sum().item()), with_kwargs=True)
            return m

        monkeypatch.setattr(train, "_build_model", build)


# ------------------------------------------------------------------ 6. rule-blind control


def run_blind(tmp_path):
    write_checkpoint(tmp_path, "m3s_blind", 0, 7)
    rows, j1, a1, soft = training_data()
    J.train_arm(C, rows, "m3s_blind", "m3s_blind", tmp_path, j1, a1, soft, steps=14, share=0.5, soft_weight=0.5,
                seed=0, rules=RULES)


def check_blind_everywhere(probe):
    assert len(probe.sums) >= 3 * 14 and all(s == 0 for s in probe.sums)


def test_blind_real(tmp_path, monkeypatch):
    probe = Probe(monkeypatch)
    run_blind(tmp_path)
    check_blind_everywhere(probe)


def test_probe_sees_the_rule_when_not_blind(tmp_path, monkeypatch):
    probe = Probe(monkeypatch)
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, a1, soft = training_data()
    J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1, soft, steps=4, share=0.5, seed=0, rules=RULES)
    assert any(s > 0 for s in probe.sums)


def test_blind_mask_only_on_j1_pairs_mutant_fails(tmp_path, monkeypatch):
    probe = Probe(monkeypatch)
    real = J._pair_inputs
    monkeypatch.setattr(J, "_pair_inputs", lambda cache, batch, side, arm: real(
        cache, batch, side, arm if batch[0].tier not in J.NEW_TIERS else arm.replace("_blind", "")))
    run_blind(tmp_path)
    with pytest.raises(AssertionError):
        check_blind_everywhere(probe)


def test_blind_mask_missing_on_soft_mutant_fails(tmp_path, monkeypatch):
    probe = Probe(monkeypatch)
    real = J._spec_inputs
    monkeypatch.setattr(J, "_spec_inputs", lambda cache, ids, arm: real(
        cache, ids, arm.replace("_blind", "") if ids and ids[0] != J._KEY and len(ids) > 1 else arm))
    run_blind(tmp_path)
    with pytest.raises(AssertionError):
        check_blind_everywhere(probe)


# ------------------------------------------------------------------ 7. starting weights


def bad_load_init(arm, base_arm, init, seed):
    """Mutant: always starts from seed 0, with no check."""
    payload = torch.load(Path(init) / f"{base_arm}_s0.pt", weights_only=False)
    m = train._build_model(arm).cpu().double()
    m.load_state_dict(payload["state_dict"])
    return m


def check_init(tmp_path, load=None):
    _, m0 = write_checkpoint(tmp_path, "m3s", 0, 10)
    _, m1 = write_checkpoint(tmp_path, "m3s", 1, 11)
    assert J.state_hash(m0.state_dict()) != J.state_hash(m1.state_dict())
    rows, j1, a1, _ = training_data()
    model_i, summary = J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1, steps=2, seed=1, rules=RULES,
                                   checkpoint=tmp_path / "out" / "m3s_s1.pt")
    assert summary["init_sha"] == J.state_hash(m1.state_dict())  # the starting weights are seed 1's
    saved = torch.load(tmp_path / "out" / "m3s_s1.pt", weights_only=False)
    assert saved["model_seed"] == 1 and saved["init_sha"] == J.state_hash(m1.state_dict())
    a = SAT[2]
    assert solo_energy(J.load_init("m3s", "m3s", tmp_path, 1), a) == solo_energy(m1, a)
    assert solo_energy(J.load_init("m3s", "m3s", tmp_path, 1), a) != solo_energy(m0, a)


def check_seed_written_is_verified(tmp_path):
    _, _ = write_checkpoint(tmp_path, "m3s", 0, 10)
    (tmp_path / "m3s_s1.pt").write_bytes((tmp_path / "m3s_s0.pt").read_bytes())  # seed 1 file holding seed 0
    try:
        J.load_init("m3s", "m3s", tmp_path, 1)
    except ValueError:
        return
    raise AssertionError("a checkpoint written for another seed was accepted")


def test_init_real(tmp_path):
    check_init(tmp_path)
    (tmp_path / "b").mkdir()
    check_seed_written_is_verified(tmp_path / "b")


def test_init_always_seed_zero_mutant_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "load_init", bad_load_init)
    with pytest.raises(AssertionError):
        check_init(tmp_path)


def test_init_seed_unchecked_mutant_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "load_init", bad_load_init)
    with pytest.raises(AssertionError):
        check_seed_written_is_verified(tmp_path)


# ------------------------------------------------------------------ 8. FIT guard


def dev_pair():
    return J._make_pair(C, RULE, DEV_HASH, "a1", SAT[0], FAULTY[0])


def check_guards(tmp_path):
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, a1, soft = training_data()
    bad_soft = [J.SoftExample(RULE, DEV_HASH, s.a0, s.q, s.target, s.beta, s.t) for s in soft[:2]]
    calls = {
        "pairs": lambda: J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1 + [dev_pair()], steps=1, seed=0, rules=RULES),
        "new": lambda: J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, [dev_pair()], steps=1, seed=0, rules=RULES),
        "soft": lambda: J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, soft=bad_soft, steps=1, seed=0,
                                    rules=RULES),
        "a2": lambda: J.a2_round(model(1), C, registry_rows(DEV_HASH), "m3s", random.Random(0), RULES),
        "a3": lambda: J.a3_soft(C, registry_rows(DEV_HASH), random.Random(0), rules=RULES, n=1),
    }
    for name, call in calls.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"{name}: a dev machine was accepted")


def test_guard_real(tmp_path):
    check_guards(tmp_path)


def test_guard_missing_mutant_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_require_fit", lambda *args, **kwargs: None)
    with pytest.raises(AssertionError):
        check_guards(tmp_path)


# ------------------------------------------------------------------ 9. smoke


def finite_curve(summary):
    assert summary["curve"] and all(math.isfinite(p["loss"]) for p in summary["curve"])


def test_smoke_a1(tmp_path):
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, a1, _ = training_data()
    logged = []
    _, summary = J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1, steps=30, share=0.5, seed=0, rules=RULES,
                             log=logged.append, checkpoint=tmp_path / "a1.pt")
    finite_curve(summary)
    assert (tmp_path / "a1.pt").exists() and logged and "a1" in summary["curve"][-1]["fit_tiers"]


def test_smoke_a2_one_phase_and_two(tmp_path):
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, a1, _ = training_data()
    start = J.load_init("m3s", "m3s", tmp_path, 0)
    a2, counts = J.a2_round(start, C, registry_rows(), "m3s", random.Random(0), RULES)
    _, one = J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1 + a2, steps=30, seed=0, rules=RULES,
                         checkpoint=tmp_path / "a2.pt")
    finite_curve(one)
    assert (tmp_path / "a2.pt").exists() and one["n_new"] == len(a1) + len(a2)
    collect = J.a2_collector(C, registry_rows(), "m3s", RULES, seed=0, rows_per_phase=3)
    _, two = J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1, steps=30, seed=0, rules=RULES, phases=2,
                         collect=collect)
    finite_curve(two)
    assert len(two["collections"]) == 1 and two["collections"][0]["step"] == 15
    assert two["n_new"] == len(a1) + two["collections"][0]["pairs"]


def test_smoke_a3(tmp_path):
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, _, soft = training_data()
    _, summary = J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, None, soft, steps=30, soft_weight=0.5, seed=0,
                             rules=RULES, checkpoint=tmp_path / "a3.pt")
    finite_curve(summary)
    assert (tmp_path / "a3.pt").exists() and summary["curve"][-1]["soft_mse"] is not None


# ------------------------------------------------------------------ 10. balanced new pairs (added after the fit test, 25/11)


def a2_share_seen(tmp_path, monkeypatch, balance_new):
    """Share of a2 BATCHES among the new-pair batches the training loop stacks (batches are tier-pure when
    balanced; a2 batches are smaller, so the example share is not the quantity balancing controls)."""
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, a1, _ = training_data()
    a2 = [PrefixPair(**{**p.__dict__, "tier": "a2", "parent_pair_hash": "a2" + p.parent_pair_hash[2:]})
          for p in a1[:2]]
    seen = []
    real = J._pair_inputs

    def record(cache, batch, side, arm):
        tiers = {p.tier for p in batch}
        if side == "positive" and tiers & set(J.NEW_TIERS):
            seen.append("a2" if tiers == {"a2"} else "other")
        return real(cache, batch, side, arm)

    monkeypatch.setattr(J, "_pair_inputs", record)
    J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1 + a2, steps=60, share=1.0, seed=0, rules=RULES,
                balance_new=balance_new)
    return seen.count("a2") / len(seen), len(a2) / len(a1 + a2)


def test_balance_new_real(tmp_path, monkeypatch):
    share, natural = a2_share_seen(tmp_path, monkeypatch, True)
    assert natural < 0.2 and 0.35 < share < 0.65


def test_balance_new_ignored_mutant_fails(tmp_path, monkeypatch):
    """Mutant: the flag is not passed to the stream (the first fit-test pass): a2 stays at its natural share."""
    real_stream = R._stream
    monkeypatch.setattr(R, "_stream", lambda training, rng, balanced: real_stream(training, rng, False))
    with pytest.raises(AssertionError):
        test_balance_new_real(tmp_path, monkeypatch)


# ------------------------------------------------------------------ 11. margin of the new pairs (added 25/11)


def margins_used(tmp_path, monkeypatch, margin_new, mutate=None):
    """Margins the loss actually receives (recorded innermost; `mutate` wraps the recorder to model a mutant)."""
    write_checkpoint(tmp_path, "m3s", 0, 7)
    rows, j1, a1, _ = training_data()
    used = []
    real = J.margin_loss

    def record(pos, neg, *, margin, alpha):
        used.append(margin)
        return real(pos, neg, margin=margin, alpha=alpha)

    monkeypatch.setattr(J, "margin_loss", mutate(record) if mutate else record)
    J.train_arm(C, rows, "m3s", "m3s", tmp_path, j1, a1, steps=40, share=0.5, seed=0, rules=RULES,
                margin_new=margin_new)
    return set(used)


def test_margin_new_real(tmp_path, monkeypatch, mutate=None):
    assert margins_used(tmp_path, monkeypatch, 0.1, mutate) == {0.1, 0.5}  # new batches 0.1, milestone 1 0.5


def test_margin_new_everywhere_mutant_fails(tmp_path, monkeypatch):
    """Mutants: the new margin applied to every batch, and the option ignored (0.5 everywhere)."""
    for forced in (0.1, 0.5):
        mutate = lambda f, m=forced: (lambda pos, neg, *, margin, alpha: f(pos, neg, margin=m, alpha=alpha))
        with pytest.raises(AssertionError):
            test_margin_new_real(tmp_path, monkeypatch, mutate)


# ------------------------------------------------------------------ 12. A2-ladder (D20, 25/11)


def check_ladder(ladder_fn):
    for a in FAULTY + SAT[:2]:
        path = ladder_fn(A, a, random.Random(4))
        d0 = dp.dopt(A, a)[0]
        assert path[0] == a and A.accepts(path[-1]) and len(path) == d0 + 1  # an optimal repair, d_S steps
        for higher, lower in zip(path, path[1:]):
            assert hamming(higher, lower) == 1 and dp.dopt(A, lower)[0] == dp.dopt(A, higher)[0] - 1


def check_ladder_labels(labels_fn):
    labels, descent = J.a2_labels(energy_table(BIN, zeros_energy), BIN, A0, random.Random(0))
    pairs = labels_fn(BIN, labels, descent.path, random.Random(0))
    a_j = descent.path[labels[0].round]
    assert pairs[0] == (labels[0].positive, a_j)  # first rung: u below a_j
    for lower, higher in pairs:
        assert hamming(lower, higher) == 1 and dp.dopt(BIN, lower)[0] == dp.dopt(BIN, higher)[0] - 1
    assert BIN.accepts(pairs[-1][0]) and len(pairs) == dp.dopt(BIN, a_j)[0]  # down to a valid trace


def test_ladder_real():
    check_ladder(J.ladder)
    check_ladder_labels(J.ladder_labels)


def test_ladder_one_rung_mutant_fails(monkeypatch):
    """Mutant: no rung below u (A2's single lesson u < a_j only)."""
    real = J.ladder
    monkeypatch.setattr(J, "ladder", lambda A_, c, rng: real(A_, c, rng)[:1])
    with pytest.raises(AssertionError):
        check_ladder(J.ladder)
    with pytest.raises(AssertionError):
        check_ladder_labels(J.ladder_labels)


def test_ladder_not_useful_mutant_fails(monkeypatch):
    """Mutant: each step drawn among all neighbours, not the useful ones."""
    monkeypatch.setattr(J, "_useful", lambda A_, a: [(t, x) for t in range(A_.T) for x in range(len(A_.alphabet))
                                                      if A_.alphabet[x] != a[t]])
    with pytest.raises((AssertionError, ValueError)):
        check_ladder(J.ladder)


def test_a2_round_with_ladder(tmp_path):
    write_checkpoint(tmp_path, "m3s", 0, 7)
    start = J.load_init("m3s", "m3s", tmp_path, 0)
    plain, c1 = J.a2_round(start, C, registry_rows(), "m3s", random.Random(0), RULES)
    both, c2 = J.a2_round(start, C, registry_rows(), "m3s", random.Random(0), RULES, with_ladder=True)
    mine = [p for p in both if p.tier == "a2"]  # A2's own pairs: same rounds, same b* (u is redrawn)
    assert [p.negative for p in mine] == [p.negative for p in plain] and c1["dead_ends"] == c2["dead_ends"]
    rungs = [p for p in both if p.tier == "a2l"]
    assert (len(rungs) > 0) == (len(plain) > 0)
    for p in rungs:
        assert hamming(p.positive, p.negative) == 1
