"""Milestone 2, step 5: the dev-read statistics, each checked on the real function and on a defective one."""

import importlib.util
import itertools
import json
from pathlib import Path
import random

import numpy as np
import pytest
from scipy.stats import spearmanr

from constrained_trace_ebm import dataset, jalon2_read as R, oracle
from constrained_trace_ebm.exact import descend as D, dp
from constrained_trace_ebm.fsm import Trace, derive_states
from constrained_trace_ebm.properties import Never, RespondWithin
from tests.exact import bruteforce as BF

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("jalon2_step5", ROOT / "scripts/jalon2_step5.py")
STEP5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STEP5)


# ------------------------------------------------------------------ G1 score (D16)

def g1_pooled(values, machines, ks, k_set=R.K_FAR):
    """Mutant: pools the traces of a machine over k instead of weighting each k equally."""
    return R.group_mean([v for v, k in zip(values, ks) if k in k_set], [m for m, k in zip(machines, ks) if k in k_set])


def check_g1(fn):
    # machine m: k = 2 has 3 traces at 1, k = 5 has 1 trace at 0 -> equal weights 0.5 (pooled 0.75)
    # machine n: only k = 3 (one trace at 0.2) and k = 1 (ignored)
    values = [1, 1, 1, 0, 0.2, 1]
    machines = ["m", "m", "m", "m", "n", "n"]
    ks = [2, 2, 2, 5, 3, 1]
    assert fn(values, machines, ks) == pytest.approx({"m": 0.5, "n": 0.2})


def test_g1_real():
    check_g1(R.g1_scores)


def test_g1_pooled_mutant():
    with pytest.raises(AssertionError):
        check_g1(g1_pooled)


def cell_best_trace(values, machines, ks=None, k_set=None):
    """Mutant: a cell keeps its best trace instead of the mean of its traces."""
    cells = {}
    for i, (v, m) in enumerate(zip(values, machines)):
        if ks is None:
            cells[m] = max(cells.get(m, v), v)
        elif k_set is None or ks[i] in k_set:
            cells[m, ks[i]] = max(cells.get((m, ks[i]), v), v)
    return {key: float(v) for key, v in cells.items()}


def check_cell_mean(fn):
    # the traces of a cell differ here (in check_g1 they are equal, so a "best trace" defect went unseen):
    # machine m, k = 2: one repaired trace and one not -> 0.5 (best trace: 1) ; k = 3: none repaired -> 0
    assert fn([1, 0, 0, 0], ["m"] * 4, [2, 2, 3, 3], {2, 3}) == pytest.approx({("m", 2): 0.5, ("m", 3): 0.0})
    assert fn([1, 0, 0.5], ["m", "m", "n"]) == pytest.approx({"m": 0.5, "n": 0.5})


def test_cell_mean_real():
    check_cell_mean(R.group_mean)
    # and through the D16 score: m = mean(0.5, 0) = 0.25, not 0.5
    assert R.g1_scores([1, 0, 0, 0], ["m"] * 4, [2, 2, 3, 3], {2, 3}) == pytest.approx({"m": 0.25})


def test_cell_best_trace_mutant():
    with pytest.raises(AssertionError):
        check_cell_mean(cell_best_trace)


# ------------------------------------------------------------------ bootstrap, gate, paired choice

def check_boot(boot_cls):
    b = boot_cls(["a", "b", "c", "d"])
    s = b.summary({"a": 0.0, "b": 0.0, "c": 0.0, "d": 1.0})
    assert s["mean"] == 0.25 and s["low"] == 0.0 and s["high"] > 0.5
    # paired: two arms equal on 3 machines, +0.1 on one -> the difference interval stays within [0, 0.1]
    d = b.summary(R.diff({"a": 0.5, "b": 0.7, "c": 0.1, "d": 0.9}, {"a": 0.5, "b": 0.7, "c": 0.1, "d": 0.8}))
    assert 0 <= d["low"] <= d["high"] <= 0.1 + 1e-12


class BootByTrace(R.Boot):
    """Mutant: draws on the values themselves (not per machine), in sorted value order -- unpaired."""

    def summary(self, scores):
        v = np.sort(np.array(list(scores.values()), dtype=float))
        low, high = np.quantile(v[self.draws].mean(axis=1) + np.random.default_rng(1).normal(0, 0.2, len(self.draws)),
                                [0.025, 0.975])
        return {"mean": float(v.mean()), "low": float(low), "high": float(high), "machines": len(v)}


def test_boot_real():
    check_boot(R.Boot)


def test_boot_unpaired_mutant():
    with pytest.raises(AssertionError):
        check_boot(BootByTrace)


def gate_nonstrict(g1, g2s, required):
    """Mutant: a lower bound of exactly 0 (the judge's level) passes."""
    ok = g1["low"] >= 0 and all(s["low"] >= 0 for f, s in g2s.items() if required[f])
    return {"passes": ok}


def check_gate(fn):
    zero = {"low": 0.0}
    up = {"low": 0.01}
    req = {"trigger": True, "response": True}
    assert fn(up, {"trigger": up, "response": up}, req)["passes"]
    assert not fn(zero, {"trigger": up, "response": up}, req)["passes"]  # G1 at the judge's level fails
    assert not fn(up, {"trigger": zero, "response": up}, req)["passes"]
    assert fn(up, {"trigger": zero, "response": up}, {"trigger": False, "response": True})["passes"]  # D15
    # audit 30/11: a required control that is missing fails the gate, and a missing D15 flag is an error
    assert not fn(up, {"response": up}, req)["passes"]
    assert not fn(up, {}, req)["passes"]
    try:
        fn(up, {}, {})
    except ValueError:
        pass
    else:
        raise AssertionError("no D15 flags: the gate must refuse to decide")


def gate_skips_missing(g1, g2s, required):
    """Mutant: the gate before the audit of 30/11, which looped over the summaries it was given."""
    out = {"G1": R.passes(g1)}
    for field, s in g2s.items():
        out[f"G2_{field}"] = R.passes(s) if required[field] else None
    out["passes"] = all(v for v in out.values() if v is not None)
    return out


def test_gate_real():
    check_gate(R.gate)


def test_gate_skips_missing_mutant():
    with pytest.raises(AssertionError):
        check_gate(gate_skips_missing)


def test_gate_nonstrict_mutant():
    with pytest.raises(AssertionError):
        check_gate(gate_nonstrict)


def choose_best_only(arms, boot):
    """Mutant: the largest G1 mean, ties ignored."""
    ok = [a for a in arms if arms[a]["passes"]]
    return {"retained": max(ok, key=lambda a: np.mean(list(arms[a]["scores"].values())))}


def check_choose(fn):
    machines = [f"m{i}" for i in range(12)]
    boot = R.Boot(machines)
    rng = np.random.default_rng(0)
    base = {m: float(rng.uniform(0.2, 0.6)) for m in machines}
    arms = {
        "a2": {"passes": True, "scores": {m: v + (0.02 if i % 2 else -0.01) for i, (m, v) in enumerate(base.items())}},
        "a1": {"passes": True, "scores": dict(base)},  # tied with a2 (noisy small gap): cheaper, retained
        "a3": {"passes": False, "scores": {m: 0.9 for m in machines}},  # best but fails the gate
        "a0": {"passes": True, "scores": {m: v - 0.2 for m, v in base.items()}},  # clearly below
    }
    assert fn(arms, boot)["retained"] == "a1"
    arms["a2"]["scores"] = {m: v + 0.2 for m, v in base.items()}  # clearly above: a2 retained
    assert fn(arms, boot)["retained"] == "a2"


def test_choose_real():
    check_choose(R.choose)


def test_choose_ties_ignored_mutant():
    with pytest.raises(AssertionError):
        check_choose(choose_best_only)


def pick_rechooses(arms, boot, retained=None):
    """Mutant: the sealed analysis before the audit of 30/11, which chose an arm again on the sealed read."""
    return R.choose(arms, boot)


def check_pick(fn):
    machines = [f"m{i}" for i in range(12)]
    boot = R.Boot(machines)
    arms = {"a0": {"passes": True, "scores": {m: 0.35 for m in machines}},
            "a1": {"passes": True, "scores": {m: 0.41 for m in machines}}}  # better on this read
    assert fn(arms, boot)["retained"] == "a1"  # dev read: chosen here
    assert fn(arms, boot, "a0")["retained"] == "a0"  # sealed read: the arm declared on dev, never re-chosen


def test_pick_real():
    check_pick(R.pick)
    with pytest.raises(ValueError):
        R.pick({"a1": {"passes": True, "scores": {}}}, None, "a0")


def test_pick_rechooses_mutant():
    with pytest.raises(AssertionError):
        check_pick(pick_rechooses)


# ------------------------------------------------------------------ AUROC and Spearman (H5)

def auroc_no_ties(pos, neg):
    """Mutant: ties count as losses."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean())


def check_auroc(fn):
    assert fn([3, 2], [1, 0]) == 1.0
    assert fn([0, 1], [2, 3]) == 0.0
    assert fn([1, 1], [1, 1]) == 0.5  # a flat energy detects nothing
    rng = np.random.default_rng(3)
    p, n = rng.integers(0, 4, 30), rng.integers(0, 4, 25)
    brute = np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in p for y in n])
    assert fn(p, n) == pytest.approx(brute)


def test_auroc_real():
    check_auroc(R.auroc)


def test_auroc_ties_mutant():
    with pytest.raises(AssertionError):
        check_auroc(auroc_no_ties)


def spearman_nan_constant(x, y):
    """Mutant: a constant predictor is undefined (NaN) instead of 0, so H5 loses every perfect-detection draw."""
    return float("nan") if np.std(x) == 0 or np.std(y) == 0 else R.spearman(x, y)


def check_constant(fn):
    assert fn([1.0] * 6, [0, 1, 0, 1, 1, 0]) == 0.0


def test_spearman_constant_real():
    check_constant(R.spearman)


def test_spearman_constant_mutant():
    with pytest.raises(AssertionError):
        check_constant(spearman_nan_constant)


def spearman_first_rank(x, y):
    """Mutant: ties broken by order instead of averaged."""
    rx = np.argsort(np.argsort(x, kind="mergesort")).astype(float)
    ry = np.argsort(np.argsort(y, kind="mergesort")).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def check_spearman(fn):
    rng = np.random.default_rng(4)
    for _ in range(20):
        x, y = rng.integers(0, 4, 40), rng.integers(0, 5, 40)
        assert fn(x, y) == pytest.approx(spearmanr(x, y).statistic)


def test_spearman_real():
    check_spearman(R.spearman)


def test_spearman_ties_mutant():
    with pytest.raises(AssertionError):
        check_spearman(spearman_first_rank)


def test_h5_signs_real_and_swapped_mutant():
    """A: success driven by impasse (negatively), detection flat -> |rho_imp| - |rho_det| > 0."""
    rng = np.random.default_rng(5)
    units = []
    for m in range(12):
        for k in R.K_FAR:
            imp = float(rng.uniform())
            units.append({"machine": f"m{m}", "k": k, "impasse": imp, "detection": float(rng.uniform()),
                          "success": 1 - imp + float(rng.normal(0, 0.05))})
    out = R.h5(units, n_draws=200)
    assert out["impasse_minus_detection"]["low"] > 0 and out["impasse_minus_k"]["low"] > 0
    assert out["rho_impasse"]["value"] < -0.8
    swapped = [{**u, "impasse": u["detection"], "detection": u["impasse"]} for u in units]
    with pytest.raises(AssertionError):
        assert R.h5(swapped, n_draws=200)["impasse_minus_detection"]["low"] > 0


# ------------------------------------------------------------------ statement 1 at budget d0

def fail_first_round_only(rec):
    """Mutant: looks at the first round only."""
    return not (len(rec["classes"]) >= 1 and rec["classes"][0] == "u")


def check_statement1(fn):
    rng = random.Random(6)
    seen = set()
    for alphabet, T, sat in BF.random_sat_cases(6, seed=20261126):
        A = dp.from_traces(sat, alphabet)
        for a in itertools.product(alphabet, repeat=T):
            if a in sat:
                continue
            vals = {}
            energy = lambda b: vals.setdefault(b, rng.random())
            table = lambda b: np.array([[energy(b[:t] + (e,) + b[t + 1:]) for e in A.alphabet] for t in range(A.T)])
            rec = STEP5.d_record(D.descend(table, A, a), a, 0.0)
            assert fn(rec) == (not rec["optimal"])
            # the same run at budget d0 agrees (corollary 2)
            assert D.descend(table, A, a, R=rec["d0"]).optimal_success == rec["optimal"]
            seen.add((rec["d0"], rec["optimal"]))
    assert {d for d, ok in seen if not ok} & {2, 3}  # failures beyond one gesture occur


def test_statement1_real():
    check_statement1(R.optimal_fail_predicted)


def test_statement1_first_round_mutant():
    with pytest.raises(AssertionError):
        check_statement1(fail_first_round_only)


# ------------------------------------------------------------------ fault kind on real FIT rows

def kind_no_transition(spec, events):
    """Mutant: forgets the machine's refused gestures (a "transition" verdict falls to "other")."""
    v = oracle.check(spec, Trace(events=tuple(events))).violated
    prop = next((p for p in spec.properties if p.id() == v), None)
    return "never" if isinstance(prop, Never) else "deadline" if isinstance(prop, RespondWithin) else "other"


def check_fault(fn):
    registry = json.loads((ROOT / "results/jalon2/step1/registry_fit.json").read_text())
    specs, rows = STEP5.STEP.GuardedCorpus(ROOT / "data/corpus_j1").for_split(dataset.FIT)
    _, rules, _ = STEP5.STEP.kept_sources(specs, rows, dataset.FIT)
    kinds = set()
    for row in random.Random(7).sample(registry, 300):
        spec = rules[row["rule_id"]]
        illegal = -1 in derive_states(spec.fsm, row["events"]) or any(
            (s, e) not in spec.fsm.transitions for s, e in zip(derive_states(spec.fsm, row["events"]), row["events"]))
        kind = fn(spec, row["events"])
        kinds.add(kind)
        assert (kind == "refused") == illegal
        if not illegal:
            first = oracle.find_all_violations(spec, Trace(events=tuple(row["events"])))[0]
            prop = next(p for p in spec.properties if p.id() == first.violated)
            assert kind == ("never" if isinstance(prop, Never) else "deadline")
    assert {"refused", "deadline"} <= kinds


def test_fault_kind_real():
    check_fault(STEP5.fault_kind)


def test_fault_kind_no_transition_mutant():
    with pytest.raises(AssertionError):
        check_fault(kind_no_transition)
