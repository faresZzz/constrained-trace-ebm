"""Jalon 1, step 7: the evaluation of trained runs, proved both ways (project rule 31).

Each check runs on the real code, where it passes, and on a broken copy with a
realistic defect, where it must fail: a threshold that keeps the highest cut, an
energy read with the wrong sign, seeds pooled with "any seed right", a gate read
on the mean, a test_structural lock that forgets the seed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from constrained_trace_ebm import bascule as B
from constrained_trace_ebm import jalon1 as J
from constrained_trace_ebm import option_e as E
from constrained_trace_ebm.evaluation import _auroc

# ---------------------------------------------------------------------------
# Synthetic registries: 8 machines, k* balanced, in the shape of option_e.json.
# ---------------------------------------------------------------------------


def _rows() -> list[dict]:
    rows = []
    for m in range(8):
        for registry, split, ks in (("fit", "fit", range(5, 10)), ("main", "dev", range(5, 10)),
                                    ("extra", "dev", range(10, 13)), ("end", "dev", range(5, 10))):
            for k in ks:
                for h in (22, 30):
                    rows.append({"fsm_hash": f"m{m}", "cell": f"c{m}", "horizon": h, "k_star": k,
                                 "registry": registry, "split": split})
    return rows


def _table(energy_fn):
    return lambda rows, grid: B.table(energy_fn, rows, grid)


HAND = B.hand_energy(lambda r: r["k_star"])


# ---------------------------------------------------------------------------
# 1. The sorted threshold is the quadratic one of step 4, on energies with ties.
# ---------------------------------------------------------------------------


def _threshold_reference(energy, labels):
    e, y = energy.ravel(), labels.ravel()
    values = np.unique(e)
    cuts = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2, [values[-1] + 1.0]])
    best, best_cut = -1.0, cuts[0]
    for cut in cuts:
        pred = e < cut
        score = (pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2
        if score > best:
            best, best_cut = score, cut
    return float(best_cut)


def _check_threshold(fn) -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(4, 40))
        energy = rng.integers(0, 6, size=n).astype(float)  # many ties, many equal-score cuts
        labels = rng.integers(0, 2, size=n)
        if labels.min() == labels.max():
            labels[0] = 1 - labels[0]
        assert fn(energy, labels) == _threshold_reference(energy, labels)


def test_threshold_is_the_quadratic_search() -> None:
    _check_threshold(B.threshold)


def test_threshold_check_rejects_the_highest_cut() -> None:
    def highest(energy, labels):
        e, y = energy.ravel(), labels.ravel()
        values = np.unique(e)
        cuts = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2, [values[-1] + 1.0]])
        pos, neg = np.sort(e[y == 1]), np.sort(e[y == 0])
        score = (np.searchsorted(pos, cuts) / len(pos) + (len(neg) - np.searchsorted(neg, cuts)) / len(neg)) / 2
        return float(cuts[len(cuts) - 1 - int(np.argmax(score[::-1]))])  # defect: ties keep the highest cut

    with pytest.raises(AssertionError):
        _check_threshold(highest)


# ---------------------------------------------------------------------------
# 2. evaluate_tables: threshold on fit, then every dev registry.
# ---------------------------------------------------------------------------


def _check_evaluate(evaluate_tables) -> None:
    rows = _rows()
    exact, _ = evaluate_tables(_table(HAND), rows)
    for name, n in (("main", 80), ("extra", 48), ("end", 80)):
        reg = exact["registries"][name]
        assert reg["n_traces"] == n and len(reg["right_per_trace"]) == n
        assert reg["right"]["mean"] == 1.0, name
    assert exact["fit_balanced_accuracy"] == 1.0
    # exact on fit, one step late on dev: a refit threshold cannot absorb it (a shift everywhere it would)
    shifted, _ = evaluate_tables(_table(lambda r, k: float(max(0, r["k_star"] + (r["split"] == "dev") - k))), rows)
    blind, _ = evaluate_tables(_table(lambda r, k: 1.0), rows)
    for name in J.REGISTRIES:
        assert shifted["registries"][name]["right"]["mean"] == 0.0
        assert blind["registries"][name]["right"]["mean"] == 0.0


def test_evaluate_tables_on_seeded_energies() -> None:
    _check_evaluate(J.evaluate_tables)


def test_evaluate_check_rejects_a_flipped_sign() -> None:
    def flipped(table_fn, rows, split="dev"):  # defect: "higher = more valid", the classifier's convention
        return J.evaluate_tables(lambda mine, grid: -table_fn(mine, grid), rows, split)

    with pytest.raises(AssertionError):
        _check_evaluate(flipped)


# ---------------------------------------------------------------------------
# 3. Three seeds: averaged per trace, then per machine.
# ---------------------------------------------------------------------------


def _check_seeds(seed_mean) -> None:
    rows = [{"fsm_hash": m, "k_star": 7} for m in ("a", "a", "b", "b")]
    rights = [[1, 0, 1, 1], [0, 0, 1, 0], [1, 0, 0, 0]]
    values = seed_mean(rights)
    np.testing.assert_allclose(values, [2 / 3, 0, 2 / 3, 1 / 3])
    out = B.machine_bootstrap(values, [r["fsm_hash"] for r in rows])
    assert out["mean"] == pytest.approx((1 / 3 + 1 / 2) / 2)


def test_seeds_are_averaged() -> None:
    _check_seeds(B.seed_mean)
    out = B.combined([[1, 0, 1, 1], [0, 0, 1, 0], [1, 0, 0, 0]], [{"fsm_hash": m, "k_star": 7} for m in "aabb"])
    assert out["per_seed"] == [0.75, 0.25, 0.25] and out["right_k_star_7_8"]["mean"] == out["right"]["mean"]


@pytest.mark.parametrize("broken", [
    lambda r: np.asarray(r, float).max(axis=0),  # "any seed right"
    lambda r: np.asarray(r, float)[0],  # first seed only
])
def test_seed_check_rejects_pooling_shortcuts(broken) -> None:
    with pytest.raises(AssertionError):
        _check_seeds(broken)


# ---------------------------------------------------------------------------
# 4. The gate reads lower bounds, strictly, on both conditions.
# ---------------------------------------------------------------------------


def _main(low_all, low_78, mean=0.9):
    return {"right": {"low": low_all, "mean": mean}, "right_k_star_7_8": {"low": low_78, "mean": mean}}


def _check_gate(gate) -> None:
    assert gate(_main(0.25, 0.55))["passes"]
    assert not gate(_main(0.20, 0.60))["passes"]  # on the bound: not above it
    assert not gate(_main(0.40, 0.45))["passes"]  # k* 7 or 8 confused with a neighbour
    assert not gate(_main(0.10, 0.30, mean=0.9))["passes"]  # a high mean is not enough


def test_gate_reads_lower_bounds() -> None:
    _check_gate(B.gate)


@pytest.mark.parametrize("broken", [
    lambda m: {"passes": m["right"]["mean"] > 0.2 and m["right_k_star_7_8"]["mean"] > 0.5},
    lambda m: {"passes": m["right"]["low"] >= 0.2 and m["right_k_star_7_8"]["low"] >= 0.5},
    lambda m: {"passes": m["right"]["low"] > 0.2},
])
def test_gate_check_rejects_broken_gates(broken) -> None:
    with pytest.raises(AssertionError):
        _check_gate(broken)


# ---------------------------------------------------------------------------
# 5. C1 per trace, for the paired comparison M - C1.
# ---------------------------------------------------------------------------


def _check_delay_only(fn) -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        ks = rng.integers(5, 10, size=50)
        right = fn(ks, E.GRID_MAIN)
        assert right.mean() == pytest.approx(B.best_delay_only(ks, E.GRID_MAIN))
    rows = [{"fsm_hash": f"m{i % 5}", "k_star": int(k)} for i, k in enumerate(ks)]
    diff = B.paired(np.ones(50), fn(ks, E.GRID_MAIN).astype(float), rows)
    assert diff["mean"] == pytest.approx(1 - B.best_delay_only(ks, E.GRID_MAIN), abs=0.05)


def test_delay_only_per_trace_hits_its_level() -> None:
    _check_delay_only(B.delay_only_right)


def test_delay_only_check_rejects_a_fixed_verdict() -> None:
    def fixed(ks, grid):  # defect: always switch at 7, whatever the registry
        return (B.truth(ks, grid) == (np.asarray(grid) >= 7)).all(axis=1)

    with pytest.raises(AssertionError):
        _check_delay_only(fixed)


# ---------------------------------------------------------------------------
# 6. AUROC: the sorted count equals the pairwise one, ties at one half.
# ---------------------------------------------------------------------------


def _check_auroc(fn) -> None:
    rng = np.random.default_rng(2)
    for _ in range(100):
        pos, neg = rng.integers(0, 5, size=int(rng.integers(1, 30))), rng.integers(0, 5, size=int(rng.integers(1, 30)))
        assert fn(pos.tolist(), neg.tolist()) == pytest.approx(_auroc(pos.tolist(), neg.tolist()))


def test_auroc_counts_ties_as_half() -> None:
    _check_auroc(B.auroc)


def test_auroc_check_rejects_ties_dropped() -> None:
    def no_ties(pos, neg):
        p, n = np.sort(np.asarray(pos, float)), np.asarray(neg, float)
        return float(np.searchsorted(p, n, side="left").sum() / (len(p) * len(n)))

    with pytest.raises(AssertionError):
        _check_auroc(no_ties)


# ---------------------------------------------------------------------------
# 7. test_structural: one model, each seed once.
# ---------------------------------------------------------------------------


def _check_lock(read_once, tmp_path) -> None:
    lock = tmp_path / J.TEST_LOCK
    read_once(lock, "m2_number", 0)
    read_once(lock, "m2_number", 1)
    with pytest.raises(SystemExit):
        read_once(lock, "m2_number", 0)  # the same seed twice
    with pytest.raises(SystemExit):
        read_once(lock, "global", 2)  # a second model
    assert json.loads(lock.read_text()) == {"arm": "m2_number", "seeds": [0, 1]}


def test_test_structural_is_read_once(tmp_path) -> None:
    _check_lock(J.read_once, tmp_path)


def test_lock_check_rejects_a_lock_without_seeds(tmp_path) -> None:
    def forgetful(lock, arm, seed):  # defect: checks the model, forgets which seeds were read
        state = json.loads(lock.read_text()) if lock.exists() else {"arm": arm, "seeds": []}
        if state["arm"] != arm:
            raise SystemExit("other model")
        lock.write_text(json.dumps({"arm": arm, "seeds": sorted(set(state["seeds"]) | {seed})}))

    with pytest.raises((AssertionError, pytest.fail.Exception)):
        _check_lock(forgetful, tmp_path)


# ---------------------------------------------------------------------------
# 8. Registry cache keys: one per (machine, events), never a row index.
# ---------------------------------------------------------------------------


def _check_keys(key) -> None:
    fit = [{"fsm_hash": "a", "events": ["x", "y"]}, {"fsm_hash": "a", "events": ["y", "y", "x"]}]
    dev = [{"fsm_hash": "b", "events": ["x"]}, {"fsm_hash": "a", "events": ["x", "y"]}]
    keys = {key(r, i) for rows in (fit, dev) for i, r in enumerate(rows)}
    assert len(keys) == 3  # the same trace on the same machine shares its marginal, nothing else does


def test_registry_keys_name_machine_and_events() -> None:
    _check_keys(lambda r, i: B.registry_key(r))


def test_key_check_rejects_row_indices() -> None:
    with pytest.raises(AssertionError):
        _check_keys(lambda r, i: f"registry:{i}")  # the defect found on 17/11: fit and dev rows collided


def _check_r1_lock(read_once, tmp_path) -> None:
    lock = tmp_path / J.TEST_LOCK
    with pytest.raises(SystemExit):
        read_once(lock, "m3s_blind", 0)  # a control is never the first read (nothing is chosen from it)
    read_once(lock, "m3s", 0)
    read_once(lock, "m3s_blind", 0)
    read_once(lock, "m3s_eq", 0)
    for arm, seed in (("m3s_blind", 0), ("m3s_blind", 1), ("m3l_blind", 0), ("m3l", 0), ("m3s", 0)):
        with pytest.raises(SystemExit):  # twice; before the model's seed; another size's control; another model
            read_once(lock, arm, seed)
    assert json.loads(lock.read_text()) == {"arm": "m3s", "seeds": [0], "controls": {"m3s_blind": [0], "m3s_eq": [0]}}


def test_r1_lock_admits_only_the_chosen_size_controls(tmp_path) -> None:
    _check_r1_lock(J.read_once, tmp_path)


def test_r1_lock_check_rejects_a_lock_open_to_any_control(tmp_path) -> None:
    def loose(lock, arm, seed):  # defect: any control suffix passes, whatever the size and the seed order
        state = json.loads(lock.read_text()) if lock.exists() else {"arm": arm, "seeds": []}
        if arm.endswith(J.CONTROL_SUFFIXES):
            reads = state.setdefault("controls", {}).setdefault(arm, [])
        elif arm == state["arm"]:
            reads = state["seeds"]
        else:
            raise SystemExit("other model")
        if seed in reads:
            raise SystemExit("twice")
        reads.append(seed)
        lock.write_text(json.dumps(state))

    with pytest.raises((AssertionError, pytest.fail.Exception)):
        _check_r1_lock(loose, tmp_path)
